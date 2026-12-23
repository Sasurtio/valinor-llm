#include "speculative.h"

#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-backend.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include "../src/llama-ext.h" // staging API: llama_set_embeddings_nextn / llama_get_embeddings_nextn_ith (used by MTP)

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <cinttypes>
#include <queue>
#include <random>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k.
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed) {
        return;
    }

    cur.temp = temp;
    cur.seed = seed;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = 10;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",          COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",  COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",  COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",     COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",  COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dspine2", COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE2},
    {"ngram-simple",  COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",   COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v", COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE},
    {"ngram-adaptive", COMMON_SPECULATIVE_TYPE_NGRAM_ADAPTIVE}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;

    // process() may be called right after the target's decode is queued, before the host waits for it
    // (common_speculative_process_early)
    virtual bool process_early() const { return false; }

    // draft() reads the prompt's tokens (common_speculative_draft_params::prompt): the n-gram drafters only
    virtual bool reads_prompt() const { return false; }

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    virtual void accept_tree(llama_seq_id seq_id, const std::vector<int32_t> & accepted_rows, bool is_other) {
        const uint16_t n_acc = accepted_rows.size() > 1 ? (uint16_t) (accepted_rows.size() - 1) : 0;
        accept(seq_id, n_acc, is_other);
    }

    // Called when this implementation did not draft for seq_id on this step (preempted or resting)
    // so stateful GPU drafters (e.g. DFlash2) can commit pending target tap rows before the next decode.
    virtual void on_draft_skipped(llama_seq_id /*seq_id*/) {}

    // Inform sliding-window drafters how many prompt tokens remain after the upcoming prefill ubatch (0 = last/decode).
    virtual void set_prompt_rem(int32_t /*rem_after_batch*/) {}

    // Phase 2A: tail window (tokens) needed from prefill before generation, and toggling target layer_inp taps.
    virtual int32_t get_tail_window() const { return 0; }
    virtual void    set_taps_enabled(bool /*enabled*/) {}

    // Phase 2B: moe-cache borrower lifecycle for native GPU drafters.
    virtual bool bind_moe_cache(llama_context * /*ctx_tgt*/) { return false; }
    virtual bool evict_vram() { return false; }
    virtual bool restore_vram() { return true; }
    virtual bool is_vram_evicted() const { return false; }

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;
        int n_passes = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;
        int n_passes = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

// LLAMA_SPEC_CONF_DEPTH="d0,d1,c": Strata's draft-length rule (spec/window_rule.hpp: the drafts kept while the product of
// their probabilities stays >= c, --draft-conf) beside our own, its threshold rising linearly from 0 at the context
// position d0 to c at d1 (tokens): our rule alone in a short context, Strata's added in a long one. Off by default
static double spec_conf_at(int64_t pos) {
    static const double * cfg = [] {
        static double v[3] = { 0.0, 0.0, 0.0 };
        if (const char * e = getenv("LLAMA_SPEC_CONF_DEPTH")) {
            if (sscanf(e, "%lf,%lf,%lf", &v[0], &v[1], &v[2]) != 3 || v[1] <= v[0]) {
                v[2] = 0.0;
            }
            LOG_INF("spec_conf_at: Strata's threshold beside our rule, 0 at %.0f to %.2f at %.0f tokens\n", v[0], v[2], v[1]);
        }
        return (const double *) v;
    }();
    if (cfg[2] <= 0.0 || pos <= cfg[0]) {
        return 0.0;
    }
    return pos >= cfg[1] ? cfg[2] : cfg[2] * (pos - cfg[0]) / (cfg[1] - cfg[0]);
}

// DFlash: block-diffusion drafting with a draft-side KV cache injection
// The variable draft length of the MTP draft (common_speculative_impl_draft_mtp, its comment says how and why) for a
// draft that computes its whole block in one pass (DFlash2): the block is paid for, only each token's verification is at
// stake. Draft j is kept while c_j >= R * dT_j, dT_j = s (G[j+1] - G[j]) + c m, c_j the product of the chances up to j
// (the selector's probability at its choice, binned as the MTP's, scaled by the request's obs / exp), R the request's
// tokens per ms; s and c by recursive least squares on (G[k], e) -> the step's duration, as the MTP's
struct draft_len_rule {
    static constexpr int KMAX = 16;
    static constexpr int WIN  = 16;
    double T[KMAX + 1];
    double scale = 1.0, cexp = 0.057;
    double P[2][2] = { { 5e-5, 0.0 }, { 0.0, 5e-7 } };
    uint64_t ce0 = 0, cl0 = 0;
    struct state {
        double c = 1.0, s = 1.0, R = 0.1;
        std::vector<float> ch;
        double obs = 0.0, exp = 0.0, tok = 0.0, ms = 0.0, m = 30.0;
        double win[WIN][6] = {};
        int    win_n = 0, win_h = 0;
        int64_t t_prev = 0;
    };
    bool warmed = false;
    int64_t last_cpu_sample_us = 0;
    double  last_e_cpu = 0.0;
    double  last_l_cpu = 0.0;
    std::vector<state> st;

    // qwen4: the target is Qwen4-35B-A3B (qwen4exp), whose calibration is the default; otherwise the 24 Nov. one
    static bool & qwen4_cal() { static bool q = false; return q; }
    void init(int n_seq, bool qwen4) {
        qwen4_cal() = qwen4;
        LOG_INF("draft_len_rule: %s calibration\n", qwen4 ? "Qwen4-35B-A3B's (18 Dec.)" : "the 24 Nov.");
        st.assign(n_seq, state{});
        warmed = false;
        // the step (ms) for 0 to 7 drafts at a fixed length, Qwen4-35B-A3B: ISTA's IQ3_XXS all on an RX 7900 XT under
        // HRX, the ggml drafter Q8_0 (18 Dec.; +12 % of the bare step a draft). Other targets (Qwen3.8): the 24 Nov. shape.
        static const double G0[] = { 7.07, 7.92, 8.77, 9.66, 10.41, 11.58, 12.73, 13.69 };
        static const double G0_38[] = { 12.70, 14.79, 16.88, 19.11, 21.58 };
        for (int k = 0; k <= KMAX; ++k) {
            T[k] = qwen4 ? (k <= 7 ? G0[k] : G0[7] + (G0[7] - G0[6])*(k - 7)) : (k <= 4 ? G0_38[k] : G0_38[4] + 2.5*(k - 4));
        }
        if (const char * g_env = getenv("LLAMA_DFLASH_ADAPT_G0")) {
            double p[6] = {};
            const int n_p = sscanf(g_env, "%lf,%lf,%lf,%lf,%lf,%lf", &p[0], &p[1], &p[2], &p[3], &p[4], &p[5]);
            if (n_p >= 5) {
                const double tail_slope = (n_p >= 6) ? p[5] : std::max(0.05, p[4] - p[3]);
                for (int k = 0; k <= KMAX; ++k) {
                    T[k] = k <= 4 ? p[k] : p[4] + tail_slope*(k - 4);
                }
            }
        }
        if (const char * g = getenv("LLAMA_DFLASH_G")) {
            int n = 0;
            for (const char * c = g; *c && n <= KMAX; ++n) {
                T[n] = atof(c);
                c = strchr(c, ',');
                if (!c) { ++n; break; }
                ++c;
            }
            for (int k = n; k <= KMAX; ++k) {
                T[k] = T[k - 1] + (n >= 2 ? T[n - 1] - T[n - 2] : 2.5);
            }
            LOG_INF("draft_len_rule: G from LLAMA_DFLASH_G: %d values, T[1] %.2f, T[7] %.2f ms\n", n, T[1], T[7]);
        }
    }
    // acceptance by bin of the selector's probability, per draft position (1, 2, 3 and on): DFlash2's own, measured on
    // Qwen4-35B-A3B (ISTA's IQ3_XXS, the ggml drafter Q8_0 with the 65K list, 18 Dec.): windows of 7 fixed drafts on 4
    // short prompts (prose, code generation and rewriting), 1,300 to 1,700 a position, made non-decreasing. The table
    // measured on our hybrid IQ4_K served no better than this one (19 Dec.). LLAMA_DFLASH_CAL_FILE=<24 numbers>: another
    // table; LLAMA_DFLASH_CAL=0: the MTP's (pooled)
    static float chance(float p, int j) {
        static const float edge[] = { 0.3f,  0.5f,  0.7f,  0.8f,  0.9f,  0.95f, 0.99f };
        static const float mtp[]  = { 0.27f, 0.33f, 0.41f, 0.51f, 0.69f, 0.73f, 0.79f, 0.96f };
        static const float rate[3][8] = {
            { 0.11f, 0.28f, 0.47f, 0.52f, 0.70f, 0.71f, 0.94f, 0.98f },
            { 0.15f, 0.28f, 0.42f, 0.70f, 0.70f, 0.93f, 0.94f, 0.98f },
            { 0.13f, 0.29f, 0.44f, 0.59f, 0.69f, 0.71f, 0.92f, 0.97f },
        };
        // other targets (Qwen3.8): 1,942 windows of 4 fixed drafts (tg-bench, the essay and the code rewrite after 19k,
        // the ported drafter, the Q4_0 pack, 24 Nov.), made non-decreasing
        static const float rate_38[3][8] = {
            { 0.25f, 0.38f, 0.44f, 0.61f, 0.70f, 0.88f, 0.90f, 0.98f },
            { 0.14f, 0.37f, 0.46f, 0.55f, 0.55f, 0.65f, 0.81f, 0.96f },
            { 0.08f, 0.24f, 0.30f, 0.43f, 0.47f, 0.73f, 0.83f, 0.98f },
        };
        static const bool cal = !(getenv("LLAMA_DFLASH_CAL") && atoi(getenv("LLAMA_DFLASH_CAL")) == 0);
        // LLAMA_DFLASH_CAL_FILE=<24 numbers>: another table (positions 1, 2, 3 and on, 8 bins each)
        static const float * tab = [] {
            static float t[3][8];
            const char * f = getenv("LLAMA_DFLASH_CAL_FILE");
            FILE * fp = f ? fopen(f, "r") : nullptr;
            if (!fp) {
                return qwen4_cal() ? &rate[0][0] : &rate_38[0][0];
            }
            int n = 0;
            while (n < 24 && fscanf(fp, "%f", &t[n / 8][n % 8]) == 1) {
                ++n;
            }
            fclose(fp);
            GGML_ASSERT(n == 24 && "LLAMA_DFLASH_CAL_FILE: 24 numbers");
            LOG_INF("draft_len_rule: the acceptance table of %s\n", f);
            return (const float *) &t[0][0];
        }();
        int b = 0;
        while (b < 7 && p >= edge[b]) {
            ++b;
        }
        return cal ? tab[std::min(j, 2) * 8 + b] : mtp[b];
    }
    void begin(int seq) {
        auto & a = st[seq];
        a.c = 1.0;
        a.ch.clear();
        a.s = a.exp >= 0.5 ? std::min(1.5, std::max(0.5, a.obs / a.exp)) : 1.0;
        a.R = a.ms > 0.0 ? a.tok / a.ms : 0.1;
    }
    // draft j (0-based) of probability p: kept or not (the first always)
    bool keep(int seq, int j, float p) {
        auto & a = st[seq];
        const float  q  = chance(p, j);
        const double c  = a.c * std::min(1.0, a.s*q);
        const int    jj = std::min(j, KMAX - 2);
        const double verify_ms = std::max(0.1, scale*(T[jj + 1] - T[jj]) + cexp*a.m);
        if (j > 0 && c < a.R*verify_ms) {
            return false;
        }
        a.c = c;
        a.ch.push_back(q);
        return true;
    }
    void push_chained(int seq, float q_prior) {
        auto & a = st[seq];
        const float q = std::min(0.99f, std::max(0.05f, q_prior));
        a.c *= std::min(1.0, a.s * q);
        a.ch.push_back(q);
    }
    void no_draft(int seq) {
        st[seq].ch.clear();
        st[seq].t_prev = 0;
    }
    void accept(int seq, int n_accepted) {
        auto & a = st[seq];
        const int k = (int) a.ch.size();
        if (k == 0) {
            a.t_prev = 0;
            return;
        }
        double c = 1.0, e = 0.0;
        for (float q : a.ch) {
            c *= q;
            e += c;
        }
        const int64_t t_now = ggml_time_us();
        const double dt = a.t_prev > 0 ? (t_now - a.t_prev) / 1000.0 : 0.0;
        uint64_t cr = 0, cev = 0, cl = 0;
        const bool has_cpu = llama_moe_cpu_counts(&cr, &cev, &cl);
        double e_cpu = 0.0;
        double l     = 0.0;
        if (has_cpu) {
            // Multiple concurrent slots call accept() back-to-back in the same step (within ~100 us);
            // sample the global process MoE CPU delta once per step so slots 1..N don't read 0.
            if (last_cpu_sample_us == 0 || (t_now - last_cpu_sample_us) > 500) {
                last_e_cpu = (double) (cev - ce0);
                last_l_cpu = (double) (cl  - cl0);
                ce0 = cev;
                cl0 = cl;
                last_cpu_sample_us = t_now;
            }
            e_cpu = last_e_cpu;
            l     = last_l_cpu;
        }
        double w_tok = 0.0, w_ms = 0.0, w_l = 0.0, w_k = 0.0;
        if (dt > 0.0) {
            const int    kk   = std::min(k, KMAX);
            const double x[2] = { T[kk], e_cpu };
            if (!warmed && x[0] > 0.0) {
                scale  = std::min(5.0, std::max(0.20, (dt - cexp*x[1]) / x[0]));
                warmed = true;
            }
            const double pred = scale*x[0] + cexp*x[1];
            const double obs  = std::min(1.5*pred, std::max(0.67*pred, dt));
            const double lambda = 0.995;
            const double Px[2]  = { P[0][0]*x[0] + P[0][1]*x[1], P[1][0]*x[0] + P[1][1]*x[1] };
            const double den    = lambda + x[0]*Px[0] + x[1]*Px[1];
            const double K[2]   = { Px[0]/den, Px[1]/den };
            const double err    = obs - pred;
            scale = std::min(5.0,   std::max(0.20,  scale + K[0]*err));
            cexp  = std::min(0.300, std::max(0.005, cexp + K[1]*err));
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 2; ++j) {
                    P[i][j] = (P[i][j] - K[i]*Px[j]) / lambda;
                }
            }
            w_tok = n_accepted + 1; w_ms = obs;
            if (has_cpu) {
                w_l = l; w_k = k;
            }
        }
        double * w = a.win[a.win_h];
        w[0] = n_accepted; w[1] = e; w[2] = w_tok; w[3] = w_ms; w[4] = w_l; w[5] = w_k;
        a.win_h = (a.win_h + 1) % WIN;
        a.win_n = std::min(a.win_n + 1, WIN);
        double sum[6] = {};
        for (int i = 0; i < a.win_n; ++i) {
            for (int f = 0; f < 6; ++f) {
                sum[f] += a.win[i][f];
            }
        }
        a.obs = sum[0]; a.exp = sum[1]; a.tok = sum[2]; a.ms = sum[3];
        if (!has_cpu) {
            a.m = 0.0;
        } else if (sum[5] > 0.0) {
            a.m = sum[4] / sum[5];
        }
        a.t_prev = t_now;
        a.ch.clear();
    }
};

// TEST LLAMA_DFLASH_RULE=citron (15 Dec.): Citron's draft length (lib/citron/dflash2.rb, AdaptiveWindow), for the
// comparison with draft_len_rule: until 12 rounds, the drafts before the first of probability < cutoff (0.35); then the
// count n (0 .. n_max) that maximizes E(tokens, n) / cost(n), E from hit rates per bin of p learned online ((hits + 6 p) /
// (seen + 6), decay 0.97), cost(n) the round's duration learned per n (EMA 0.2) seeded by a relative shape times a unit
struct citron_window {
    static constexpr double REL[8] = { 1.0, 1.20, 1.25, 1.31, 1.52, 1.72, 1.75, 1.69 };
    double hits[8] = {}, seen[8] = {}, cst[8] = { -1, -1, -1, -1, -1, -1, -1, -1 }, unit = -1.0;
    int rounds = 0, shortened = 0, lengthened = 0;
    std::vector<float> selected;
    int64_t t_start = 0;
    bool pending0 = false;
    double cutoff = 0.35;

    static int bucket(float p) { return std::min((int) (p*8), 7); }
    double cost(int n) const { return cst[n] >= 0.0 ? cst[n] : unit*REL[n]; }
    int choose(const std::vector<float> & conf) {
        int baseline = (int) conf.size();
        for (size_t i = 0; i < conf.size(); ++i) {
            if (conf[i] < cutoff) { baseline = (int) i; break; }
        }
        int count = baseline;
        if (rounds >= 12) {
            double survival = 1.0, expected = 1.0;
            double best = 1.0 / cost(0);
            count = 0;
            for (size_t i = 0; i < conf.size(); ++i) {
                const int b = bucket(conf[i]);
                survival *= (hits[b] + 6*conf[i]) / (seen[b] + 6);
                expected += survival;
                const double r = expected / cost((int) i + 1);
                if (r > best) { best = r; count = (int) i + 1; }
            }
        }
        shortened  += count < baseline;
        lengthened += count > baseline;
        selected.assign(conf.begin(), conf.begin() + count);
        return count;
    }
    void observe(int accepted, double ms) {
        const int n = (int) selected.size();
        const double u = ms / REL[n];
        unit = unit >= 0.0 ? 0.9*unit + 0.1*u : u;
        cst[n] = 0.8*cost(n) + 0.2*ms;
        ++rounds;
        for (int b = 0; b < 8; ++b) { hits[b] *= 0.97; seen[b] *= 0.97; }
        for (int i = 0; i < std::min(n, accepted + 1); ++i) {
            const int b = bucket(selected[i]);
            seen[b] += 1;
            hits[b] += i < accepted;
        }
        if (rounds % 100 == 0) {
            LOG_INF("citron_window: %d rounds, %d shorter, %d longer; cost %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f ms\n",
                    rounds, shortened, lengthened, cost(0), cost(1), cost(2), cost(3), cost(4), cost(5), cost(6), cost(7));
        }
    }
};

// LLAMA_DFLASH_PACK: the GPU drafter (ggml-cuda/dflash2.cu), made when the draft model is loaded
// (common_speculative_init_from_params), before the target's expert cache sizes itself on the free VRAM: the drafter's
// ~1 GiB is then left out of the cache as the weights are. The DFlash implementation, made later, takes it (g_df2_pre)
static ggml_backend_reg_t df2_reg() {
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("ROCm");
    return reg ? reg : ggml_backend_reg_by_name("CUDA");
}

static void * df2_proc(const char * name) {
    ggml_backend_reg_t reg = df2_reg();
    return reg ? ggml_backend_reg_get_proc_address(reg, name) : nullptr;
}

static int df2_dev_ordinal(ggml_backend_reg_t reg, ggml_backend_dev_t d) {
    if (!reg || !d || ggml_backend_dev_backend_reg(d) != reg) {
        return -1;
    }
    const size_t n_reg = ggml_backend_reg_dev_count(reg);
    for (size_t j = 0; j < n_reg; ++j) {
        if (ggml_backend_reg_dev_get(reg, j) == d) {
            return (int) j;
        }
    }
    return -1;
}

// Resolve the CUDA/ROCm device ordinal for the native GPU DFlash2 drafter:
// When all target tap layers reside on a single GPU (e.g. pipeline-stages or layer-split where every tap is on ROCm1),
// place the drafter on that GPU so in-graph zero-copy tap gathers stay local. Otherwise use the target's first GPU.
static int df2_target_device_index(const llama_model * model_tgt, const llama_model * model_dft = nullptr) {
    ggml_backend_reg_t reg = df2_reg();
    if (!reg) {
        return -1;
    }
    if (model_tgt && model_dft) {
        const int32_t * tap_ids = llama_model_target_layer_ids(model_dft);
        const uint32_t  n_taps  = llama_model_target_layer_ids_n(model_dft);
        const int32_t   n_layer = llama_model_n_layer(model_tgt);
        if (tap_ids && n_taps > 0) {
            int tap_ord = -1;
            bool all_same = true;
            static const char * const k_probes[] = {
                "attn_norm.weight", "hc_attn_norm.weight", "ffn_norm.weight", "hc_ffn_norm.weight",
                "post_attention_norm.weight", "attn_q.weight", "attn_qkv.weight", "ssm_in.weight",
                "ffn_gate_inp.weight"
            };
            for (uint32_t i = 0; i < n_taps; ++i) {
                const int32_t lid = tap_ids[i];
                const ggml_tensor * t = nullptr;
                if (lid >= n_layer) {
                    t = llama_model_get_tensor_by_name(model_tgt, "output_norm.weight");
                } else if (lid >= 0) {
                    for (const char * suf : k_probes) {
                        const std::string name = "blk." + std::to_string(lid) + "." + suf;
                        t = llama_model_get_tensor_by_name(model_tgt, name.c_str());
                        if (t && t->buffer) {
                            break;
                        }
                    }
                }
                if (!t || !t->buffer) {
                    all_same = false;
                    break;
                }
                const int ord = df2_dev_ordinal(reg, ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer)));
                if (ord < 0 || (tap_ord >= 0 && ord != tap_ord)) {
                    all_same = false;
                    break;
                }
                tap_ord = ord;
            }
            if (all_same && tap_ord >= 0) {
                return tap_ord;
            }
        }
    }
    const int32_t n_dev = llama_model_n_devices(model_tgt);
    for (int32_t i = 0; i < n_dev; ++i) {
        const int ord = df2_dev_ordinal(reg, llama_model_get_device(model_tgt, i));
        if (ord >= 0) {
            return ord;
        }
    }
    return ggml_backend_reg_dev_count(reg) > 0 ? 0 : -1;
}

// Mirrors ggml/src/ggml-cuda/dflash2.cuh ABI structs
struct df2_c_cfg {
    int32_t device;
    int32_t n_embd;
    int32_t n_layer;
    int32_t n_head;
    int32_t n_head_kv;
    int32_t head_dim;
    int32_t n_ff;
    int32_t window;
    int32_t conv_group;
    int32_t rank;
    int32_t mask_token;
    int32_t causal;
    int32_t n_taps;
    int32_t taps[8];
    float   rope_theta;
    float   rms_eps;
    float   logit_scale;
    float   logit_softcap;
    int32_t  block_size;
    int32_t  conv_kernel;
    int32_t  top_k;
    uint32_t no_rope_mask;
    uint32_t full_attn_mask;
    int32_t  window_full;
    int32_t  is_dspine;
    int32_t  dspine_code;
    int32_t  n_slots;
};

struct df2_c_draft_req {
    int32_t       slot;
    int32_t       n_new;
    int64_t       row0;
    const float * taps_host;
    int32_t       use_dev_taps;
    int64_t       pos0;
    int32_t       anchor;
    const float * anchor_embd;
    int32_t       max_drafts;
    int32_t     * drafts;
    float       * probs;
    float         temp;
    uint32_t      seed;
    int32_t       q_stride;
    int32_t     * q_tok;
    float       * q_prob;
    int32_t     * out_top_k;
    const int32_t * dev_row_idxs;
    int32_t         want_tree;
    int32_t       * tree_tok;
    float         * tree_pair;
    int32_t       * out_tree_rows;
    int32_t       * out_tree_k;
};

struct df2_c_tensor_desc {
    const char * name;
    const void * data;
    int32_t      fmt;   // 0=F32, 1=BF16, 2=Q8_0, 3=Q4_0
    int64_t      rows;
    int64_t      cols;
    size_t       bytes;
};

enum df2_c_fmt : int32_t {
    DF2_C_FMT_F32  = 0,
    DF2_C_FMT_BF16 = 1,
    DF2_C_FMT_Q8_0 = 2,
    DF2_C_FMT_Q4_0 = 3,
};

enum df2_c_embd_fmt : int32_t {
    DF2_C_EMBD_NONE = -1,
    DF2_C_EMBD_F32  = 0,
    DF2_C_EMBD_F16  = 1,
    DF2_C_EMBD_BF16 = 2,
    DF2_C_EMBD_Q8_0 = 3,
};

// LLAMA_DFLASH_PACK when the GPU backend has the drafter (not under HRX, nor without a CUDA / ROCm backend), null otherwise
static const char * df2_pack_env() {
    const char * pack = getenv("LLAMA_DFLASH_PACK");
    if (!pack || !pack[0]) {
        return nullptr;
    }
    static const bool has = df2_proc("ggml_backend_cuda_dflash2_init") != nullptr;
    if (!has) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            LOG_WRN("%s: LLAMA_DFLASH_PACK ignored: no GPU drafter in this backend or runtime (HRX), using ggml drafter instead\n", __func__);
        }
        return nullptr;
    }
    return pack;
}

static bool df2_native_env_on() {
    const char * e = getenv("LLAMA_DFLASH_NATIVE");
    if (e && atoi(e) == 0) {
        return false;
    }
    return df2_proc("ggml_backend_cuda_dflash2_init_tensors") != nullptr;
}

static bool df2_dspine_native_env_on() {
    const char * e = getenv("LLAMA_DSPINE_NATIVE");
    if (e && atoi(e) == 0) {
        return false;
    }
    return df2_native_env_on();
}

static int32_t df2_dspine_window_env() {
    const char * e = getenv("LLAMA_DSPINE_WINDOW");
    const int32_t w = (e && e[0]) ? atoi(e) : 2048;
    return std::max<int32_t>(128, std::min<int32_t>(w, 16384));
}

// a token's row of a model's embedding table as floats
static bool df2_embd_row(const ggml_tensor * te, llama_token t, int64_t n_embd, std::vector<uint8_t> & row, float * out) {
    const size_t rb = te->nb[1];
    row.resize(rb);
    ggml_backend_tensor_get(te, row.data(), (size_t) t * rb, rb);
    if (te->type == GGML_TYPE_F32) {
        std::memcpy(out, row.data(), (size_t) n_embd * sizeof(float));
        return true;
    }
    const auto * tr = ggml_get_type_traits(te->type);
    if (!tr->to_float) {
        return false;
    }
    tr->to_float(row.data(), out, n_embd);
    return true;
}

// Bind target's GPU-resident token_embd.weight to the native drafter for zero-CPU-stall anchor lookup when on the same device
static bool df2_try_bind_gpu_tok_embd(void * d, int dev_idx, const llama_model * model_tgt, const llama_model * model_dft) {
    typedef void (*bind_t)(void *, const void *, int64_t, int32_t, float);
    auto bind_fn = (bind_t) df2_proc("ggml_backend_cuda_dflash2_bind_tok_embd");
    if (!bind_fn || !d || dev_idx < 0) {
        return false;
    }
    const ggml_tensor * te = llama_model_get_tensor_by_name(model_tgt, "token_embd.weight");
    if (!te || !te->buffer || !te->data || ggml_backend_buffer_is_host(te->buffer)) {
        return false;
    }
    ggml_backend_reg_t reg = df2_reg();
    if (!reg || (size_t) dev_idx >= ggml_backend_reg_dev_count(reg)) {
        return false;
    }
    ggml_backend_dev_t te_dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(te->buffer));
    if (te_dev != ggml_backend_reg_dev_get(reg, (size_t) dev_idx)) {
        return false;
    }
    int32_t fmt = DF2_C_EMBD_NONE;
    switch (te->type) {
        case GGML_TYPE_F32:  fmt = DF2_C_EMBD_F32;  break;
        case GGML_TYPE_F16:  fmt = DF2_C_EMBD_F16;  break;
        case GGML_TYPE_BF16: fmt = DF2_C_EMBD_BF16; break;
        case GGML_TYPE_Q8_0: fmt = DF2_C_EMBD_Q8_0; break;
        default: return false;
    }
    float embd_scale = 0.0f;
    char sbuf[32] = {};
    if (llama_model_meta_val_str(model_dft, "dflash.embedding_scale", sbuf, sizeof(sbuf)) >= 0) {
        embd_scale = (float) atof(sbuf);
    }
    bind_fn(d, te->data, (int64_t) te->nb[1], fmt, embd_scale);
    return true;
}

static float df2_read_scalar_f32(const ggml_tensor * t, float default_val = 1.0f) {
    if (!t || !t->buffer || ggml_nelements(t) != 1) {
        return default_val;
    }
    if (t->type == GGML_TYPE_F32) {
        float v = default_val;
        ggml_backend_tensor_get(t, &v, 0, sizeof(float));
        return v;
    }
    const auto * tr = ggml_get_type_traits(t->type);
    if (!tr || !tr->to_float) {
        return default_val;
    }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    float v = default_val;
    tr->to_float(raw.data(), &v, 1);
    return v;
}

static bool df2_convert_rows_to_q(const uint8_t * src, ggml_type src_type, size_t src_rb, int64_t rows, int64_t cols,
                                  ggml_type dst_type, std::vector<uint8_t> & out, float scale = 1.0f) {
    if (src_type == dst_type && scale == 1.0f) {
        out.assign(src, src + (size_t) rows * src_rb);
        return true;
    }
    const auto * tr_src = ggml_get_type_traits(src_type);
    const auto * tr_dst = ggml_get_type_traits(dst_type);
    if (!tr_dst || !tr_dst->from_float_ref) {
        return false;
    }
    if (src_type != GGML_TYPE_F32 && (!tr_src || !tr_src->to_float)) {
        return false;
    }
    const size_t dst_rb = ggml_row_size(dst_type, cols);
    out.resize((size_t) rows * dst_rb);
    std::vector<float> tmp((size_t) cols);
    for (int64_t r = 0; r < rows; ++r) {
        const float * fptr = nullptr;
        if (src_type == GGML_TYPE_F32 && scale == 1.0f) {
            fptr = reinterpret_cast<const float *>(src + (size_t) r * src_rb);
        } else {
            if (src_type == GGML_TYPE_F32) {
                memcpy(tmp.data(), src + (size_t) r * src_rb, (size_t) cols * sizeof(float));
            } else {
                tr_src->to_float(src + (size_t) r * src_rb, tmp.data(), cols);
            }
            if (scale != 1.0f) {
                for (int64_t c = 0; c < cols; ++c) {
                    tmp[(size_t) c] *= scale;
                }
            }
            fptr = tmp.data();
        }
        tr_dst->from_float_ref(fptr, out.data() + (size_t) r * dst_rb, cols);
    }
    return true;
}

static bool df2_read_tensor_as_f32(const ggml_tensor * t, std::vector<uint8_t> & out) {
    if (!t || !t->buffer) {
        return false;
    }
    const int64_t ne = ggml_nelements(t);
    out.resize((size_t) ne * sizeof(float));
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
        return true;
    }
    const auto * tr = ggml_get_type_traits(t->type);
    if (!tr || !tr->to_float) {
        return false;
    }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    tr->to_float(raw.data(), reinterpret_cast<float *>(out.data()), ne);
    return true;
}

static bool df2_read_matrix_tensor(const ggml_tensor * t, bool force_q4, std::vector<uint8_t> & out, int32_t & out_fmt,
                                   const ggml_tensor * t_scale = nullptr) {
    if (!t || !t->buffer) {
        return false;
    }
    const float scale = df2_read_scalar_f32(t_scale, 1.0f);
    const int64_t cols = t->ne[0];
    const int64_t rows = t->ne[1];
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    if (scale == 1.0f && !force_q4 && t->type == GGML_TYPE_Q8_0) {
        out = std::move(raw);
        out_fmt = DF2_C_FMT_Q8_0;
        return true;
    }
    if (scale == 1.0f && t->type == GGML_TYPE_Q4_0) {
        out = std::move(raw);
        out_fmt = DF2_C_FMT_Q4_0;
        return true;
    }
    const ggml_type dst_type = force_q4 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0;
    if (!df2_convert_rows_to_q(raw.data(), t->type, t->nb[1], rows, cols, dst_type, out, scale)) {
        return false;
    }
    out_fmt = force_q4 ? DF2_C_FMT_Q4_0 : DF2_C_FMT_Q8_0;
    return true;
}

static bool df2_read_codebook_tensor(const ggml_tensor * t, bool force_q4, std::vector<uint8_t> & out, int32_t & out_fmt) {
    if (!t || !t->buffer) {
        return false;
    }
    const int64_t cols = t->ne[0];
    const int64_t rows = t->ne[1];
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    if (!force_q4) {
        if (t->type == GGML_TYPE_Q8_0) {
            out = std::move(raw);
            out_fmt = DF2_C_FMT_Q8_0;
            return true;
        }
        if (t->type == GGML_TYPE_Q4_0) {
            out = std::move(raw);
            out_fmt = DF2_C_FMT_Q4_0;
            return true;
        }
        if (t->type == GGML_TYPE_BF16) {
            out = std::move(raw);
            out_fmt = DF2_C_FMT_BF16;
            return true;
        }
    } else if (t->type == GGML_TYPE_Q4_0) {
        out = std::move(raw);
        out_fmt = DF2_C_FMT_Q4_0;
        return true;
    }
    const ggml_type dst_type = force_q4 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0;
    if (!df2_convert_rows_to_q(raw.data(), t->type, t->nb[1], rows, cols, dst_type, out)) {
        return false;
    }
    out_fmt = force_q4 ? DF2_C_FMT_Q4_0 : DF2_C_FMT_Q8_0;
    return true;
}

// DSpine bridge projections: keep BF16 or F32 verbatim; convert anything else to F32.
static bool df2_read_dspine_bridge_tensor(const ggml_tensor * t, std::vector<uint8_t> & out, int32_t & out_fmt) {
    if (!t || !t->buffer) {
        return false;
    }
    if (t->type == GGML_TYPE_BF16 && ggml_is_contiguous(t)) {
        out.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, out.data(), 0, out.size());
        out_fmt = DF2_C_FMT_BF16;
        return true;
    }
    out_fmt = DF2_C_FMT_F32;
    return df2_read_tensor_as_f32(t, out);
}

// DSpine token codebook: keep Q8_0, Q4_0, BF16, or F32 verbatim; convert anything else to Q8_0.
static bool df2_read_dspine_codebook_tensor(const ggml_tensor * t, std::vector<uint8_t> & out, int32_t & out_fmt) {
    if (!t || !t->buffer) {
        return false;
    }
    const size_t rows = (size_t) t->ne[1];
    const size_t cols = (size_t) t->ne[0];
    std::vector<uint8_t> raw(rows * t->nb[1]);
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    if (t->type == GGML_TYPE_Q8_0) {
        out = std::move(raw);
        out_fmt = DF2_C_FMT_Q8_0;
        return true;
    }
    if (t->type == GGML_TYPE_Q4_0) {
        out = std::move(raw);
        out_fmt = DF2_C_FMT_Q4_0;
        return true;
    }
    if (t->type == GGML_TYPE_BF16) {
        out = std::move(raw);
        out_fmt = DF2_C_FMT_BF16;
        return true;
    }
    if (t->type == GGML_TYPE_F32) {
        out = std::move(raw);
        out_fmt = DF2_C_FMT_F32;
        return true;
    }
    if (!df2_convert_rows_to_q(raw.data(), t->type, t->nb[1], rows, cols, GGML_TYPE_Q8_0, out)) {
        return false;
    }
    out_fmt = DF2_C_FMT_Q8_0;
    return true;
}

// Build native GPU DFlash2 directly from a loaded DFlash2 GGUF llama_model (supports Q8_0, Q4_0, Q4_K_M, BF16, etc.,
// spliced FR65k, --spec-draft-vocab, full 248k vocab, and LLAMA_TP_VOCAB_SPLIT=1).
static void * df2_native_create_from_model(const llama_model * model_tgt, const llama_model * model_dft,
                                           const std::vector<int32_t> & cli_vocab, bool & out_gpu_embd, int32_t n_slots = 1) {
    out_gpu_embd = false;
    typedef void * (*init_t)(const df2_c_cfg *, const df2_c_tensor_desc *, int, const void *, int32_t,
                             const int32_t *, int64_t, const float *, char *, size_t);
    auto init = (init_t) df2_proc("ggml_backend_cuda_dflash2_init_tensors");
    if (!init || !model_tgt || !model_dft) {
        return nullptr;
    }
    const int dev_idx = df2_target_device_index(model_tgt, model_dft);
    if (dev_idx < 0) {
        return nullptr;
    }

    // Check DFlash2 / DSpine selector & geometry compatibility (fallback cleanly to ggml for non-matching architectures)
    const bool is_dspine = llama_model_is_dspine(model_dft);
    const int32_t top_k = llama_model_dflash_selector_top_k(model_dft);
    if (is_dspine ? (top_k != 16) : (top_k != 16 && top_k != 32)) {
        return nullptr;
    }
    char buf[64] = {};
    int32_t block_size = is_dspine ? 8 : 16;
    if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
        block_size = atoi(buf);
    }
    if (is_dspine ? (block_size != 8) : (block_size != 8 && block_size != 16)) {
        return nullptr;
    }
    // Reject exotic features not modeled by dflash2.cu (post norms, attention sinks, out scale, shared KV).
    // Note: scalar weight scales (*.scale, e.g. NVFP4) are folded directly during Q8_0/Q4_0 packing below.
    if (llama_model_get_tensor_by_name(model_dft, "blk.0.attn_post_norm.weight") ||
        llama_model_get_tensor_by_name(model_dft, "blk.0.ffn_post_norm.weight") ||
        llama_model_get_tensor_by_name(model_dft, "blk.0.attn_sinks.weight") ||
        llama_model_get_tensor_by_name(model_dft, "blk.0.out_scale.weight")) {
        return nullptr;
    }

    const ggml_tensor * t_fc      = llama_model_get_tensor_by_name(model_dft, "fc.weight");
    const ggml_tensor * t_hnorm   = llama_model_get_tensor_by_name(model_dft, "enc.output_norm.weight");
    const ggml_tensor * t_norm    = llama_model_get_tensor_by_name(model_dft, "output_norm.weight");
    const ggml_tensor * t_sel_h   = is_dspine ? nullptr : llama_model_get_tensor_by_name(model_dft, "selector_hidden.weight");
    const ggml_tensor * t_sel_p   = is_dspine ? nullptr : llama_model_get_tensor_by_name(model_dft, "selector_predecessor.weight");
    const ggml_tensor * t_sel_s   = is_dspine ? nullptr : llama_model_get_tensor_by_name(model_dft, "selector_successor.weight");
    const ggml_tensor * t_qnorm0  = llama_model_get_tensor_by_name(model_dft, "blk.0.attn_q_norm.weight");
    const ggml_tensor * t_gate0   = llama_model_get_tensor_by_name(model_dft, "blk.0.ffn_gate.weight");
    const ggml_tensor * t_cbase0  = is_dspine ? nullptr : llama_model_get_tensor_by_name(model_dft, "blk.0.attn_conv_base");
    const ggml_tensor * t_cproj0  = is_dspine ? nullptr : llama_model_get_tensor_by_name(model_dft, "blk.0.attn_conv_proj.weight");
    const ggml_tensor * t_v0      = llama_model_get_tensor_by_name(model_dft, "blk.0.attn_v.weight");
    const ggml_tensor * t_ds_cb   = is_dspine ? llama_model_get_tensor_by_name(model_dft, "dspine_codebook.weight") : nullptr;
    const ggml_tensor * t_ds_wg   = is_dspine ? llama_model_get_tensor_by_name(model_dft, "dspine_gate.weight") : nullptr;
    const ggml_tensor * t_ds_bg   = is_dspine ? llama_model_get_tensor_by_name(model_dft, "dspine_gate.bias") : nullptr;
    const ggml_tensor * t_ds_wpg  = is_dspine ? llama_model_get_tensor_by_name(model_dft, "dspine_pred_gate.weight") : nullptr;
    const ggml_tensor * t_ds_wpv  = is_dspine ? llama_model_get_tensor_by_name(model_dft, "dspine_prev.weight") : nullptr;
    if (!t_fc || !t_hnorm || !t_norm || !t_qnorm0 || !t_gate0 || !t_v0) {
        return nullptr;
    }
    int32_t k_conv = 2;
    int32_t ds_code = 0;
    int32_t ds_rank = 0;
    if (is_dspine) {
        if (!t_ds_cb || !t_ds_wg || !t_ds_bg || !t_ds_wpg || !t_ds_wpv || t_qnorm0->ne[0] != 128) {
            return nullptr;
        }
        ds_code = (int32_t) t_ds_cb->ne[0];
        ds_rank = (int32_t) t_ds_wg->ne[1];
        if (ds_code <= 0 || ds_code % 32 != 0 || ds_rank <= 0 || ds_rank % 32 != 0) {
            return nullptr;
        }
    } else {
        if (!t_sel_h || !t_sel_p || !t_sel_s || !t_cbase0 || !t_cproj0) {
            return nullptr;
        }
        k_conv = (int32_t) t_cbase0->ne[1];
        if ((k_conv != 2 && k_conv != 4) || t_sel_h->ne[1] != 256 || t_qnorm0->ne[0] != 128) {
            return nullptr;
        }
    }

    const int32_t N   = llama_model_n_embd(model_dft);
    const int32_t L   = llama_model_n_layer(model_dft);
    const int32_t NH  = llama_model_n_head(model_dft);
    const int32_t NKV = llama_model_n_head_kv(model_dft);
    const int32_t HD  = (int32_t) t_qnorm0->ne[0];
    const int32_t I   = (int32_t) t_gate0->ne[1];
    int32_t conv_group = 16;
    if (!is_dspine) {
        const int32_t dyn_rows = (int32_t) t_cproj0->ne[1];
        const int32_t conv_mult = 2 * k_conv;
        if (dyn_rows <= 0 || dyn_rows % conv_mult != 0 || N % (dyn_rows / conv_mult) != 0) {
            return nullptr;
        }
        conv_group = N / (dyn_rows / conv_mult);
    }
    const uint32_t all_l_mask   = L < 32 ? ((1u << L) - 1u) : ~0u;
    const uint32_t swa_mask     = is_dspine ? all_l_mask : (llama_model_swa_pattern_mask(model_dft) & all_l_mask);
    const uint32_t full_mask    = all_l_mask & ~swa_mask;
    const uint32_t rope_mask    = is_dspine ? all_l_mask : (llama_model_rope_pattern_mask(model_dft) & all_l_mask);
    const uint32_t no_rope_mask = all_l_mask & ~rope_mask;

    int32_t window = is_dspine ? df2_dspine_window_env() : llama_model_swa_window(model_dft);
    int32_t window_full = window;
    if (!is_dspine && full_mask != 0) {
        const char * fw_env = getenv("LLAMA_DFLASH_FULL_WINDOW");
        const int32_t req_fw = fw_env ? atoi(fw_env) : 4096;
        window_full = std::max(std::max(window, 1024), std::min(req_fw, 16384));
        if (window <= 0) {
            window = window_full;
        }
    }
    if (N != llama_model_n_embd(model_tgt) || window <= 0 || window > 16384 || window_full <= 0 || window_full > 16384 ||
        N < 512 || N > 8192 || (is_dspine ? (N % 512 != 0) : (N % 128 != 0)) || I % 512 != 0 || (NH * HD) % 512 != 0 ||
        L < 1 || L > 8 || NKV < 1 || NH < NKV || NH % NKV != 0) {
        return nullptr;
    }

    const int32_t * tap_ids = llama_model_target_layer_ids(model_dft);
    const uint32_t  n_taps  = llama_model_target_layer_ids_n(model_dft);
    if (!tap_ids || n_taps == 0 || n_taps > 8 || t_fc->ne[0] != (int64_t) n_taps * N) {
        return nullptr;
    }

    df2_c_cfg cfg = {};
    cfg.device         = dev_idx;
    cfg.n_embd         = N;
    cfg.n_layer        = L;
    cfg.n_head         = NH;
    cfg.n_head_kv      = NKV;
    cfg.head_dim       = HD;
    cfg.n_ff           = I;
    cfg.window         = window;
    cfg.conv_group     = conv_group;
    cfg.rank           = is_dspine ? ds_rank : (int32_t) t_sel_h->ne[1];
    cfg.mask_token     = (int32_t) llama_vocab_mask(llama_model_get_vocab(model_dft));
    cfg.n_taps         = (int32_t) n_taps;
    cfg.block_size     = block_size;
    cfg.conv_kernel    = k_conv;
    cfg.top_k          = top_k;
    cfg.no_rope_mask   = no_rope_mask;
    cfg.full_attn_mask = full_mask;
    cfg.window_full    = window_full;
    cfg.is_dspine      = is_dspine ? 1 : 0;
    cfg.dspine_code    = ds_code;
    cfg.n_slots        = std::max(1, n_slots);
    for (uint32_t i = 0; i < n_taps; ++i) {
        cfg.taps[i] = tap_ids[i];
    }
    cfg.rope_theta = 10000.0f;
    cfg.rms_eps    = 1e-6f;
    if (llama_model_meta_val_str(model_dft, "dflash.rope.freq_base", buf, sizeof(buf)) >= 0) {
        cfg.rope_theta = (float) atof(buf);
    }
    if (llama_model_meta_val_str(model_dft, "dflash.attention.layer_norm_rms_epsilon", buf, sizeof(buf)) >= 0) {
        cfg.rms_eps = (float) atof(buf);
    }
    if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0 && strcmp(buf, "true") == 0) {
        cfg.causal = 1;
    } else if (is_dspine) {
        cfg.causal = 1;
    }
    if (is_dspine && !cfg.causal) {
        return nullptr;
    }
    if (llama_model_meta_val_str(model_dft, "dflash.logit_scale", buf, sizeof(buf)) >= 0) {
        cfg.logit_scale = (float) atof(buf);
    }
    if (llama_model_meta_val_str(model_dft, "dflash.final_logit_softcapping", buf, sizeof(buf)) >= 0) {
        cfg.logit_softcap = (float) atof(buf);
    }

    const ggml_tensor * te = llama_model_get_tensor_by_name(model_tgt, "token_embd.weight");
    if (!te) {
        return nullptr;
    }
    std::vector<float> mask(N);
    std::vector<uint8_t> tmp_row;
    if (!df2_embd_row(te, cfg.mask_token, N, tmp_row, mask.data())) {
        return nullptr;
    }
    if (llama_model_meta_val_str(model_dft, "dflash.embedding_scale", buf, sizeof(buf)) >= 0) {
        const float es = (float) atof(buf);
        if (es != 0.0f) {
            for (float & v : mask) { v *= es; }
        }
    }

    const bool force_w_q4 = getenv("LLAMA_DFLASH_WEIGHT_Q4") && atoi(getenv("LLAMA_DFLASH_WEIGHT_Q4")) != 0;
    const bool force_h_q4 = getenv("LLAMA_DFLASH_HEAD_Q4")   && atoi(getenv("LLAMA_DFLASH_HEAD_Q4"))   != 0;

    // Collect all body + selector tensors into contiguous host buffers
    struct OwnedTensor {
        std::string          name;
        std::vector<uint8_t> data;
        int32_t              fmt  = DF2_C_FMT_F32;
        int64_t              rows = 0;
        int64_t              cols = 0;
    };
    std::vector<OwnedTensor> owned;
    owned.reserve((size_t) (6 + L * 15));

    auto add_f32 = [&](const char * canon, const ggml_tensor * t) -> bool {
        if (!t) { return false; }
        OwnedTensor o;
        o.name = canon;
        o.fmt  = DF2_C_FMT_F32;
        o.rows = ggml_nelements(t);
        o.cols = 1;
        if (!df2_read_tensor_as_f32(t, o.data)) { return false; }
        owned.push_back(std::move(o));
        return true;
    };
    auto add_mat = [&](const char * canon, const ggml_tensor * t, const ggml_tensor * t_scale = nullptr) -> bool {
        if (!t) { return false; }
        OwnedTensor o;
        o.name = canon;
        o.cols = t->ne[0];
        o.rows = t->ne[1];
        if (!df2_read_matrix_tensor(t, force_w_q4, o.data, o.fmt, t_scale)) { return false; }
        owned.push_back(std::move(o));
        return true;
    };
    auto add_cb = [&](const char * canon, const ggml_tensor * t) -> bool {
        if (!t) { return false; }
        OwnedTensor o;
        o.name = canon;
        o.cols = t->ne[0];
        o.rows = t->ne[1];
        if (!df2_read_codebook_tensor(t, force_w_q4, o.data, o.fmt)) { return false; }
        owned.push_back(std::move(o));
        return true;
    };

    auto add_bridge = [&](const char * canon, const ggml_tensor * t) -> bool {
        if (!t) { return false; }
        OwnedTensor o;
        o.name = canon;
        o.cols = t->ne[0];
        o.rows = t->ne[1];
        if (!df2_read_dspine_bridge_tensor(t, o.data, o.fmt)) { return false; }
        owned.push_back(std::move(o));
        return true;
    };
    auto add_dspine_cb = [&](const char * canon, const ggml_tensor * t) -> bool {
        if (!t) { return false; }
        OwnedTensor o;
        o.name = canon;
        o.cols = t->ne[0];
        o.rows = t->ne[1];
        if (!df2_read_dspine_codebook_tensor(t, o.data, o.fmt)) { return false; }
        owned.push_back(std::move(o));
        return true;
    };

    if (!add_mat("fc.weight", t_fc, llama_model_get_tensor_by_name(model_dft, "fc.scale")) ||
        !add_f32("hidden_norm.weight", t_hnorm) ||
        !add_f32("norm.weight", t_norm)) {
        return nullptr;
    }
    if (is_dspine) {
        if (!add_dspine_cb("dspine_codebook.weight", t_ds_cb) ||
            !add_bridge   ("dspine_gate.weight", t_ds_wg) ||
            !add_f32      ("dspine_gate.bias", t_ds_bg) ||
            !add_bridge   ("dspine_pred_gate.weight", t_ds_wpg) ||
            !add_bridge   ("dspine_prev.weight", t_ds_wpv)) {
            return nullptr;
        }
    } else {
        if (!add_mat("candidate_selector.hidden_projection.weight", t_sel_h) ||
            !add_cb ("candidate_selector.predecessor_codebook", t_sel_p) ||
            !add_cb ("candidate_selector.successor_codebook", t_sel_s)) {
            return nullptr;
        }
    }

    for (int l = 0; l < L; ++l) {
        const std::string gp = "blk." + std::to_string(l) + ".";
        const std::string cp = "layers." + std::to_string(l) + ".";
        if (!add_f32((cp + "input_layernorm.weight").c_str(),          llama_model_get_tensor_by_name(model_dft, (gp + "attn_norm.weight").c_str())) ||
            !add_f32((cp + "post_attention_layernorm.weight").c_str(), llama_model_get_tensor_by_name(model_dft, (gp + "ffn_norm.weight").c_str())) ||
            !add_mat((cp + "self_attn.q_proj.weight").c_str(),         llama_model_get_tensor_by_name(model_dft, (gp + "attn_q.weight").c_str()),      llama_model_get_tensor_by_name(model_dft, (gp + "attn_q.scale").c_str())) ||
            !add_mat((cp + "self_attn.k_proj.weight").c_str(),         llama_model_get_tensor_by_name(model_dft, (gp + "attn_k.weight").c_str()),      llama_model_get_tensor_by_name(model_dft, (gp + "attn_k.scale").c_str())) ||
            !add_mat((cp + "self_attn.v_proj.weight").c_str(),         llama_model_get_tensor_by_name(model_dft, (gp + "attn_v.weight").c_str()),      llama_model_get_tensor_by_name(model_dft, (gp + "attn_v.scale").c_str())) ||
            !add_mat((cp + "self_attn.o_proj.weight").c_str(),         llama_model_get_tensor_by_name(model_dft, (gp + "attn_output.weight").c_str()), llama_model_get_tensor_by_name(model_dft, (gp + "attn_output.scale").c_str())) ||
            !add_f32((cp + "self_attn.q_norm.weight").c_str(),         llama_model_get_tensor_by_name(model_dft, (gp + "attn_q_norm.weight").c_str())) ||
            !add_f32((cp + "self_attn.k_norm.weight").c_str(),         llama_model_get_tensor_by_name(model_dft, (gp + "attn_k_norm.weight").c_str())) ||
            !add_mat((cp + "mlp.gate_proj.weight").c_str(),            llama_model_get_tensor_by_name(model_dft, (gp + "ffn_gate.weight").c_str()),    llama_model_get_tensor_by_name(model_dft, (gp + "ffn_gate.scale").c_str())) ||
            !add_mat((cp + "mlp.up_proj.weight").c_str(),              llama_model_get_tensor_by_name(model_dft, (gp + "ffn_up.weight").c_str()),      llama_model_get_tensor_by_name(model_dft, (gp + "ffn_up.scale").c_str())) ||
            !add_mat((cp + "mlp.down_proj.weight").c_str(),            llama_model_get_tensor_by_name(model_dft, (gp + "ffn_down.weight").c_str()),    llama_model_get_tensor_by_name(model_dft, (gp + "ffn_down.scale").c_str()))) {
            return nullptr;
        }
        if (is_dspine) {
            if (!add_bridge((cp + "dspine_read.weight").c_str(),  llama_model_get_tensor_by_name(model_dft, (gp + "dspine_read.weight").c_str())) ||
                !add_bridge((cp + "dspine_write.weight").c_str(), llama_model_get_tensor_by_name(model_dft, (gp + "dspine_write.weight").c_str()))) {
                return nullptr;
            }
        } else {
            if (!add_f32((cp + "attention_conv.base_kernel").c_str(),              llama_model_get_tensor_by_name(model_dft, (gp + "attn_conv_base").c_str())) ||
                !add_mat((cp + "attention_conv.kernel_projection.weight").c_str(), llama_model_get_tensor_by_name(model_dft, (gp + "attn_conv_proj.weight").c_str())) ||
                !add_f32((cp + "mlp_conv.base_kernel").c_str(),                    llama_model_get_tensor_by_name(model_dft, (gp + "ffn_conv_base").c_str())) ||
                !add_mat((cp + "mlp_conv.kernel_projection.weight").c_str(),       llama_model_get_tensor_by_name(model_dft, (gp + "ffn_conv_proj.weight").c_str()))) {
                return nullptr;
            }
        }
    }

    // Resolve draft LM head rows & vocabulary mapping across all 4 modes:
    //  1) --spec-draft-vocab (CLI vocab list) -> read from target output (or GGUF shard under LLAMA_TP_VOCAB_SPLIT=1)
    //  2) model_dft has spliced output.weight + d2t (e.g. FR65k) -> read directly from model_dft->output
    //  3) model_dft has d2t only -> read d2t rows from target output (or shard under LLAMA_TP_VOCAB_SPLIT=1)
    //  4) full vocab -> read model_dft->output if present, else full target output (or shard)
    std::vector<int32_t> vocab;
    const bool use_vocab_map = !cli_vocab.empty() || llama_model_get_tensor_by_name(model_dft, "d2t") != nullptr;
    std::vector<uint8_t> head_raw;
    ggml_type head_src_type = GGML_TYPE_COUNT;
    size_t    head_src_rb   = 0;
    int64_t   n_head_rows   = 0;

    const ggml_tensor * dft_out = llama_model_get_tensor_by_name(model_dft, "output.weight");
    const ggml_tensor * dft_d2t = llama_model_get_tensor_by_name(model_dft, "d2t");
    const int64_t n_vocab_full  = llama_vocab_n_tokens(llama_model_get_vocab(model_dft));

    if (!cli_vocab.empty()) {
        vocab = cli_vocab;
        n_head_rows = (int64_t) vocab.size();
        int32_t t_int = 0;
        if (dft_out && !dft_d2t && dft_out->ne[1] == n_vocab_full) {
            head_src_type = dft_out->type;
            head_src_rb   = dft_out->nb[1];
            head_raw.resize((size_t) n_head_rows * head_src_rb);
            for (int64_t i = 0; i < n_head_rows; ++i) {
                ggml_backend_tensor_get(dft_out, head_raw.data() + (size_t) i * head_src_rb, (size_t) vocab[(size_t) i] * head_src_rb, head_src_rb);
            }
        } else {
            if (!llama_model_read_output_rows(model_tgt, nullptr, 0, nullptr, &t_int, &head_src_rb, nullptr)) {
                LOG_ERR("%s: native DFlash2 cannot read target output.weight for --spec-draft-vocab\n", __func__);
                return nullptr;
            }
            head_src_type = (ggml_type) t_int;
            head_raw.resize((size_t) n_head_rows * head_src_rb);
            if (!llama_model_read_output_rows(model_tgt, vocab.data(), vocab.size(), head_raw.data(), nullptr, nullptr, nullptr)) {
                return nullptr;
            }
        }
    } else if (dft_out && dft_d2t && dft_d2t->type == GGML_TYPE_I64 && dft_out->ne[1] == dft_d2t->ne[0]) {
        std::vector<int64_t> v64((size_t) dft_d2t->ne[0]);
        ggml_backend_tensor_get(dft_d2t, v64.data(), 0, ggml_nbytes(dft_d2t));
        vocab.assign(v64.begin(), v64.end());
        n_head_rows   = dft_out->ne[1];
        head_src_type = dft_out->type;
        head_src_rb   = dft_out->nb[1];
        head_raw.resize(ggml_nbytes(dft_out));
        ggml_backend_tensor_get(dft_out, head_raw.data(), 0, head_raw.size());
    } else if (dft_d2t && dft_d2t->type == GGML_TYPE_I64) {
        std::vector<int64_t> v64((size_t) dft_d2t->ne[0]);
        ggml_backend_tensor_get(dft_d2t, v64.data(), 0, ggml_nbytes(dft_d2t));
        vocab.assign(v64.begin(), v64.end());
        n_head_rows = (int64_t) vocab.size();
        int32_t t_int = 0;
        if (!llama_model_read_output_rows(model_tgt, nullptr, 0, nullptr, &t_int, &head_src_rb, nullptr)) {
            return nullptr;
        }
        head_src_type = (ggml_type) t_int;
        head_raw.resize((size_t) n_head_rows * head_src_rb);
        if (!llama_model_read_output_rows(model_tgt, vocab.data(), vocab.size(), head_raw.data(), nullptr, nullptr, nullptr)) {
            return nullptr;
        }
    } else if (dft_out && dft_out->ne[1] == n_vocab_full) {
        n_head_rows   = dft_out->ne[1];
        head_src_type = dft_out->type;
        head_src_rb   = dft_out->nb[1];
        head_raw.resize(ggml_nbytes(dft_out));
        ggml_backend_tensor_get(dft_out, head_raw.data(), 0, head_raw.size());
    } else {
        int32_t t_int = 0;
        int64_t full_v = 0;
        if (!llama_model_read_output_rows(model_tgt, nullptr, 0, nullptr, &t_int, &head_src_rb, &full_v) || full_v != n_vocab_full) {
            return nullptr;
        }
        n_head_rows   = full_v;
        head_src_type = (ggml_type) t_int;
        head_raw.resize((size_t) n_head_rows * head_src_rb);
        if (!llama_model_read_output_rows(model_tgt, nullptr, 0, head_raw.data(), nullptr, nullptr, nullptr)) {
            return nullptr;
        }
    }

    const ggml_tensor * head_scale_t = (dft_out && (dft_out->ne[1] == n_vocab_full || (dft_d2t && dft_out->ne[1] == dft_d2t->ne[0])))
        ? llama_model_get_tensor_by_name(model_dft, "output.scale")
        : llama_model_get_tensor_by_name(model_tgt, "output.scale");
    const float head_scale = df2_read_scalar_f32(head_scale_t, 1.0f);

    int32_t head_fmt = DF2_C_FMT_Q8_0;
    std::vector<uint8_t> head_q;
    if (head_scale == 1.0f && !force_h_q4 && head_src_type == GGML_TYPE_Q8_0) {
        head_q   = std::move(head_raw);
        head_fmt = DF2_C_FMT_Q8_0;
    } else if (head_scale == 1.0f && head_src_type == GGML_TYPE_Q4_0) {
        head_q   = std::move(head_raw);
        head_fmt = DF2_C_FMT_Q4_0;
    } else {
        const ggml_type dst_t = force_h_q4 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0;
        if (!df2_convert_rows_to_q(head_raw.data(), head_src_type, head_src_rb, n_head_rows, N, dst_t, head_q, head_scale)) {
            return nullptr;
        }
        head_fmt = force_h_q4 ? DF2_C_FMT_Q4_0 : DF2_C_FMT_Q8_0;
        head_raw.clear();
        head_raw.shrink_to_fit();
    }

    std::vector<df2_c_tensor_desc> descs;
    descs.reserve(owned.size());
    for (const auto & o : owned) {
        descs.push_back({ o.name.c_str(), o.data.data(), o.fmt, o.rows, o.cols, o.data.size() });
    }

    char err[512] = {};
    void * d = init(&cfg, descs.data(), (int) descs.size(), head_q.data(), head_fmt,
                    use_vocab_map ? vocab.data() : nullptr, n_head_rows, mask.data(), err, sizeof(err));
    if (!d) {
        LOG_WRN("%s: native GGUF GPU DFlash2 unavailable (%s), falling back to ggml drafter\n", __func__, err);
        return nullptr;
    }
    out_gpu_embd = df2_try_bind_gpu_tok_embd(d, dev_idx, model_tgt, model_dft);
    return d;
}

static void * df2_native_create(const char * pack, const llama_model * model_tgt, const llama_model * model_dft, bool & out_gpu_embd) {
    out_gpu_embd = false;
    typedef void * (*init_t)(int, const char *, const void *, int64_t, const int32_t *, int64_t, const float *, int, char *, size_t);
    auto init = (init_t) df2_proc("ggml_backend_cuda_dflash2_init");
    const ggml_tensor * head = llama_model_get_tensor_by_name(model_tgt, "output.weight");
    const ggml_tensor * d2t  = llama_model_get_tensor_by_name(model_dft, "d2t");
    const ggml_tensor * te   = llama_model_get_tensor_by_name(model_tgt, "token_embd.weight");
    const int dev_idx = df2_target_device_index(model_tgt, model_dft);
    if (!init || dev_idx < 0 || !head || head->type != GGML_TYPE_Q8_0 || !d2t || d2t->type != GGML_TYPE_I64 || !te) {
        LOG_ERR("%s: LLAMA_DFLASH_PACK: needs the GPU backend's drafter, the target's Q8_0 head and token table, a draft with a d2t "
                "(a reduced vocabulary, frspec-sidecar.py)\n", __func__);
        return nullptr;
    }
    if (head->ne[1] != llama_vocab_n_tokens(llama_model_get_vocab(model_dft))) {
        LOG_ERR("%s: LLAMA_DFLASH_PACK: target output.weight is vocab-split (%lld rows); use native GGUF DFlash2 (unset LLAMA_DFLASH_PACK) or LLAMA_TP_VOCAB_SPLIT=0\n",
                __func__, (long long) head->ne[1]);
        return nullptr;
    }
    auto is_hp_planar = (bool (*)(const ggml_tensor *)) df2_proc("ggml_backend_cuda_head_prune_is_planar");
    if (is_hp_planar && is_hp_planar(head)) {
        LOG_ERR("%s: LLAMA_DFLASH_PACK: target output.weight is rewritten in place as 4-bit planes (GGML_CUDA_HEAD_PRUNE); use native GGUF DFlash2 (unset LLAMA_DFLASH_PACK) or set GGML_CUDA_HEAD_PRUNE=0\n",
                __func__);
        return nullptr;
    }
    std::vector<int64_t> v64(ggml_nelements(d2t));
    ggml_backend_tensor_get(d2t, v64.data(), 0, ggml_nbytes(d2t));
    std::vector<int32_t> vocab(v64.begin(), v64.end());
    const int64_t n_embd = llama_model_n_embd(model_tgt);
    std::vector<float>   mask(n_embd);
    std::vector<uint8_t> row;
    if (!df2_embd_row(te, llama_vocab_mask(llama_model_get_vocab(model_dft)), n_embd, row, mask.data())) {
        LOG_ERR("%s: LLAMA_DFLASH_PACK: the target's token table cannot be read as floats\n", __func__);
        return nullptr;
    }
    char err[512] = {};
    char cbuf[16] = {};
    const int causal = llama_model_meta_val_str(model_dft, "dflash.attention.causal", cbuf, sizeof(cbuf)) >= 0 && strcmp(cbuf, "true") == 0;
    void * d = init(dev_idx, pack, head->data, (int64_t) head->nb[1], vocab.data(), (int64_t) vocab.size(), mask.data(), causal, err, sizeof(err));
    if (!d) {
        LOG_ERR("%s: LLAMA_DFLASH_PACK: %s\n", __func__, err);
        return nullptr;
    }
    out_gpu_embd = df2_try_bind_gpu_tok_embd(d, dev_idx, model_tgt, model_dft);
    return d;
}

static void * g_df2_pre          = nullptr;
static bool   g_df2_pre_gpu_embd = false;
static std::string g_df2_pre_src;

// Phase 2B deferred init: build native GPU DFlash2 inside target moe-cache after moe-cache sizes itself
// so WDDM/ROCr never sees a startup cudaMalloc high-water mark from [blob | dhead | tmp | rows].
static bool                 g_df2_defer_evict = false;
static int32_t              g_df2_defer_n_slots = 1;
static std::vector<int32_t> g_df2_defer_vocab;
static std::string          g_df2_defer_pack;
static std::string          g_df2_defer_src;

static bool df2_native_can_create(const llama_model * model_tgt, const llama_model * model_dft) {
    if (!model_tgt || !model_dft || !df2_proc("ggml_backend_cuda_dflash2_init_tensors")) {
        return false;
    }
    if (df2_target_device_index(model_tgt, model_dft) < 0) {
        return false;
    }
    const bool is_dspine = llama_model_is_dspine(model_dft);
    const int32_t top_k = llama_model_dflash_selector_top_k(model_dft);
    if (is_dspine ? (top_k != 16) : (top_k != 16 && top_k != 32)) {
        return false;
    }
    char buf[64] = {};
    int32_t block_size = is_dspine ? 8 : 16;
    if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
        block_size = atoi(buf);
    }
    if (is_dspine ? (block_size != 8) : (block_size != 8 && block_size != 16)) {
        return false;
    }
    if (llama_model_get_tensor_by_name(model_dft, "blk.0.attn_post_norm.weight") ||
        llama_model_get_tensor_by_name(model_dft, "blk.0.ffn_post_norm.weight") ||
        llama_model_get_tensor_by_name(model_dft, "blk.0.attn_sinks.weight") ||
        llama_model_get_tensor_by_name(model_dft, "blk.0.out_scale.weight")) {
        return false;
    }
    return llama_model_get_tensor_by_name(model_dft, "fc.weight") != nullptr &&
           llama_model_get_tensor_by_name(model_dft, "enc.output_norm.weight") != nullptr &&
           llama_model_get_tensor_by_name(model_dft, "output_norm.weight") != nullptr;
}

static void * g_ds2_pre          = nullptr;
static std::string g_ds2_pre_src;

struct ds2_c_kv_desc {
    const void * k_data;
    const void * v_data;
    int32_t      k_type;
    int32_t      v_type;
    size_t       k_row_bytes;
    size_t       v_row_bytes;
    int32_t      n_kvh;
    int32_t      head_dim;
    int32_t      n_cells;
    int32_t      n_rot_k;
    int32_t      n_rot_v;
    const void * peer_k_data;
    const void * peer_v_data;
    int32_t      peer_dev;
};

struct ds2_c_gdn_desc {
    const void * s_data;
    int32_t      n_hv;
    int32_t      head_dim;
    int64_t      cell_stride_f32;
    const void * peer_s_data;
    int32_t      peer_dev;
};

static void * ds2_native_create_gguf(const std::string & gguf_path, const llama_model * model_tgt) {
    typedef void * (*init_t)(int, const char *, const void *, int32_t, size_t, bool,
                             const void *, int32_t, size_t, bool, int32_t, char *, size_t);
    auto init = (init_t) df2_proc("ggml_backend_cuda_dspine2_init_gguf");
    if (!init || !model_tgt) {
        return nullptr;
    }
    const int dev_idx = df2_target_device_index(model_tgt, nullptr);
    if (dev_idx < 0) {
        return nullptr;
    }
    ggml_backend_reg_t reg = df2_reg();
    const ggml_tensor * te = llama_model_get_tensor_by_name(model_tgt, "token_embd.weight");
    if (!te || !te->buffer) {
        LOG_ERR("%s: DSpine2 requires target token_embd.weight\n", __func__);
        return nullptr;
    }
    const int32_t n_vocab_full = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));
    std::vector<uint8_t> emb_host, head_host;
    const void * emb_ptr = nullptr;
    int32_t emb_type = (int32_t) te->type;
    size_t emb_rb = te->nb[1];
    bool emb_is_dev = false;
    ggml_backend_dev_t te_dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(te->buffer));
    if (df2_dev_ordinal(reg, te_dev) == dev_idx && te->ne[1] >= n_vocab_full && te->data) {
        emb_ptr = te->data;
        emb_is_dev = true;
    } else {
        emb_host.resize(ggml_nbytes(te));
        ggml_backend_tensor_get(te, emb_host.data(), 0, emb_host.size());
        emb_ptr = emb_host.data();
    }

    const ggml_tensor * to = llama_model_get_tensor_by_name(model_tgt, "output.weight");
    auto is_hp_planar = (bool (*)(const ggml_tensor *)) df2_proc("ggml_backend_cuda_head_prune_is_planar");
    const bool to_is_hp_planar = to && is_hp_planar && is_hp_planar(to);
    const void * lm_ptr = nullptr;
    int32_t lm_type = 0;
    size_t lm_rb = 0;
    bool lm_is_dev = false;
    if (to && !to_is_hp_planar && to->buffer && to->ne[1] >= n_vocab_full && to->data &&
            df2_dev_ordinal(reg, ggml_backend_buft_get_device(ggml_backend_buffer_get_type(to->buffer))) == dev_idx) {
        lm_ptr = to->data;
        lm_type = (int32_t) to->type;
        lm_rb = to->nb[1];
        lm_is_dev = true;
    } else {
        int64_t n_v = 0;
        if (!llama_model_read_output_rows(model_tgt, nullptr, 0, nullptr, &lm_type, &lm_rb, &n_v)) {
            LOG_ERR("%s: DSpine2 cannot read target output.weight\n", __func__);
            return nullptr;
        }
        head_host.resize((size_t) n_v * lm_rb);
        if (!llama_model_read_output_rows(model_tgt, nullptr, 0, head_host.data(), nullptr, nullptr, nullptr)) {
            LOG_ERR("%s: DSpine2 failed reading full output.weight rows\n", __func__);
            return nullptr;
        }
        lm_ptr = head_host.data();
    }

    const int32_t head_q4 = (getenv("LLAMA_DSPINE2_HEAD_Q4") && atoi(getenv("LLAMA_DSPINE2_HEAD_Q4")) != 0) ? 1 : 0;
    char err[512] = {};
    void * d = init(dev_idx, gguf_path.c_str(),
                    emb_ptr, emb_type, emb_rb, emb_is_dev,
                    lm_ptr,  lm_type,  lm_rb,  lm_is_dev,
                    head_q4, err, sizeof(err));
    if (!d) {
        LOG_ERR("%s: DSpine2 native init failed: %s\n", __func__, err);
        return nullptr;
    }
    LOG_INF("%s: loaded native GPU DSpine2 drafter '%s' on dev=%d (embd_dev=%d, lm_dev=%d, head_q4=%d)\n",
            __func__, gguf_path.c_str(), dev_idx, (int) emb_is_dev, (int) lm_is_dev, head_q4);
    return d;
}

struct common_speculative_impl_draft_dspine2 : public common_speculative_impl {
    common_params_speculative_draft params;
    void * d = nullptr;
    int32_t aux_layers[5] = {};
    int32_t qsa_layers[5] = {};
    int32_t gdn_layers[2] = {};
    int32_t mask_tok = 248077;
    bool sinks_bound = false;
    int32_t last_seq_len = 0;
    double sum_ms = 0.0;
    uint64_t n_draft_calls = 0;

    typedef void (*free_t)(void *);
    typedef int (*taps_t)(const void *, int32_t *, int, int32_t *, int, int32_t *, int);
    typedef int32_t (*mask_t)(const void *);
    typedef void (*state_bufs_t)(void *, int32_t **, int32_t **, int32_t **);
    typedef void (*reset_t)(void *);
    typedef void (*commit_t)(void *, bool, int32_t, int32_t, const float *, int32_t,
                             const float * const *, int32_t, const float * const *, int32_t, const int32_t *);
    typedef bool (*draft_st_t)(void *, int32_t, int64_t, int32_t,
                               const ds2_c_kv_desc * const *, const ds2_c_gdn_desc * const *,
                               const int32_t *, int32_t *, float *);
    typedef float (*time_t)(const void *);
    typedef void (*sink_set_t)(const void *, int32_t *, int32_t *, int32_t *, int32_t, int32_t);

    free_t       fn_free = nullptr;
    state_bufs_t fn_state_bufs = nullptr;
    reset_t      fn_reset = nullptr;
    commit_t     fn_commit = nullptr;
    draft_st_t   fn_draft = nullptr;
    time_t       fn_time = nullptr;
    sink_set_t   fn_sink_set = nullptr;

    common_speculative_impl_draft_dspine2(const common_params_speculative & sp, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE2, n_seq, std::min(7, std::max(1, sp.draft.n_max)))
        , params(sp.draft) {
        d = g_ds2_pre;
        g_ds2_pre = nullptr;
        g_ds2_pre_src.clear();
        GGML_ASSERT(d && params.ctx_tgt && "DSpine2 requires preloaded native engine and ctx_tgt");

        fn_free       = (free_t)       df2_proc("ggml_backend_cuda_dspine2_free");
        fn_state_bufs = (state_bufs_t) df2_proc("ggml_backend_cuda_dspine2_state_buffers");
        fn_reset      = (reset_t)      df2_proc("ggml_backend_cuda_dspine2_reset_state");
        fn_commit     = (commit_t)     df2_proc("ggml_backend_cuda_dspine2_commit_step");
        fn_draft      = (draft_st_t)   df2_proc("ggml_backend_cuda_dspine2_draft_state");
        fn_time       = (time_t)       df2_proc("ggml_backend_cuda_dspine2_last_timing_ms");
        fn_sink_set   = (sink_set_t)   df2_proc("ggml_backend_cuda_qsa_sel_sink_set");
        auto fn_taps  = (taps_t)       df2_proc("ggml_backend_cuda_dspine2_taps");
        auto fn_mask  = (mask_t)       df2_proc("ggml_backend_cuda_dspine2_mask_token");

        GGML_ASSERT(fn_free && fn_state_bufs && fn_reset && fn_commit && fn_draft && fn_sink_set && fn_taps);
        fn_taps(d, aux_layers, 5, qsa_layers, 5, gdn_layers, 2);
        if (fn_mask) mask_tok = fn_mask(d);

        // Enable device-only taps for aux_prev[0..4] (cap_lid = target_layer + 1) and gdn_bnd_x[0..1]
        auto * ctx_tgt = params.ctx_tgt;
        for (int i = 0; i < 5; ++i) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) (aux_layers[i] + 1), true);
        }
        for (int g = 0; g < 2; ++g) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) gdn_layers[g], true);
        }
        llama_set_embeddings_layer_inp_tail(ctx_tgt, 8);
        llama_set_embeddings_layer_inp_dev_only(ctx_tgt, true);
        llama_set_keep_embd_dev(ctx_tgt, true);

        if (params.n_max > 7) {
            params.n_max = 7;
        }
        this->n_max = params.n_max;
        LOG_INF("%s: DSpine2 active: n_max=%d, aux_cap=[%d,%d,%d,%d,%d], qsa=[%d,%d,%d,%d,%d], gdn=[%d,%d]\n",
                __func__, this->n_max,
                aux_layers[0]+1, aux_layers[1]+1, aux_layers[2]+1, aux_layers[3]+1, aux_layers[4]+1,
                qsa_layers[0], qsa_layers[1], qsa_layers[2], qsa_layers[3], qsa_layers[4],
                gdn_layers[0], gdn_layers[1]);
    }

    ~common_speculative_impl_draft_dspine2() override {
        if (fn_sink_set) {
            fn_sink_set(nullptr, nullptr, nullptr, nullptr, 0, 0);
        }
        if (d && fn_free) {
            fn_free(d);
            d = nullptr;
        }
    }

    void ensure_sinks_bound() {
        if (sinks_bound || !fn_sink_set || !d) return;
        int32_t * sl[5] = {}, * sc[5] = {}, * st[5] = {};
        fn_state_bufs(d, sl, sc, st);
        int ok_cnt = 0;
        for (int i = 0; i < 5; ++i) {
            llama_dspine2_kv_info ki = {};
            if (llama_get_dspine2_kv_layer(params.ctx_tgt, qsa_layers[i], &ki) && ki.k_data) {
                fn_sink_set(ki.k_data, sl[i], sc[i], st[i], 8, 2304);
                ok_cnt++;
            }
        }
        if (ok_cnt == 5) {
            sinks_bound = true;
        }
    }

    void commit_from_target(bool is_extend, int32_t commit_len, int32_t seq_len) {
        if (!d || !fn_commit) return;
        auto * ctx_tgt = params.ctx_tgt;
        int64_t embd_rows = 0;
        const float * d_embd = llama_get_embd_dev(ctx_tgt, &embd_rows);
        const float * d_aux[5] = {};
        int64_t aux_rows = 0;
        for (int i = 0; i < 5; ++i) {
            int64_t r0 = 0, nr = 0;
            d_aux[i] = llama_get_layer_inp_dev(ctx_tgt, (uint32_t) (aux_layers[i] + 1), &r0, &nr);
            if (i == 0) aux_rows = nr;
        }
        const float * d_gdn[2] = {};
        int64_t gdn_rows = 0;
        for (int g = 0; g < 2; ++g) {
            int64_t r0 = 0, nr = 0;
            d_gdn[g] = llama_get_layer_inp_dev(ctx_tgt, (uint32_t) gdn_layers[g], &r0, &nr);
            if (g == 0) gdn_rows = nr;
        }
        int32_t n_kv_used[5] = {};
        for (int i = 0; i < 5; ++i) {
            llama_dspine2_kv_info ki = {};
            if (llama_get_dspine2_kv_layer(ctx_tgt, qsa_layers[i], &ki)) {
                n_kv_used[i] = ki.n_kv_used;
            }
        }
        fn_commit(d, is_extend, commit_len, seq_len,
                  d_embd, (int32_t) embd_rows,
                  d_aux,  (int32_t) aux_rows,
                  d_gdn,  (int32_t) gdn_rows,
                  n_kv_used);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id != 0 || !d) return;
        ensure_sinks_bound();
        fn_reset(d);
        last_seq_len = (int32_t) prompt.size();
        commit_from_target(true, std::max(1, std::min(last_seq_len, 8)), last_seq_len);
    }

    bool process(const common_batch &) override { return true; }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_UNUSED(is_other);
        // WP 2.1: always advance DSpine2 sequence state even when preempted by n-gram drafter
        if (seq_id != 0 || !d) return;
        ensure_sinks_bound();
        const int32_t cl = (int32_t) n_accepted + 1;
        last_seq_len += cl;
        commit_from_target(false, cl, last_seq_len);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        if (dparams.empty() || !dparams[0].drafting || !d) return;
        ensure_sinks_bound();
        auto & dp = dparams[0];
        auto * ctx_tgt = params.ctx_tgt;

        llama_dspine2_kv_info kvi[5] = {};
        ds2_c_kv_desc kvd[5] = {};
        const ds2_c_kv_desc * kvd_p[5] = {};
        for (int i = 0; i < 5; ++i) {
            if (!llama_get_dspine2_kv_layer(ctx_tgt, qsa_layers[i], &kvi[i])) {
                static bool logged = false;
                if (!logged) { logged = true; LOG_WRN("dspine2 draft: get_kv_layer(%d) returned false\n", qsa_layers[i]); }
                return;
            }
            kvd[i] = {
                kvi[i].k_data, kvi[i].v_data, kvi[i].k_type, kvi[i].v_type,
                kvi[i].k_row_bytes, kvi[i].v_row_bytes, kvi[i].n_kvh, kvi[i].head_dim,
                kvi[i].n_cells, kvi[i].n_rot_k, kvi[i].n_rot_v,
                kvi[i].peer_k_data, kvi[i].peer_v_data, kvi[i].peer_dev
            };
            kvd_p[i] = &kvd[i];
        }
        llama_dspine2_gdn_info gdi[2] = {};
        ds2_c_gdn_desc gdd[2] = {};
        const ds2_c_gdn_desc * gdd_p[2] = {};
        int32_t gdn_cells[2] = { -1, -1 };
        for (int g = 0; g < 2; ++g) {
            if (!llama_get_dspine2_gdn_layer(ctx_tgt, gdn_layers[g], 0, &gdi[g])) {
                static bool logged = false;
                if (!logged) { logged = true; LOG_WRN("dspine2 draft: get_gdn_layer(%d) returned false\n", gdn_layers[g]); }
                return;
            }
            gdd[g] = {
                gdi[g].s_data, gdi[g].n_hv, gdi[g].head_dim, gdi[g].cell_stride_f32,
                gdi[g].peer_s_data, gdi[g].peer_dev
            };
            gdd_p[g] = &gdd[g];
            gdn_cells[g] = gdi[g].cell_row;
        }

        int32_t out_toks[7] = {};
        float out_probs[7] = {};
        const int32_t vp = (dp.pos0 > 0) ? 1 : 0;
        if (!fn_draft(d, dp.id_last, dp.pos0, vp, kvd_p, gdd_p, gdn_cells, out_toks, out_probs)) {
            static bool logged = false;
            if (!logged) { logged = true; LOG_WRN("dspine2 draft: fn_draft returned false\n"); }
            return;
        }
        if (fn_time) {
            sum_ms += fn_time(d);
            n_draft_calls++;
            if (getenv("LLAMA_SPEC_TIMING") && n_draft_calls % 50 == 0) {
                LOG_INF("dspine2 timing: %llu calls, mean=%.3f ms/step\n",
                        (unsigned long long) n_draft_calls, sum_ms / n_draft_calls);
            }
        }
        auto & result = *dp.result;
        const int n_want = std::min(7, params.n_max);
        for (int j = 0; j < n_want; ++j) {
            if (params.p_min > 0.0f && out_probs[j] < params.p_min) break;
            result.push_back(out_toks[j]);
        }
        if (result.size() < (size_t) params.n_min) {
            result.clear();
        }
    }
};

// DIAGNOSTIC LLAMA_DFLASH_NO_TAPS=1: the target extracts no tap (the GPU drafter's rows are zeros, its drafts worthless): what
// the extraction costs the target's prompt
static bool df2_no_taps() {
    static const bool v = getenv("LLAMA_DFLASH_NO_TAPS") && atoi(getenv("LLAMA_DFLASH_NO_TAPS")) != 0;
    return v;
}

static std::map<std::string, std::vector<float>> g_df2_dump;   // the last noise pass's tensors, [rows][n_embd]

bool common_speculative_dflash_dump_cb(struct ggml_tensor * t, bool ask, void * /*user*/) {
    const char * n = t->name;
    const bool want = strcmp(n, "inp_noise_embd") == 0 || strcmp(n, "result_norm") == 0 || strncmp(n, "l_out-", 6) == 0;
    if (ask) {
        return want;
    }
    if (want && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
        auto & v = g_df2_dump[n];
        v.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    }
    return true;
}

struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    bool reads_prompt() const override {
        const char * v = getenv("LLAMA_DFLASH_LOOKUP_CHAIN");
        return v && atoi(v) > 0;
    }

    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection
    // LLAMA_DFLASH_ADAPT=0: the whole block always (n_max drafts); otherwise the MTP's variable length (draft_len_rule)
    bool           adapt_on = false;
    draft_len_rule adapt;
    bool           citron_on = false;   // TEST LLAMA_DFLASH_RULE=citron
    std::vector<char> fixed_last;      // the sequence's last draft was a fixed one (the server's warm-up)
    citron_window  cw;
    double         conf = 0.0;   // LLAMA_DFLASH_CONF: Strata's rule alone (our rule off)

    // LLAMA_DFLASH_PACK=<a Strata DF2P pack>: the round on the GPU, Strata's drafter (ggml-cuda/dflash2.cu, found through
    // ggml_backend_reg_get_proc_address): one graph holds the context update (the newly committed rows) and the block. ctx_dft
    // is not run. The ring holds committed rows only: a prompt's rows go in at once (but its last, held for the first round),
    // a verification's accepted rows with the next round (read on the target's device). One sequence
    struct native_t {
        void * d = nullptr;
        void (*free_)(void *) = nullptr;
        void (*reset)(void *) = nullptr;
        void (*reset_slot)(void *, int) = nullptr;
        void (*truncate)(void *, int64_t) = nullptr;
        void (*truncate_slot)(void *, int, int64_t) = nullptr;
        void (*set_max)(void *, int) = nullptr;
        bool (*ctx_host)(void *, const float *, int64_t, int64_t) = nullptr;
        bool (*ctx_host_slot)(void *, int, const float *, int64_t, int64_t) = nullptr;
        bool (*ptrs_local)(const void *, const float * const *, int) = nullptr;
        bool (*ctx_dev)(void *, const float * const *, int, int64_t, int64_t, int64_t) = nullptr;
        bool (*ctx_dev_slot)(void *, int, const float * const *, int, int64_t, int64_t, int64_t) = nullptr;
        bool (*ctx_dev_rows_slot)(void *, int, const float * const *, int, const int32_t *, int, int64_t) = nullptr;
        bool (*draft)(void *, const float * const *, int, int64_t, const float *, int, int64_t, int32_t, const float *, int32_t *, float *) = nullptr;
        bool (*draft_batch)(void *, const df2_c_draft_req *, int, const float * const *, int) = nullptr;
        bool (*read_dev_taps)(void *, const float * const *, int, int64_t, int, float *) = nullptr;
        size_t (*state_size)(const void *, int64_t) = nullptr;
        size_t (*get_state)(void *, int64_t, void *, size_t) = nullptr;
        size_t (*get_state_slot)(void *, int, int64_t, void *, size_t) = nullptr;
        bool (*set_state)(void *, const void *, size_t, int64_t *) = nullptr;
        bool (*set_state_slot)(void *, int, const void *, size_t, int64_t *) = nullptr;
        bool (*bind_moe_cache)(void *, void *) = nullptr;
        bool (*evict_vram)(void *) = nullptr;
        bool (*restore_vram)(void *) = nullptr;
        bool (*is_evicted)(const void *) = nullptr;
        size_t (*evictable_bytes)(const void *) = nullptr;
        const ggml_tensor * tok_embd = nullptr;
        bool   gpu_embd = false;
        float  embd_scale = 0.0f;
        int    n_slots = 1;
        bool   target_is_dense = false;
        bool   target_heavy_moe = false;
        bool   target_is_hybrid = false;
        std::vector<uint8_t> row;
        std::vector<float>   embd;
        std::vector<float>   taps_buf;
        // LLAMA_DFLASH_STATS=<file>: a line a verified window: its drafts' count, how many were accepted, their probabilities
        FILE * stat_f = nullptr;
        // Phase C3.1 (Carnelian --lookup-chain + ef42c2fd): O(1) incremental 4-gram suffix lookup
        struct suffix_lookup {
            static constexpr uint32_t TAB_BITS = 16;
            static constexpr uint32_t TAB_SIZE = 1u << TAB_BITS;
            static constexpr uint32_t TAB_MASK = TAB_SIZE - 1u;
            std::vector<int32_t> pos;    // index of last token of 4-gram (or -1)
            size_t               indexed = 0;
            llama_token          first_tok = -1;
            uint64_t             n_boost = 0;
            uint64_t             n_chain_toks = 0;
            uint64_t             n_chain_calls = 0;
            uint64_t             n_copy_skips = 0;
            uint64_t             n_copy_toks = 0;
            bool                 last_was_copy = false;
            int                  copy_cooldown = 0;

            static uint64_t hash4(llama_token a, llama_token b, llama_token c, llama_token d) {
                uint64_t h = (uint64_t) (uint32_t) a * 0x9e3779b97f4a7c15ull;
                h ^= (uint64_t) (uint32_t) b * 0xbf58476d1ce4e5b9ull;
                h = (h ^ (h >> 30)) * 0x94d049bb133111ebull;
                h ^= (uint64_t) (uint32_t) c * 0x9e3779b97f4a7c15ull;
                h = (h ^ (h >> 27)) * 0xbf58476d1ce4e5b9ull;
                h ^= (uint64_t) (uint32_t) d * 0x94d049bb133111ebull;
                return h ^ (h >> 31);
            }

            void sync(const llama_tokens & hist) {
                const size_t n = hist.size();
                if (n < 4) {
                    indexed = 0;
                    return;
                }
                if (pos.empty()) {
                    pos.assign(TAB_SIZE, -1);
                    indexed = 0;
                }
                if (n < indexed || (indexed > 0 && hist[0] != first_tok)) {
                    std::fill(pos.begin(), pos.end(), -1);
                    indexed = 0;
                }
                if (indexed == 0) {
                    first_tok = hist[0];
                }
                // Keep a 1-token guard before the very tail so we never self-match the active suffix
                const size_t target = n > 1 ? n - 1 : 0;
                // Only index up to the last 65536 tokens on cold jumps so huge prompts stay instant (<1 ms)
                size_t start = indexed < 3 ? 3 : indexed;
                if (target > start + 65536) {
                    start = target - 65536;
                }
                for (size_t i = start; i < target; ++i) {
                    const uint32_t slot = (uint32_t) hash4(hist[i - 3], hist[i - 2], hist[i - 1], hist[i]) & TAB_MASK;
                    pos[slot] = (int32_t) i;
                }
                if (target > indexed) {
                    indexed = target;
                }
            }

            // Find most recent match of 4-gram (t0, t1, t2, t3) in hist[0 .. hist.size() - 2]
            // Returns index `m` of t3 in hist such that hist[m+1] is the predicted next token, or -1.
            int32_t find(const llama_tokens & hist, llama_token t0, llama_token t1, llama_token t2, llama_token t3) const {
                if (pos.empty() || hist.size() < 5) {
                    return -1;
                }
                const uint32_t slot = (uint32_t) hash4(t0, t1, t2, t3) & TAB_MASK;
                const int32_t m = pos[slot];
                if (m < 3 || (size_t) (m + 1) >= hist.size()) {
                    return -1;
                }
                if (hist[m - 3] == t0 && hist[m - 2] == t1 && hist[m - 1] == t2 && hist[m] == t3) {
                    return m;
                }
                return -1;
            }
        };
        struct slot_state_t {
            int64_t pend_pos0     = -1;    // committed rows not in the ring yet: positions pend_pos0 ..., pend_n of them
            int     pend_n        = 0;
            bool    pend_dev      = false; // in the target's last decode, on its device (else pend_host)
            int64_t pend_dev_row0 = 0;     // starting row offset inside target's layer_inp_dev buffers
            bool    pend_has_rows = false; // true when pend_rows holds non-contiguous accepted tree row indices
            std::vector<int32_t> pend_rows;
            std::vector<float> pend_host;
            int64_t ring_hi       = 0;     // one past the highest position committed into the ring
            bool    ring_stale    = false; // true if ctx commits were skipped while conc_cap == 0
            std::vector<float> stat_p;
            suffix_lookup lookup;
            std::mt19937 rng;
            uint32_t     rng_seed = 0;
            bool         rng_init = false;
        };
        std::vector<slot_state_t> slots;
        std::vector<float>        stat_p;  // used by ggml draft_ref stats
    } nat;

    struct ref_rng_state_t {
        std::mt19937 rng;
        uint32_t     seed = 0;
        bool         init = false;
    };
    std::vector<ref_rng_state_t> ref_rngs;

    // Phase 1.2: Concurrency-aware adaptive n_max(S).
    // Preserves full n_max when S <= 1 (zero single-stream regression). Under concurrency (S >= 2),
    // tapers speculative length to match GPU batch arithmetic intensity & draft LM-head tiling.
    // Overrideable live via /dev/reconfigure:
    //   LLAMA_SPEC_CONC_CAP=0           -> disable concurrency cap (always full n_max)
    //   LLAMA_SPEC_CONC_NMAX=N          -> force cap N for all S >= 2 (0 disables drafting at S >= 2)
    //   LLAMA_SPEC_CONC_NMAX=a,b,c,d    -> custom caps for S=2, S=3..4, S=5..8, S>=9
    int nat_conc_n_max(int n_active, int base_n_max) const {
        if (n_active <= 1) {
            return base_n_max;
        }
        if (const char * cap_env = getenv("LLAMA_SPEC_CONC_CAP"); cap_env && cap_env[0] && atoi(cap_env) == 0) {
            return base_n_max;
        }
        if (const char * ov = getenv("LLAMA_SPEC_CONC_NMAX"); ov && ov[0]) {
            int c[4] = { -1, -1, -1, -1 };
            const int n_parsed = sscanf(ov, "%d,%d,%d,%d", &c[0], &c[1], &c[2], &c[3]);
            if (n_parsed == 1 && c[0] >= 0) {
                return std::min(base_n_max, c[0]);
            }
            if (n_parsed >= 2) {
                const int idx = (n_active == 2) ? 0 : (n_active <= 4 ? 1 : (n_active <= 8 ? 2 : 3));
                const int v   = c[std::min(idx, n_parsed - 1)];
                if (v >= 0) {
                    return std::min(base_n_max, v);
                }
            }
        }
        int cap = base_n_max;
        if (nat.target_is_dense) {
            // Dense Muse-Glimmer:
            //   S=2 -> cap=3 (M=2*4=8 stays inside MMVQ + 1-block P2P: +22-41% vs M=12)
            //   S=3..4 -> cap=3 (M<=16 fits one MMQ J=16 tile & one 4-slot DFlash2 batch)
            //   S>=5 -> cap=0 (zero-overhead pure batching beats drafting + 2x draft microbatches)
            if (n_active == 2)      { cap = 3; }
            else if (n_active <= 4) { cap = 3; }
            else                    { cap = 0; }
        } else if (nat.target_heavy_moe) {
            // Heavy-spilling MoE (e.g. 125B 512-expert Agnes): draft tokens amplify CPU/PCIe expert misses rapidly
            cap = (n_active == 2) ? 2 : 0;
        } else {
            // Near-all-resident MoE (Qwen4-35B, NemoChonk-95B)
            if (n_active == 2)      { cap = 4; }
            else if (n_active <= 4) { cap = 2; }
            else if (n_active <= 6) { cap = 1; }
            else                    { cap = 0; }
        }
        return std::min(base_n_max, cap);
    }

    // a token's row of the target's embedding table, as floats
    bool nat_embd(llama_token t, float * out) {
        if (!df2_embd_row(nat.tok_embd, t, n_embd_tgt, nat.row, out)) {
            return false;
        }
        if (nat.embd_scale != 0.0f) {
            for (int32_t i = 0; i < n_embd_tgt; ++i) {
                out[i] *= nat.embd_scale;
            }
        }
        return true;
    }

    // the taps of batch rows [r0, r1) from the target's host buffers (they hold the batch's rows from row_first on)
    void nat_gather_host(int32_t r0, int32_t r1, int32_t row_first, std::vector<float> & out) {
        auto * ctx_tgt = this->params.ctx_tgt;
        const size_t tn = (size_t) target_layer_ids_n * n_embd_tgt;
        out.resize((size_t) (r1 - r0) * tn);
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = df2_no_taps() ? nullptr : llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
            if (!layer) {   // LLAMA_DFLASH_NO_TAPS (diagnostic): zeros
                for (int32_t r = r0; r < r1; ++r) {
                    std::memset(out.data() + (size_t) (r - r0) * tn + (size_t) k * n_embd_tgt, 0, (size_t) n_embd_tgt * sizeof(float));
                }
                continue;
            }
            for (int32_t r = r0; r < r1; ++r) {
                std::memcpy(out.data() + (size_t) (r - r0) * tn + (size_t) k * n_embd_tgt, layer + (size_t) (r - row_first) * n_embd_tgt,
                            (size_t) n_embd_tgt * sizeof(float));
            }
        }
    }

    void nat_init(const char * pack, const llama_model * model_tgt, const llama_model * model_dft) {
        nat.free_           = (void (*)(void *)) df2_proc("ggml_backend_cuda_dflash2_free");
        nat.reset           = (void (*)(void *)) df2_proc("ggml_backend_cuda_dflash2_reset");
        nat.reset_slot      = (void (*)(void *, int)) df2_proc("ggml_backend_cuda_dflash2_reset_slot");
        nat.truncate        = (void (*)(void *, int64_t)) df2_proc("ggml_backend_cuda_dflash2_truncate");
        nat.truncate_slot   = (void (*)(void *, int, int64_t)) df2_proc("ggml_backend_cuda_dflash2_truncate_slot");
        nat.set_max         = (void (*)(void *, int)) df2_proc("ggml_backend_cuda_dflash2_set_max_drafts");
        nat.ctx_host        = (bool (*)(void *, const float *, int64_t, int64_t)) df2_proc("ggml_backend_cuda_dflash2_context_host");
        nat.ctx_host_slot   = (bool (*)(void *, int, const float *, int64_t, int64_t)) df2_proc("ggml_backend_cuda_dflash2_context_host_slot");
        nat.ptrs_local      = (bool (*)(const void *, const float * const *, int)) df2_proc("ggml_backend_cuda_dflash2_ptrs_local");
        nat.ctx_dev         = (bool (*)(void *, const float * const *, int, int64_t, int64_t, int64_t)) df2_proc("ggml_backend_cuda_dflash2_context_dev");
        nat.ctx_dev_slot    = (bool (*)(void *, int, const float * const *, int, int64_t, int64_t, int64_t)) df2_proc("ggml_backend_cuda_dflash2_context_dev_slot");
        nat.ctx_dev_rows_slot = (bool (*)(void *, int, const float * const *, int, const int32_t *, int, int64_t)) df2_proc("ggml_backend_cuda_dflash2_context_dev_rows_slot");
        nat.draft           = (decltype(nat.draft)) df2_proc("ggml_backend_cuda_dflash2_draft");
        nat.draft_batch     = (decltype(nat.draft_batch)) df2_proc("ggml_backend_cuda_dflash2_draft_batch");
        nat.read_dev_taps   = (bool (*)(void *, const float * const *, int, int64_t, int, float *)) df2_proc("ggml_backend_cuda_dflash2_read_dev_taps");
        nat.state_size      = (size_t (*)(const void *, int64_t)) df2_proc("ggml_backend_cuda_dflash2_state_size");
        nat.get_state       = (size_t (*)(void *, int64_t, void *, size_t)) df2_proc("ggml_backend_cuda_dflash2_get_state");
        nat.get_state_slot  = (size_t (*)(void *, int, int64_t, void *, size_t)) df2_proc("ggml_backend_cuda_dflash2_get_state_slot");
        nat.set_state       = (bool (*)(void *, const void *, size_t, int64_t *)) df2_proc("ggml_backend_cuda_dflash2_set_state");
        nat.set_state_slot  = (bool (*)(void *, int, const void *, size_t, int64_t *)) df2_proc("ggml_backend_cuda_dflash2_set_state_slot");
        nat.bind_moe_cache  = (bool (*)(void *, void *)) df2_proc("ggml_backend_cuda_dflash2_bind_moe_cache");
        nat.evict_vram      = (bool (*)(void *)) df2_proc("ggml_backend_cuda_dflash2_evict_vram");
        nat.restore_vram    = (bool (*)(void *)) df2_proc("ggml_backend_cuda_dflash2_restore_vram");
        nat.is_evicted      = (bool (*)(const void *)) df2_proc("ggml_backend_cuda_dflash2_is_evicted");
        nat.evictable_bytes = (size_t (*)(const void *)) df2_proc("ggml_backend_cuda_dflash2_evictable_bytes");
        nat.tok_embd        = llama_model_get_tensor_by_name(model_tgt, "token_embd.weight");
        nat.n_slots         = std::max<int>(1, (int) this->n_seq);
        nat.slots.assign((size_t) nat.n_slots, native_t::slot_state_t{});
        {
            char arch[64] = {};
            if (model_tgt && llama_model_meta_val_str(model_tgt, "general.architecture", arch, sizeof(arch)) > 0) {
                nat.target_is_dense = (strcmp(arch, "muse-glimmer") == 0);
                if (strcmp(arch, "qwen4exp") == 0) {
                    char ebuf[32] = {};
                    if (llama_model_meta_val_str(model_tgt, "qwen4exp.expert_count", ebuf, sizeof(ebuf)) > 0 && atoi(ebuf) >= 512) {
                        nat.target_heavy_moe = true;
                    }
                }
            }
            nat.target_is_hybrid = model_tgt && (llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt));
        }
        {
            char sbuf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.embedding_scale", sbuf, sizeof(sbuf)) >= 0) {
                nat.embd_scale = (float) atof(sbuf);
            }
        }
        if (!nat.draft || !nat.tok_embd) {
            return;
        }
        std::string src_label;
        if (g_df2_pre) {
            nat.d        = g_df2_pre;
            nat.gpu_embd = g_df2_pre_gpu_embd;
            src_label    = g_df2_pre_src;
            g_df2_pre          = nullptr;
            g_df2_pre_gpu_embd = false;
            g_df2_pre_src.clear();
        } else if (g_df2_defer_evict) {
            const std::vector<int32_t> defer_vocab = std::move(g_df2_defer_vocab);
            const std::string          defer_pack  = std::move(g_df2_defer_pack);
            const int32_t              defer_slots = g_df2_defer_n_slots;
            src_label                              = std::move(g_df2_defer_src);
            g_df2_defer_evict   = false;
            g_df2_defer_n_slots = 1;
            g_df2_defer_vocab.clear();
            g_df2_defer_pack.clear();
            g_df2_defer_src.clear();

            auto set_init_ms = (void (*)(void *)) df2_proc("ggml_backend_cuda_dflash2_set_init_moe_session");
            void * moe_session = this->params.ctx_tgt ? llama_get_moe_cache_session(this->params.ctx_tgt) : nullptr;
            if (moe_session && set_init_ms) {
                llama_release_borrowed_compute(this->params.ctx_tgt);
                set_init_ms(moe_session);
            }
            struct InitMsReset {
                void (*fn)(void *);
                ~InitMsReset() { if (fn) { fn(nullptr); } }
            } init_ms_reset { set_init_ms };

            if (!defer_pack.empty() && defer_slots <= 1 && !llama_model_is_dspine(model_dft)) {
                nat.d = df2_native_create(defer_pack.c_str(), model_tgt, model_dft, nat.gpu_embd);
            } else {
                nat.d = df2_native_create_from_model(model_tgt, model_dft, defer_vocab, nat.gpu_embd, defer_slots);
            }
            // If target had no moe-cache (e.g. dense model), nat.d initialized with normal cudaMalloc.
        } else if (pack && nat.n_slots <= 1 && !llama_model_is_dspine(model_dft)) {
            nat.d = df2_native_create(pack, model_tgt, model_dft, nat.gpu_embd);
            src_label = pack;
        } else if (llama_model_is_dspine(model_dft) ? df2_dspine_native_env_on() : df2_native_env_on()) {
            nat.d = df2_native_create_from_model(model_tgt, model_dft, {}, nat.gpu_embd, nat.n_slots);
            src_label = "GGUF";
        }
        if (!nat.d) {
            return;
        }
        nat.set_max(nat.d, this->params.n_max);
        LOG_INF("%s: - native GPU %s drafter (%s, %s anchor lookup, %d slots), up to %d drafts\n",
                __func__, llama_model_is_dspine(model_dft) ? "DSpine" : "DFlash2",
                src_label.empty() ? "GGUF" : src_label.c_str(),
                nat.gpu_embd ? "GPU" : "host", nat.n_slots, this->params.n_max);
    }

    int32_t nat_tail_window  = 0;
    int32_t prompt_rem_after = 0;
    bool    taps_enabled     = true;

    void set_prompt_rem(int32_t rem_after_batch) override {
        // Called right before llama_process(ctx_tgt): flush any unconsumed device-resident pending
        // verification taps across all slots before the upcoming target decode overwrites layer_inp_dev.
        if (nat.d) {
            for (int s = 0; s < (int) nat.slots.size(); ++s) {
                if (nat.slots[(size_t) s].pend_n > 0 && nat.slots[(size_t) s].pend_dev) {
                    nat_commit_pending_now(s);
                }
            }
        }
        prompt_rem_after = rem_after_batch > 0 ? rem_after_batch : 0;
    }

    int32_t get_tail_window() const override {
        return nat_tail_window;
    }

    void set_taps_enabled(bool enabled) override {
        if (taps_enabled == enabled) {
            return;
        }
        taps_enabled = enabled;
        if (this->params.ctx_tgt) {
            llama_set_embeddings_layer_inp_skip(this->params.ctx_tgt, !enabled);
        }
    }

    bool bind_moe_cache(llama_context * ctx_tgt) override {
        if (!nat.d || !nat.bind_moe_cache || !ctx_tgt) {
            return false;
        }
        void * moe_session = llama_get_moe_cache_session(ctx_tgt);
        return nat.bind_moe_cache(nat.d, moe_session);
    }

    bool evict_vram() override {
        if (!nat.d || !nat.evict_vram) {
            return false;
        }
        if (this->params.ctx_tgt) {
            llama_synchronize(this->params.ctx_tgt);
        }
        if (nat.evict_vram(nat.d)) {
            for (auto & sl : nat.slots) {
                sl.pend_n        = 0;
                sl.pend_pos0     = -1;
                sl.pend_dev      = false;
                sl.pend_dev_row0 = 0;
                sl.pend_has_rows = false;
                sl.pend_rows.clear();
            }
            return true;
        }
        return false;
    }

    bool restore_vram() override {
        if (!nat.d || !nat.restore_vram) {
            return true;
        }
        if (nat.is_evicted && !nat.is_evicted(nat.d)) {
            return true;
        }
        if (this->params.ctx_tgt) {
            llama_release_borrowed_compute(this->params.ctx_tgt);
        }
        return nat.restore_vram(nat.d);
    }

    bool is_vram_evicted() const override {
        return nat.d && nat.is_evicted && nat.is_evicted(nat.d);
    }

    void nat_reset_slot(int slot) {
        if (nat.reset_slot) {
            nat.reset_slot(nat.d, slot);
        } else if (slot == 0 && nat.reset) {
            nat.reset(nat.d);
        }
    }

    void nat_truncate_slot(int slot, int64_t pos_from) {
        // Drain ctx_tgt (including hosted MoE blocks) before synchronizing d->cs on HIP/CUDA.
        if (this->params.ctx_tgt) {
            llama_synchronize(this->params.ctx_tgt);
        }
        if (nat.truncate_slot) {
            nat.truncate_slot(nat.d, slot, pos_from);
        } else if (slot == 0 && nat.truncate) {
            nat.truncate(nat.d, pos_from);
        } else {
            nat_reset_slot(slot);
        }
    }

    bool nat_ctx_host_slot(int slot, const float * data, int64_t n_rows, int64_t pos0) {
        // On non-final prompt chunks (has_output == false), ctx_tgt may still have an async captured graph
        // waiting on this thread to serve hosted MoE blocks; sync ctx_tgt before pageable hipMemcpyAsync on d->cs.
        if (this->params.ctx_tgt) {
            llama_synchronize(this->params.ctx_tgt);
        }
        if (nat.ctx_host_slot) {
            return nat.ctx_host_slot(nat.d, slot, data, n_rows, pos0);
        }
        return slot == 0 && nat.ctx_host && nat.ctx_host(nat.d, data, n_rows, pos0);
    }

    bool nat_ctx_dev_slot(int slot, const float * const * layers, int n_layers, int64_t row0, int64_t n_rows, int64_t pos0) {
        if (nat.ctx_dev_slot) {
            return nat.ctx_dev_slot(nat.d, slot, layers, n_layers, row0, n_rows, pos0);
        }
        return slot == 0 && nat.ctx_dev && nat.ctx_dev(nat.d, layers, n_layers, row0, n_rows, pos0);
    }

    bool nat_ctx_dev_rows_slot(int slot, const float * const * layers, int n_layers, const int32_t * row_idxs, int n_rows, int64_t pos0) {
        if (nat.ctx_dev_rows_slot) {
            return nat.ctx_dev_rows_slot(nat.d, slot, layers, n_layers, row_idxs, n_rows, pos0);
        }
        return false;
    }

    bool nat_process(const common_batch & b) {
        const int32_t rem_after = prompt_rem_after;
        prompt_rem_after = 0;
        auto * ctx_tgt = this->params.ctx_tgt;
        const int32_t n = b.size();
        if (n <= 0 || !b.has_token()) {
            return true;
        }

        // Group batch rows by seq_id and verify per-seq contiguity
        std::vector<int32_t> seq_beg(nat.n_slots, -1);
        std::vector<int32_t> seq_end(nat.n_slots, -1);
        std::vector<int32_t> seq_cnt(nat.n_slots, 0);
        int n_seqs_in_batch = 0;
        for (int32_t k = 0; k < n; ++k) {
            const llama_seq_id sid = b.tokens[k].seq_id;
            if (sid < 0 || sid >= nat.n_slots) {
                continue;
            }
            if (seq_beg[sid] < 0) {
                seq_beg[sid] = k;
                ++n_seqs_in_batch;
            }
            seq_end[sid] = k;
            ++seq_cnt[sid];
        }
        if (n_seqs_in_batch == 0) {
            return true;
        }

        // Any slot still holding stale pend_dev from a previous target decode cannot reuse overwritten layer_inp_dev
        for (int s = 0; s < nat.n_slots; ++s) {
            auto & sl = nat.slots[(size_t) s];
            if (sl.pend_n > 0 && sl.pend_dev) {
                sl.pend_n        = 0;
                sl.pend_pos0     = -1;
                sl.pend_dev      = false;
                sl.pend_dev_row0 = 0;
                sl.pend_has_rows = false;
                sl.pend_rows.clear();
            }
        }

        const int32_t row_first = llama_get_embeddings_layer_inp_first(ctx_tgt);
        int64_t dev_row0 = 0, dev_rows = 0;
        static const bool host_only = getenv("LLAMA_DFLASH_NAT_HOST") && atoi(getenv("LLAMA_DFLASH_NAT_HOST")) != 0;
        const float * dev_layers[8] = {};
        bool have_dev = !host_only && !df2_no_taps() && target_layer_ids_n > 0 && target_layer_ids_n <= 8;
        if (have_dev) {
            for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                int64_t r0 = 0, nr = 0;
                dev_layers[k] = llama_get_layer_inp_dev(ctx_tgt, (uint32_t) target_layer_ids[k], &r0, &nr);
                if (!dev_layers[k] || (k > 0 && (r0 != dev_row0 || nr != dev_rows))) {
                    have_dev = false;
                    break;
                }
                if (k == 0) {
                    dev_row0 = r0;
                    dev_rows = nr;
                }
            }
        }
        if (have_dev && nat.ptrs_local && !nat.ptrs_local(nat.d, dev_layers, (int) target_layer_ids_n)) {
            have_dev = false;
        }
        if (have_dev) {
            static const bool skip_d2h = !(getenv("LLAMA_DFLASH_SKIP_D2H") && atoi(getenv("LLAMA_DFLASH_SKIP_D2H")) == 0) &&
                                         !(getenv("LLAMA_DFLASH_CMP") && atoi(getenv("LLAMA_DFLASH_CMP")) != 0) &&
                                         !getenv("LLAMA_DFLASH_CAPTURE");
            if (skip_d2h) {
                llama_set_embeddings_layer_inp_dev_only(ctx_tgt, true);
            }
        }

        static const bool skip_nontail = !(getenv("LLAMA_DFLASH_SKIP_NONTAIL") && atoi(getenv("LLAMA_DFLASH_SKIP_NONTAIL")) == 0) &&
                                         !getenv("LLAMA_DFLASH_CAPTURE");

        for (int sid = 0; sid < nat.n_slots; ++sid) {
            if (seq_beg[sid] < 0) {
                continue;
            }
            const int32_t r_beg  = seq_beg[sid];
            const int32_t r_end  = seq_end[sid];
            const int32_t seq_n  = r_end - r_beg + 1;
            const bool is_contig = (seq_cnt[sid] == seq_n);
            auto & sl            = nat.slots[(size_t) sid];
            const llama_pos p0   = b.tokens[r_beg].pos[0];

            if (p0 < sl.ring_hi) {
                // New request (p0 == 0) resets the slot epoch; partial rewind truncates positions >= p0 so [0, p0) stays warm
                if (p0 <= 0) {
                    nat_reset_slot(sid);
                    sl.ring_hi    = 0;
                    sl.ring_stale = false;
                } else {
                    nat_truncate_slot(sid, p0);
                    sl.ring_hi = p0;
                }
                sl.pend_n        = 0;
                sl.pend_pos0     = -1;
                sl.pend_dev      = false;
                sl.pend_dev_row0 = 0;
                sl.pend_has_rows = false;
                sl.pend_rows.clear();
            }

            // Sliding-window prefill optimization (single-prompt chunk where >= tail_window tokens remain after this batch)
            if (skip_nontail && n_seqs_in_batch == 1 && nat_tail_window > 0 && rem_after >= nat_tail_window && seq_n > block_size) {
                sl.pend_n        = 0;
                sl.pend_dev      = false;
                sl.pend_dev_row0 = 0;
                sl.pend_has_rows = false;
                sl.pend_rows.clear();
                sl.ring_hi       = std::max<int64_t>(sl.ring_hi, (int64_t) b.tokens[r_end].pos[0] + 1);
                continue;
            }

            // Flush any previously held host pending rows for this slot before ingesting newer positions
            if (sl.pend_n > 0 && !sl.pend_dev && sl.pend_pos0 + sl.pend_n <= p0) {
                nat_ctx_host_slot(sid, sl.pend_host.data(), sl.pend_n, sl.pend_pos0);
                sl.ring_hi = std::max<int64_t>(sl.ring_hi, sl.pend_pos0 + sl.pend_n);
            }
            sl.pend_n        = 0;
            sl.pend_dev      = false;
            sl.pend_dev_row0 = 0;
            sl.pend_has_rows = false;
            sl.pend_rows.clear();

            if (is_contig && seq_n <= block_size) {
                if (!host_only && have_dev && dev_row0 <= r_beg && dev_row0 + dev_rows >= r_end + 1) {
                    // Verification rows stay on GPU and commit inside the next draft_batch round
                    sl.pend_pos0     = p0;
                    sl.pend_n        = seq_n;
                    sl.pend_dev      = true;
                    sl.pend_dev_row0 = (int64_t) r_beg - dev_row0;
                    continue;
                }
                const int32_t a = std::max<int32_t>(r_beg, row_first);
                if (a <= r_end) {
                    nat_gather_host(a, r_end + 1, row_first, sl.pend_host);
                    sl.pend_pos0     = b.tokens[a].pos[0];
                    sl.pend_n        = r_end + 1 - a;
                    sl.pend_dev      = false;
                    sl.pend_dev_row0 = 0;
                } else {
                    sl.ring_hi = std::max<int64_t>(sl.ring_hi, (int64_t) b.tokens[r_end].pos[0] + 1);
                }
                continue;
            }

            if (!is_contig) {
                // Rare interleaved batch: gather this slot's rows individually from host buffers
                const size_t tn = (size_t) target_layer_ids_n * n_embd_tgt;
                nat.taps_buf.clear();
                int64_t run_pos0 = -1;
                int32_t run_n    = 0;
                for (int32_t k = r_beg; k <= r_end; ++k) {
                    if (b.tokens[k].seq_id != sid || k < row_first) {
                        continue;
                    }
                    const int64_t pk = b.tokens[k].pos[0];
                    if (run_n > 0 && pk != run_pos0 + run_n) {
                        nat_ctx_host_slot(sid, nat.taps_buf.data(), run_n, run_pos0);
                        sl.ring_hi = std::max<int64_t>(sl.ring_hi, run_pos0 + run_n);
                        nat.taps_buf.clear();
                        run_n = 0;
                    }
                    if (run_n == 0) {
                        run_pos0 = pk;
                    }
                    const size_t base = nat.taps_buf.size();
                    nat.taps_buf.resize(base + tn);
                    for (uint32_t l = 0; l < target_layer_ids_n; ++l) {
                        const float * layer = df2_no_taps() ? nullptr : llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[l]);
                        float * dst = nat.taps_buf.data() + base + (size_t) l * n_embd_tgt;
                        if (!layer) {
                            std::memset(dst, 0, (size_t) n_embd_tgt * sizeof(float));
                        } else {
                            std::memcpy(dst, layer + (size_t) (k - row_first) * n_embd_tgt, (size_t) n_embd_tgt * sizeof(float));
                        }
                    }
                    ++run_n;
                }
                if (run_n > 0) {
                    nat_ctx_host_slot(sid, nat.taps_buf.data(), run_n, run_pos0);
                    sl.ring_hi = std::max<int64_t>(sl.ring_hi, run_pos0 + run_n);
                }
                continue;
            }

            // DIAGNOSTIC / TRAINING DATA LLAMA_DFLASH_CAPTURE=<file> (single-slot capture)
            static const char * cap_path = getenv("LLAMA_DFLASH_CAPTURE");
            if (cap_path && n_seqs_in_batch == 1 && seq_n > block_size) {
                static FILE * cf = fopen(cap_path, "ab");
                const int32_t a0 = std::max<int32_t>(r_beg, row_first);
                const int32_t m  = (r_end + 1) - a0;
                if (m > 0) {
                    std::vector<float> rows;
                    nat_gather_host(a0, r_end + 1, row_first, rows);
                    std::vector<ggml_fp16_t> h(rows.size());
                    ggml_fp32_to_fp16_row(rows.data(), h.data(), (int64_t) rows.size());
                    std::vector<int32_t> toks(m);
                    for (int32_t i = 0; i < m; ++i) {
                        toks[i] = b.tokens[a0 + i].id;
                    }
                    const int32_t hdr[2] = { m, (int32_t) b.tokens[a0].pos[0] };
                    fwrite(hdr, sizeof(int32_t), 2, cf);
                    fwrite(toks.data(), sizeof(int32_t), m, cf);
                    fwrite(h.data(), sizeof(ggml_fp16_t), h.size(), cf);
                    fflush(cf);
                }
            }

            // Prompt prefill (all tokens are committed): ingest only the surviving sliding-window tail directly into the slot's ring.
            int32_t a = df2_no_taps() ? (r_end + 1) : std::max<int32_t>(r_beg, row_first);
            if (skip_nontail && n_seqs_in_batch == 1 && nat_tail_window > 0 && rem_after > 0 && rem_after < nat_tail_window) {
                const int32_t keep = nat_tail_window - rem_after;
                if (keep < seq_n) {
                    a = std::max<int32_t>(a, (r_end + 1) - keep);
                }
            }
            if (a <= r_end) {
                const int32_t n_ingest = (r_end + 1) - a;
                if (have_dev && dev_row0 <= a && dev_row0 + dev_rows >= r_end + 1) {
                    nat_ctx_dev_slot(sid, dev_layers, (int) target_layer_ids_n, (int64_t) a - dev_row0, n_ingest, b.tokens[a].pos[0]);
                } else {
                    static const bool tm = getenv("LLAMA_DFLASH_NAT_TIMING") && atoi(getenv("LLAMA_DFLASH_NAT_TIMING")) != 0;
                    const int64_t t0 = ggml_time_us();
                    nat_gather_host(a, r_end + 1, row_first, nat.taps_buf);
                    if (tm) {
                        LOG_INF("dflash2 timing: gather %d rows (slot %d): %.1f ms\n", n_ingest, sid, (ggml_time_us() - t0) / 1e3);
                    }
                    nat_ctx_host_slot(sid, nat.taps_buf.data(), n_ingest, b.tokens[a].pos[0]);
                }
            }
            sl.ring_hi = std::max<int64_t>(sl.ring_hi, (int64_t) b.tokens[r_end].pos[0] + 1);
        }
        return true;
    }

    void nat_draft(common_speculative_draft_params_vec & dparams) {
        auto * ctx_tgt = this->params.ctx_tgt;

        // Collect all active drafting slots
        std::vector<int> active_slots;
        active_slots.reserve((size_t) nat.n_slots);
        for (int sid = 0; sid < nat.n_slots && sid < (int) dparams.size(); ++sid) {
            if (dparams[(size_t) sid].drafting) {
                active_slots.push_back(sid);
            }
        }
        if (active_slots.empty()) {
            // Still commit any lingering pend_dev before next target decode
            for (int sid = 0; sid < nat.n_slots; ++sid) {
                if (nat.slots[(size_t) sid].pend_n > 0 && nat.slots[(size_t) sid].pend_dev) {
                    nat_commit_pending_now(sid);
                }
            }
            return;
        }

        const int n_active = (int) active_slots.size();
        const int conc_cap = nat_conc_n_max(n_active, this->params.n_max);

        // Phase 1.2: when concurrency cap drops to 0, skip BOTH neural drafting AND per-slot KV ring
        // commits (which otherwise burn ~0.6 ms/slot = 4.8 ms at S=8). Mark skipped slots stale so they
        // reset cleanly if concurrency later drops back into the drafting regime.
        if (conc_cap <= 0) {
            for (int sid = 0; sid < nat.n_slots; ++sid) {
                auto & sl = nat.slots[(size_t) sid];
                if (sl.pend_n > 0) {
                    if (sl.pend_pos0 >= 0) {
                        sl.ring_hi = std::max<int64_t>(sl.ring_hi, sl.pend_pos0 + sl.pend_n);
                    }
                    sl.pend_n        = 0;
                    sl.pend_pos0     = -1;
                    sl.pend_dev      = false;
                    sl.pend_dev_row0 = 0;
                    sl.pend_has_rows = false;
                    sl.pend_rows.clear();
                    sl.ring_stale    = true;
                }
            }
            for (int sid : active_slots) {
                if (adapt_on && !dparams[(size_t) sid].fixed) {
                    adapt.no_draft(sid);
                }
            }
            return;
        }

        // Phase C3.1 / Pass 3C: read lookup_chain / copy_skip dynamically (supports /dev/reconfigure).
        const int lookup_chain = []() {
            const char * v = getenv("LLAMA_DFLASH_LOOKUP_CHAIN");
            return v ? std::max(0, atoi(v)) : 0;
        }();
        const float lookup_prior = []() {
            const char * v = getenv("LLAMA_DFLASH_LOOKUP_PRIOR");
            return v ? std::min(0.99f, std::max(0.50f, (float) atof(v))) : 0.94f;
        }();
        const int copy_skip_min = [&]() {
            const char * v = getenv("LLAMA_DFLASH_COPY_SKIP");
            if (v) {
                return std::max(0, atoi(v));
            }
            return lookup_chain > 0 ? 6 : 0;
        }();

        // Lossless speculative rejection sampling (LLAMA_DFLASH_REJECT=0 disables; default 1):
        // when target uses temp > 0, sample each draft token from DFlash2's top-K softmax(sc / temp)
        // and export result_q so server-context uses lossless rejection sampling instead of greedy exact-match.
        const bool reject_on = []() {
            const char * v = getenv("LLAMA_DFLASH_REJECT");
            return !v || atoi(v) != 0;
        }();
        const float temp_scale = []() {
            const char * v = getenv("LLAMA_DFLASH_TEMP_SCALE");
            return (v && v[0]) ? std::max(0.05f, (float) atof(v)) : 0.7f;
        }();
        const bool tree_env_on = []() {
            const char * v = getenv("LLAMA_DFLASH_TREE");
            return v && atoi(v) != 0;
        }();
        const int tree_max_env = []() {
            const char * v = getenv("LLAMA_DFLASH_TREE_MAX");
            return (v && v[0]) ? std::max(0, atoi(v)) : 0;
        }();
        const float tree_alpha = []() {
            const char * v = getenv("LLAMA_DFLASH_TREE_ALPHA");
            return (v && v[0]) ? std::max(0.05f, (float) atof(v)) : 1.0f;
        }();
        const float tree_min_p = []() {
            const char * v = getenv("LLAMA_DFLASH_TREE_MINP");
            return (v && v[0]) ? std::max(0.0f, (float) atof(v)) : 0.005f;
        }();
        const bool is_dspine_dft = this->params.ctx_dft && llama_model_is_dspine(llama_get_model(this->params.ctx_dft));

        struct slot_draft_job {
            int     sid             = 0;
            int     n_new           = 0;
            int64_t ctx_pos0        = 0;
            int64_t apos            = 0;
            int     n_cap           = 0;
            int32_t anchor_match    = -1;
            bool    want_q          = false;
            bool    want_tree       = false;
            int32_t q_top_k         = 0;
            int32_t tree_rows       = 0;
            int32_t tree_k          = 0;
            int32_t drafts[16]      = {};
            float   probs[16]       = {};
            int32_t q_tok[16 * 32]  = {};
            float   q_prob[16 * 32] = {};
            std::vector<int32_t> tree_tok;
            std::vector<float>   tree_pair;
        };

        std::vector<slot_draft_job> jobs;
        jobs.reserve(active_slots.size());
        std::vector<df2_c_draft_req> reqs;
        reqs.reserve(active_slots.size());
        std::vector<float> host_embds;
        if (!nat.gpu_embd) {
            host_embds.resize(active_slots.size() * (size_t) n_embd_tgt);
        }

        bool any_dev_taps = false;
        for (size_t idx = 0; idx < active_slots.size(); ++idx) {
            const int sid = active_slots[idx];
            auto & dp     = dparams[(size_t) sid];
            auto & sl     = nat.slots[(size_t) sid];
            auto & result = *dp.result;
            const int64_t apos = dp.pos0;
            const int n_cap_i  = dp.fixed ? std::min(this->params.n_max, dp.n_max > 0 ? dp.n_max : this->params.n_max)
                                          : std::min(conc_cap, dp.n_max > 0 ? dp.n_max : conc_cap);

            int32_t anchor_match = -1;
            if (lookup_chain > 0 && dp.prompt && dp.prompt->size() >= 4) {
                const auto & hist = *dp.prompt;
                sl.lookup.sync(hist);
                const size_t hn = hist.size();
                anchor_match = sl.lookup.find(hist, hist[hn - 3], hist[hn - 2], hist[hn - 1], dp.id_last);
                static bool logged_lc = false;
                if (!logged_lc) {
                    logged_lc = true;
                    fprintf(stderr, "[dflash2] C3.1 suffix-lookup chaining active (chain=%d, prior=%.2f, copy_skip=%d, LLAMA_DFLASH_LOOKUP_CHAIN=0 to disable)\n",
                            lookup_chain, (double) lookup_prior, copy_skip_min);
                }
                if (copy_skip_min >= 4 && anchor_match >= copy_skip_min - 1 && hn >= (size_t) (copy_skip_min - 1) &&
                        sl.lookup.copy_cooldown == 0 && (size_t) (anchor_match + 1 + 3) <= hn) {
                    bool long_match = true;
                    for (int back = 4; back < copy_skip_min; ++back) {
                        if (hist[(size_t) anchor_match - (size_t) back] != hist[hn - (size_t) back]) {
                            long_match = false;
                            break;
                        }
                    }
                    if (long_match) {
                        const int n_avail = (int) (hn - (size_t) (anchor_match + 1));
                        const int n_copy  = std::min({ lookup_chain, n_cap_i, n_avail });
                        if (n_copy >= std::max(3, this->params.n_min)) {
                            if (sl.pend_n > 0 && sl.pend_pos0 >= 0) {
                                const int n_commit = (int) (apos - sl.pend_pos0);
                                if (n_commit > 0 && n_commit <= sl.pend_n) {
                                    sl.pend_n = n_commit;
                                    nat_commit_pending_now(sid);
                                } else {
                                    sl.pend_n = 0;
                                    sl.pend_pos0 = -1;
                                    sl.pend_dev = false;
                                    sl.pend_dev_row0 = 0;
                                    sl.pend_has_rows = false;
                                    sl.pend_rows.clear();
                                }
                            }
                            if (adapt_on && !dp.fixed) {
                                adapt.begin(sid);
                            }
                            sl.stat_p.clear();
                            if (dp.result_parent) {
                                dp.result_parent->clear();
                            }
                            const bool push_copy_q = reject_on && !dp.fixed && dp.result_q != nullptr && dp.temp > 0.0f;
                            for (int c = 0; c < n_copy; ++c) {
                                const llama_token ctok = hist[(size_t) anchor_match + 1 + (size_t) c];
                                result.push_back(ctok);
                                if (push_copy_q) {
                                    dp.result_q->push_back({ { ctok, 0.0f, 1.0f } });
                                }
                                sl.stat_p.push_back(lookup_prior);
                                if (adapt_on && !dp.fixed) {
                                    adapt.push_chained(sid, lookup_prior);
                                }
                            }
                            sl.lookup.last_was_copy = true;
                            sl.lookup.n_copy_skips++;
                            sl.lookup.n_copy_toks += (uint64_t) n_copy;
                            continue;
                        }
                    }
                }
            }
            sl.lookup.last_was_copy = false;
            if (sl.ring_stale) {
                nat_reset_slot(sid);
                sl.ring_stale = false;
            }

            int n_new = 0;
            int64_t ctx_pos0 = apos;
            if (sl.pend_n > 0 && sl.pend_pos0 >= 0) {
                n_new    = (int) (apos - sl.pend_pos0);
                ctx_pos0 = sl.pend_pos0;
                if (n_new < 0 || n_new > block_size || n_new > sl.pend_n) {
                    if (adapt_on && !dp.fixed) {
                        adapt.no_draft(sid);
                    }
                    continue;
                }
            } else if (apos != sl.ring_hi && sl.ring_hi <= 0) {
                if (adapt_on && !dp.fixed) {
                    adapt.no_draft(sid);
                }
                continue;
            }

            const float * anchor_embd_ptr = nullptr;
            if (!nat.gpu_embd) {
                float * dst_e = host_embds.data() + idx * (size_t) n_embd_tgt;
                if (!nat_embd(dp.id_last, dst_e)) {
                    continue;
                }
                anchor_embd_ptr = dst_e;
            }

            const bool want_tree_i = tree_env_on && n_active == 1 && !dp.fixed && dp.result_parent != nullptr &&
                                     nat.draft_batch != nullptr && !is_dspine_dft && n_cap_i >= 2;
            const bool want_q_i = !want_tree_i && reject_on && !dp.fixed && dp.result_q != nullptr && dp.temp > 0.0f && nat.draft_batch != nullptr;
            uint32_t round_seed = 0;
            if (want_q_i) {
                if (!sl.rng_init || sl.rng_seed != dp.seed) {
                    uint32_t s = dp.seed;
                    if (s == LLAMA_DEFAULT_SEED) {
                        s = (uint32_t) std::random_device{}();
                    }
                    sl.rng.seed(s ^ (0x9e3779b9u * (uint32_t) (sid + 1)));
                    sl.rng_seed = dp.seed;
                    sl.rng_init = true;
                }
                round_seed = sl.rng();
            }

            slot_draft_job job;
            job.sid          = sid;
            job.n_new        = n_new;
            job.ctx_pos0     = ctx_pos0;
            job.apos         = apos;
            job.n_cap        = n_cap_i;
            job.anchor_match = anchor_match;
            job.want_q       = want_q_i;
            job.want_tree    = want_tree_i;
            if (want_tree_i) {
                const int max_k = std::max(16, selector_top_k > 0 ? selector_top_k : 16);
                job.tree_tok.resize((size_t) 15 * (size_t) max_k);
                job.tree_pair.resize((size_t) (1 + 14 * max_k) * (size_t) max_k);
            }
            jobs.push_back(std::move(job));

            df2_c_draft_req req = {};
            req.slot         = sid;
            req.n_new        = n_new;
            req.row0         = (n_new > 0 && sl.pend_dev) ? sl.pend_dev_row0 : 0;
            req.taps_host    = (n_new > 0 && !sl.pend_dev) ? sl.pend_host.data() : nullptr;
            req.use_dev_taps = (n_new > 0 && sl.pend_dev) ? 1 : 0;
            req.dev_row_idxs = (n_new > 0 && sl.pend_dev && sl.pend_has_rows && (int) sl.pend_rows.size() >= n_new) ? sl.pend_rows.data() : nullptr;
            req.pos0         = ctx_pos0;
            req.anchor       = dp.id_last;
            req.anchor_embd  = anchor_embd_ptr;
            req.max_drafts   = n_cap_i;
            if (want_q_i) {
                req.temp     = dp.temp * temp_scale;
                req.seed     = round_seed;
                req.q_stride = 32;
            }
            if (want_tree_i) {
                req.want_tree = 1;
            }
            if (req.use_dev_taps) {
                any_dev_taps = true;
            }
            reqs.push_back(req);
        }

        // Bind output pointers after jobs vector is finalized
        for (size_t i = 0; i < jobs.size(); ++i) {
            reqs[i].drafts = jobs[i].drafts;
            reqs[i].probs  = jobs[i].probs;
            if (jobs[i].want_q) {
                reqs[i].q_tok     = jobs[i].q_tok;
                reqs[i].q_prob    = jobs[i].q_prob;
                reqs[i].out_top_k = &jobs[i].q_top_k;
            }
            if (jobs[i].want_tree) {
                reqs[i].tree_tok      = jobs[i].tree_tok.data();
                reqs[i].tree_pair     = jobs[i].tree_pair.data();
                reqs[i].out_tree_rows = &jobs[i].tree_rows;
                reqs[i].out_tree_k    = &jobs[i].tree_k;
            }
        }

        bool ok = false;
        if (!reqs.empty()) {
            const float * layers[8] = {};
            if (any_dev_taps) {
                for (uint32_t k = 0; k < target_layer_ids_n && k < 8; ++k) {
                    layers[k] = llama_get_layer_inp_dev(ctx_tgt, (uint32_t) target_layer_ids[k], nullptr, nullptr);
                }
            }
            if (nat.draft_batch) {
                ok = nat.draft_batch(nat.d, reqs.data(), (int) reqs.size(), any_dev_taps ? layers : nullptr,
                                     any_dev_taps ? (int) target_layer_ids_n : 0);
            } else if (reqs.size() == 1 && reqs[0].slot == 0) {
                const auto & r = reqs[0];
                ok = nat.draft(nat.d, r.use_dev_taps ? layers : nullptr, r.use_dev_taps ? (int) target_layer_ids_n : 0,
                               r.row0, r.taps_host, r.n_new, r.pos0, r.anchor, r.anchor_embd, r.drafts, r.probs);
            }
            for (const auto & job : jobs) {
                auto & sl = nat.slots[(size_t) job.sid];
                if (ok && job.n_new > 0) {
                    sl.ring_hi = std::max<int64_t>(sl.ring_hi, job.ctx_pos0 + job.n_new);
                }
                sl.pend_n        = 0;
                sl.pend_pos0     = -1;
                sl.pend_dev      = false;
                sl.pend_dev_row0 = 0;
                sl.pend_has_rows = false;
                sl.pend_rows.clear();
            }
        }

        // Flush any remaining pend_dev on non-drafting slots before returning to next target decode
        for (int sid = 0; sid < nat.n_slots; ++sid) {
            if (nat.slots[(size_t) sid].pend_n > 0 && nat.slots[(size_t) sid].pend_dev) {
                nat_commit_pending_now(sid);
            }
        }

        if (!ok || jobs.empty()) {
            return;
        }

        const double conf_dyn = [&]() {
            const char * cf = getenv("LLAMA_DFLASH_CONF");
            return cf ? atof(cf) : conf;
        }();
        const int max_blk_drafts = std::min(15, std::max(1, block_size - 1));
        if (fixed_last.size() < (size_t) n_seq) {
            fixed_last.resize(n_seq, 0);
        }

        for (const auto & job : jobs) {
            const int sid = job.sid;
            auto & dp     = dparams[(size_t) sid];
            auto & sl     = nat.slots[(size_t) sid];
            auto & result = *dp.result;
            const bool fixed = dp.fixed;
            fixed_last[(size_t) sid] = fixed;

            if (adapt_on && !fixed) {
                adapt.begin(sid);
            }
            sl.stat_p.clear();
            if (dp.result_parent) {
                dp.result_parent->clear();
            }

            if (job.want_tree && job.tree_rows > 0 && job.tree_k > 0 && dp.result_parent != nullptr) {
                const int t_max = std::min(15, tree_max_env > 0 ? std::min(tree_max_env, job.n_cap) : job.n_cap);
                const int t_rows = job.tree_rows;
                const int t_k    = job.tree_k;
                const float eff_alpha = dp.temp > 0.0f ? (tree_alpha * temp_scale) : tree_alpha;

                struct df2_tree_node {
                    int32_t tok;
                    int32_t parent;
                    int32_t depth;
                    int32_t cand_j;
                    float   prob;
                };
                struct df2_tree_cand {
                    float   prob;
                    int32_t parent;
                    int32_t depth;
                    int32_t tok;
                    int32_t cand_j;
                    bool operator<(const df2_tree_cand & o) const {
                        return prob < o.prob;
                    }
                };

                std::vector<df2_tree_node> nodes;
                nodes.reserve((size_t) t_max + 1);
                nodes.push_back({ dp.id_last, -1, 0, -1, 1.0f });

                std::priority_queue<df2_tree_cand> heap;
                auto expand_node = [&](int32_t u) {
                    const int d = nodes[(size_t) u].depth;
                    if (d >= t_rows) {
                        return;
                    }
                    const int b = (d == 0) ? 0 : (1 + (d - 1) * t_k + nodes[(size_t) u].cand_j);
                    const float   * sc = job.tree_pair.data() + (size_t) b * (size_t) t_k;
                    const int32_t * tk = job.tree_tok.data()  + (size_t) d * (size_t) t_k;

                    float mx = sc[0];
                    for (int j = 1; j < t_k; ++j) {
                        if (sc[j] > mx) { mx = sc[j]; }
                    }
                    float z = 0.0f;
                    float w[32];
                    for (int j = 0; j < t_k; ++j) {
                        w[j] = std::isfinite(sc[j]) ? std::exp((sc[j] - mx) * eff_alpha) : 0.0f;
                        z += w[j];
                    }
                    if (!(z > 0.0f)) {
                        return;
                    }
                    const float inv_z = 1.0f / z;
                    for (int j = 0; j < t_k; ++j) {
                        const int32_t tok = tk[j];
                        bool dup = false;
                        for (int p = 0; p < j; ++p) {
                            if (tk[p] == tok) { dup = true; break; }
                        }
                        if (dup) { continue; }
                        const float jp = nodes[(size_t) u].prob * (w[j] * inv_z);
                        if (jp >= tree_min_p) {
                            heap.push({ jp, u, d + 1, tok, j });
                        }
                    }
                };

                expand_node(0);
                while (!heap.empty() && (int) nodes.size() - 1 < t_max) {
                    const df2_tree_cand c = heap.top();
                    heap.pop();
                    const int32_t ni = (int32_t) nodes.size();
                    nodes.push_back({ c.tok, c.parent, c.depth, c.cand_j, c.prob });
                    expand_node(ni);
                }

                const int n_draft_nodes = (int) nodes.size() - 1;
                if (n_draft_nodes >= std::max(1, this->params.n_min)) {
                    // Sort draft nodes 1..n_draft_nodes into BFS (non-decreasing depth) order
                    std::vector<int32_t> order((size_t) n_draft_nodes);
                    for (int i = 0; i < n_draft_nodes; ++i) {
                        order[(size_t) i] = i + 1;
                    }
                    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
                        if (nodes[(size_t) a].depth != nodes[(size_t) b].depth) {
                            return nodes[(size_t) a].depth < nodes[(size_t) b].depth;
                        }
                        if (nodes[(size_t) a].parent != nodes[(size_t) b].parent) {
                            return nodes[(size_t) a].parent < nodes[(size_t) b].parent;
                        }
                        return nodes[(size_t) a].prob > nodes[(size_t) b].prob;
                    });
                    std::vector<int32_t> remap(nodes.size(), 0);
                    remap[0] = 0;
                    for (int i = 0; i < n_draft_nodes; ++i) {
                        remap[(size_t) order[(size_t) i]] = i + 1;
                    }
                    result.clear();
                    result.reserve((size_t) n_draft_nodes);
                    dp.result_parent->clear();
                    dp.result_parent->reserve((size_t) n_draft_nodes);
                    if (dp.result_q) {
                        dp.result_q->clear();
                    }
                    for (int i = 0; i < n_draft_nodes; ++i) {
                        const auto & nd = nodes[(size_t) order[(size_t) i]];
                        result.push_back(nd.tok);
                        dp.result_parent->push_back(remap[(size_t) nd.parent]);
                        sl.stat_p.push_back(nd.prob);
                    }
                    static bool logged_tree = false;
                    if (!logged_tree) {
                        logged_tree = true;
                        fprintf(stderr, "[dflash2] branching tree speculation active (max=%d, rows=%d, top_k=%d, alpha=%.2f, min_p=%.4f)\n",
                                t_max, t_rows, t_k, (double) tree_alpha, (double) tree_min_p);
                    }
                    continue;
                }
            }

            double conf_chain = 1.0;
            const double conf_j = fixed ? 0.0 : std::max(conf_dyn, spec_conf_at(job.apos));
            bool suffix_agrees = !fixed && job.anchor_match >= 0;
            const bool use_q = job.want_q && job.q_top_k > 0 && dp.result_q != nullptr;
            for (int j = 0; j < job.n_cap && j < max_blk_drafts; ++j) {
                float p_use = job.probs[j];
                if (suffix_agrees) {
                    const auto & hist = *dp.prompt;
                    const size_t pred_idx = (size_t) job.anchor_match + 1 + (size_t) j;
                    if (pred_idx < hist.size() && hist[pred_idx] == job.drafts[j]) {
                        if (p_use < lookup_prior) {
                            p_use = lookup_prior;
                            sl.lookup.n_boost++;
                        }
                    } else {
                        suffix_agrees = false;
                    }
                }
                if (!fixed && conf_j > 0.0 && (conf_chain *= p_use) < conf_j) {
                    break;
                }
                if (adapt_on && !fixed && !adapt.keep(sid, j, p_use)) {
                    break;
                }
                result.push_back(job.drafts[j]);
                sl.stat_p.push_back(p_use);
                if (use_q) {
                    std::vector<llama_token_data> q_row;
                    q_row.reserve((size_t) job.q_top_k);
                    const int32_t * qt = job.q_tok  + (size_t) j * 32;
                    const float   * qp = job.q_prob + (size_t) j * 32;
                    bool found_draft = false;
                    for (int k = 0; k < job.q_top_k; ++k) {
                        if (qp[k] > 0.0f) {
                            q_row.push_back({ qt[k], 0.0f, qp[k] });
                            if (qt[k] == job.drafts[j]) {
                                found_draft = true;
                            }
                        }
                    }
                    if (!found_draft) {
                        q_row.push_back({ job.drafts[j], 0.0f, 1.0f });
                    }
                    dp.result_q->push_back(std::move(q_row));
                }
            }

            // Extend DFlash2 draft via suffix-lookup chaining up to job.n_cap when the tail matches history
            if (!fixed && lookup_chain > 0 && dp.prompt && dp.prompt->size() >= 4 && (int) result.size() < job.n_cap) {
                const auto & hist = *dp.prompt;
                const size_t hn   = hist.size();
                const size_t rlen = result.size();
                auto tok_at = [&](size_t offset_from_end) -> llama_token {
                    if (offset_from_end < rlen) {
                        return result[rlen - 1 - offset_from_end];
                    }
                    const size_t rem = offset_from_end - rlen;
                    if (rem == 0) {
                        return dp.id_last;
                    }
                    return hist[hn - rem];
                };
                const int32_t m = sl.lookup.find(hist, tok_at(3), tok_at(2), tok_at(1), tok_at(0));
                if (m >= 0) {
                    const int room = std::min(lookup_chain, job.n_cap - (int) rlen);
                    int added = 0;
                    for (int c = 0; c < room; ++c) {
                        const size_t idx = (size_t) m + 1 + (size_t) c;
                        if (idx >= hn) {
                            break;
                        }
                        const llama_token ctok = hist[idx];
                        result.push_back(ctok);
                        if (use_q) {
                            dp.result_q->push_back({ { ctok, 0.0f, 1.0f } });
                        }
                        sl.stat_p.push_back(lookup_prior);
                        if (adapt_on) {
                            adapt.push_chained(sid, lookup_prior);
                        }
                        added++;
                    }
                    if (added > 0) {
                        sl.lookup.n_chain_calls++;
                        sl.lookup.n_chain_toks += (uint64_t) added;
                    }
                }
            }

            if (result.size() < (size_t) this->params.n_min) {
                result.clear();
                if (dp.result_q) {
                    dp.result_q->clear();
                }
            }
            if (adapt_on && !fixed && result.empty()) {
                adapt.no_draft(sid);
            }
        }

        // On recurrent/hybrid targets, keep concurrent draft lengths synchronized across active slots so
        // llama_batch_allocr does not split verification into separate unequal-length ubatches.
        if (n_active > 1 && nat.target_is_hybrid) {
            size_t min_len = SIZE_MAX;
            for (int sid : active_slots) {
                if (dparams[(size_t) sid].result) {
                    min_len = std::min(min_len, dparams[(size_t) sid].result->size());
                }
            }
            if (min_len < SIZE_MAX) {
                for (int sid : active_slots) {
                    auto * res = dparams[(size_t) sid].result;
                    if (res && res->size() > min_len) {
                        res->resize(min_len);
                        if (dparams[(size_t) sid].result_q && dparams[(size_t) sid].result_q->size() > min_len) {
                            dparams[(size_t) sid].result_q->resize(min_len);
                        }
                        if (adapt_on && min_len < adapt.st[(size_t) sid].ch.size()) {
                            adapt.st[(size_t) sid].ch.resize(min_len);
                        }
                        if (min_len < nat.slots[(size_t) sid].stat_p.size()) {
                            nat.slots[(size_t) sid].stat_p.resize(min_len);
                        }
                    }
                }
            }
        }
    }

    std::vector<float> features_buf; // [n_chunk, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    bool    is_dflash2     = false;
    bool    is_mrope       = false;
    int32_t selector_top_k = 0;

    // draft-dspark: the draft carries a Markov head and uses an anchor-first block layout
    const bool is_dspark;

    // dspark speculators
    bool sample_from_anchor = true;

    // block-internal attention
    bool causal_attn = false;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
        , is_dspark(type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        selector_top_k = llama_model_dflash_selector_top_k(model_dft);
        is_dflash2     = selector_top_k > 0;
        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        if (is_dspark && this->params.p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u, sample_from_anchor=%s\n", __func__,
                block_size, mask_token_id, target_layer_ids_n, sample_from_anchor ? "true" : "false");

        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most
        // block_size-1 draft tokens, anchor-first DSpark yields a full block_size draft tokens
        const int32_t n_draft_max = is_dspark && sample_from_anchor ? block_size : block_size - 1;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        {
            const char * ad = getenv("LLAMA_DFLASH_ADAPT");
            const char * cf = getenv("LLAMA_DFLASH_CONF");
            conf = cf ? atof(cf) : 0.0;
            adapt_on = (!ad || atoi(ad) != 0) && this->params.n_max >= 2 && conf <= 0.0;
            const char * rl = getenv("LLAMA_DFLASH_RULE");
            if (rl && strcmp(rl, "citron") == 0 && adapt_on && n_seq == 1 && this->params.n_max <= 7) {
                adapt_on  = false;
                citron_on = true;
                if (const char * cc = getenv("LLAMA_DFLASH_CITRON_CUTOFF")) {
                    cw.cutoff = atof(cc);
                }
                LOG_INF("%s: - draft length by Citron's rule (adaptive window, cutoff %.2f), up to %d drafts\n", __func__,
                        cw.cutoff, this->params.n_max);
            }
            if (conf > 0.0) {
                LOG_INF("%s: - draft length by Strata's rule: the product of the drafts' probabilities >= %.2f, up to %d drafts\n",
                        __func__, conf, this->params.n_max);
            }
            if (adapt_on) {
                char arch[32] = {};
                const llama_model * mt = this->params.ctx_tgt ? llama_get_model(this->params.ctx_tgt) : nullptr;
                const bool qwen4 = mt && llama_model_meta_val_str(mt, "general.architecture", arch, sizeof(arch)) > 0 &&
                                   strcmp(arch, "qwen4exp") == 0;
                adapt.init(n_seq, qwen4);
                LOG_INF("%s: - variable draft length (the MTP's rule), up to %d drafts\n", __func__, this->params.n_max);
            }
        }

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        // embd batches on an M-RoPE draft carry 4 position rows per token
        is_mrope = llama_model_rope_type(model_dft) == LLAMA_ROPE_TYPE_MROPE;

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && !is_dflash2) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings (DIAGNOSTIC LLAMA_DFLASH_NO_TAPS=1: off, the drafts
        // then worthless, to measure what the extraction costs the target)
        // DSpine uses pre-attn_norm (post_wres_read) taps on wide-residual targets; DFlash2 uses post-attn_norm.
        llama_set_embeddings_layer_inp_pre_norm(ctx_tgt, llama_model_is_dspine(model_dft));
        for (uint32_t k = 0; k < target_layer_ids_n && !df2_no_taps(); ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }
        // the hidden state the draft was trained on: "layer_input" or "attn_input"
        // (when absent, Qwen4Exp keeps its legacy model.type / LLAMA_DFLASH_TAP default)
        {
            char tap[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.target_feature_tap", tap, sizeof(tap)) >= 0) {
                if (std::strcmp(tap, "layer_input") == 0) {
                    llama_set_embeddings_layer_inp_attn(ctx_tgt, false);
                } else if (std::strcmp(tap, "attn_input") == 0) {
                    if (!llama_set_embeddings_layer_inp_attn(ctx_tgt, true)) {
                        throw std::runtime_error("DFlash: the draft reads the attention input, which this target does not expose");
                    }
                } else {
                    throw std::runtime_error(std::string("DFlash: unknown target_feature_tap: ") + tap);
                }
            }
        }
        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits.
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ !is_dflash2);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise

        if (is_dflash2 && n_seq <= 32) {
            const char * pack = (n_seq == 1) ? df2_pack_env() : nullptr;
            const bool allow_nat = llama_model_is_dspine(model_dft) ? df2_dspine_native_env_on() : (pack || df2_native_env_on());
            if (g_df2_pre || g_df2_defer_evict || allow_nat) {
                nat_init(pack, model_tgt, model_dft);
            }
        } else if (df2_pack_env()) {
            LOG_WRN("%s: LLAMA_DFLASH_PACK: a DFlash2 draft and one sequence only\n", __func__);
        }

        // a draft whose layers attend over a bounded window reads only the tail positions: the target extracts and
        // sends just those (a prompt's other rows were 51-61 KB a token device -> host -> device); LLAMA_DFLASH_TAIL=0 sends all
        {
            static const bool tail_on = !(getenv("LLAMA_DFLASH_TAIL") && atoi(getenv("LLAMA_DFLASH_TAIL")) == 0);
            int32_t tail_window = llama_model_is_dspine(model_dft) ? df2_dspine_window_env() : llama_model_swa_window_all(model_dft);
            if (tail_window <= 0 && nat.d != nullptr) {
                const int32_t swa_w = llama_model_swa_window(model_dft);
                const char * fw_env = getenv("LLAMA_DFLASH_FULL_WINDOW");
                const int32_t req_fw = fw_env ? atoi(fw_env) : 4096;
                tail_window = std::max(std::max(swa_w, 1024), std::min(req_fw, 16384));
            }
            if (tail_on && tail_window > 0) {
                nat_tail_window = tail_window;
                llama_set_embeddings_layer_inp_tail(ctx_tgt, (uint32_t) tail_window);
                LOG_INF("%s: - the target's features of the last %d positions only (the draft's context window)\n",
                        __func__, tail_window);
            }
        }
    }

    ~common_speculative_impl_draft_dflash() override {
        if (nat.d && nat.free_) {
            nat.free_(nat.d);
            nat.d = nullptr;
        }
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if ((size_t) seq_id < nat.slots.size()) {
            nat.slots[(size_t) seq_id].rng_init = false;
        }
        if ((size_t) seq_id < ref_rngs.size()) {
            ref_rngs[(size_t) seq_id].init = false;
        }
        if (citron_on) {   // Citron makes its AdaptiveWindow anew for each generation
            const double cut = cw.cutoff;
            cw = citron_window{};
            cw.cutoff = cut;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0 || nat.d) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool dev_only_set = false;   // llama_set_embeddings_layer_inp_dev_only decided (process)

    bool process_early() const override {
        // the ggml drafter only (the GPU drafter's own path reads the target's rows on the host)
        static const bool early = !getenv("LLAMA_DFLASH_EARLY") || atoi(getenv("LLAMA_DFLASH_EARLY")) != 0;
        static const bool cmp   = getenv("LLAMA_DFLASH_CMP") && atoi(getenv("LLAMA_DFLASH_CMP")) != 0;
        return early && !nat.d && !cmp;
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }
        // LLAMA_DFLASH_CMP=1 (diagnostic): the llama.cpp draft runs beside the GPU drafter, their drafts compared
        static const bool cmp = getenv("LLAMA_DFLASH_CMP") && atoi(getenv("LLAMA_DFLASH_CMP")) != 0;
        if (nat.d) {
            const bool ok = nat_process(batch_in);
            if (!cmp) {
                return ok;
            }
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);
        // from now on, a target batch of one ubatch leaves its rows on the device: this path reads them there (the ggml
        // drafter, the device path on, no diagnostic reading them on the host)
        if (!dev_only_set) {
            static const bool embd_copy_ = getenv("LLAMA_DFLASH_EMBD_COPY") && atoi(getenv("LLAMA_DFLASH_EMBD_COPY")) != 0;
            static const bool cmp_       = getenv("LLAMA_DFLASH_CMP") && atoi(getenv("LLAMA_DFLASH_CMP")) != 0;
            const bool dev_on_ = !(getenv("LLAMA_DFLASH_DEV") && atoi(getenv("LLAMA_DFLASH_DEV")) == 0);
            llama_set_embeddings_layer_inp_dev_only(this->params.ctx_tgt, dev_on_ && !embd_copy_ && !cmp_ && !nat.d &&
                    !getenv("LLAMA_DFLASH_CAPTURE") && !df2_no_taps());
            dev_only_set = true;
        }
        // the target's host buffers hold the batch's rows from row_first on (its tail, the draft's sliding window)
        const int32_t row_first = llama_get_embeddings_layer_inp_first(ctx_tgt);
        // LLAMA_DFLASH_DEV=0: the features through the host even when the target left them on the device
        static const bool dev_on = !(getenv("LLAMA_DFLASH_DEV") && atoi(getenv("LLAMA_DFLASH_DEV")) == 0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            // the rows before the tail are not held: outside the draft's window at the end of the batch
            i_batch_beg[seq_id] = std::max(i_batch_beg[seq_id], row_first);
            if (i_batch_beg[seq_id] > i_batch_end[seq_id]) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            // keep ctx_dft KV positions consistent across rewinds and multi-batch >32k prompts
            // where the target's SWA tail jumps past intermediate positions outside the draft window
            {
                auto * mem_dft = llama_get_memory(ctx_dft);
                const llama_pos first_pos = batch_in.tokens[i_batch_beg[seq_id]].pos[0];
                const llama_pos cur_max   = llama_memory_seq_pos_max(mem_dft, seq_id);
                if (cur_max >= 0) {
                    if (first_pos <= cur_max) {
                        llama_memory_seq_rm(mem_dft, seq_id, first_pos, -1);
                    } else if (first_pos > cur_max + 1) {
                        llama_memory_seq_rm(mem_dft, seq_id, -1, -1);
                    }
                }
            }

            for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                // the target's rows still on its device (a verification, a prompt of one ubatch): the draft's decode
                // copies them there (llama_set_dflash_feat_from), the batch's rows are placeholders
                const bool dev = dev_on && llama_set_dflash_feat_from(ctx_dft, ctx_tgt, target_layer_ids,
                        target_layer_ids_n, i_batch_beg[seq_id] + offset, n_chunk);
                // on the device the rows are placeholders, nothing copied (llama_embd_placeholder; before, 40 KiB a row
                // copied three times on the host between the verification and the injection; LLAMA_DFLASH_EMBD_COPY=1)
                static const bool embd_copy = getenv("LLAMA_DFLASH_EMBD_COPY") && atoi(getenv("LLAMA_DFLASH_EMBD_COPY")) != 0;
                const bool placeholder = dev && !embd_copy;
                if (!placeholder) {
                    features_buf.resize((size_t) n_chunk * n_embd_enc);
                }
                // gather target features per extract layer; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                for (uint32_t k = 0; !dev && k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i - row_first) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = batch_in.tokens[i_batch_beg[seq_id] + offset + i].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ placeholder ? llama_embd_placeholder() : features_buf.data() + (size_t) i * n_embd_enc,
                            1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        if (citron_on) {
            const int64_t t = ggml_time_us();
            if (cw.pending0 && cw.t_start > 0) {   // a round of no draft: from its draft's start to this one's
                cw.observe(0, (t - cw.t_start) / 1000.0);
            }
            cw.pending0 = false;
            cw.t_start  = t;
        }
        static const bool cmp = getenv("LLAMA_DFLASH_CMP") && atoi(getenv("LLAMA_DFLASH_CMP")) != 0;
        if (nat.d && cmp) {
            // the llama.cpp draft first (into a copy), then the GPU drafter's: their prefix in common
            auto & dp = dparams[0];
            llama_tokens mine;
            llama_tokens * keep = dp.result;
            dp.result = &mine;
            const bool ad = adapt_on;
            adapt_on = false;
            draft_ref(dparams);
            dp.result = keep;
            adapt_on = ad;
            // the llama.cpp draft's candidates at the first position (its lattice row 1: 16 ids, then the scores)
            std::vector<int32_t> cand_ref;
            if (const float * lat = llama_get_embeddings_nextn(params.ctx_dft)) {
                for (int j = 0; j < selector_top_k; ++j) {
                    cand_ref.push_back((int32_t) lat[(size_t) 1 * n_embd_dec + j]);
                }
            }
            nat_draft(dparams);
            {
                static auto dbg = (int (*)(void *, int32_t *, float *)) df2_proc("ggml_backend_cuda_dflash2_debug_top");
                std::vector<int32_t> tk((size_t) std::max(1, block_size - 1) * (size_t) selector_top_k);
                std::vector<float>   tv((size_t) std::max(1, block_size - 1) * (size_t) selector_top_k);
                static int64_t n_top = 0, sum_ov = 0, n_best_in = 0;
                if (dbg && !cand_ref.empty() && dbg(nat.d, tk.data(), tv.data()) > 0) {
                    int ov = 0, best = 0;
                    for (int j = 0; j < selector_top_k; ++j) {
                        ov += std::find(cand_ref.begin(), cand_ref.end(), tk[j]) != cand_ref.end();
                        if (tv[j] > tv[best]) best = j;
                    }
                    n_top++; sum_ov += ov;
                    n_best_in += std::find(cand_ref.begin(), cand_ref.end(), tk[best]) != cand_ref.end();
                    if (n_top % 100 == 0) {
                        LOG_INF("dflash cmp top-%d at the first position: %.1f in common, the GPU's best logit in the reference's set %.1f %%\n",
                                selector_top_k, (double) sum_ov / n_top, 100.0 * n_best_in / n_top);
                    }
                }
            }
            static auto dbg_rows = (bool (*)(void *, int, float *)) df2_proc("ggml_backend_cuda_dflash2_debug_rows");
            static int n_dump = 0;
            if (dbg_rows && !g_df2_dump.empty() && n_dump < 6) {
                n_dump++;
                std::vector<float> mine_rows((size_t) block_size * (size_t) n_embd_dec);
                std::string line;
                for (int st = 0; st <= 6; ++st) {
                    const std::string nm = st == 0 ? "inp_noise_embd" : st == 6 ? "result_norm" : "l_out-" + std::to_string(st - 1);
                    auto it = g_df2_dump.find(nm);
                    if (it == g_df2_dump.end() || !dbg_rows(nat.d, st, mine_rows.data())) {
                        continue;
                    }
                    const int rows = (int) std::min<size_t>((size_t) block_size, it->second.size() / n_embd_dec);
                    line += " " + nm + ":";
                    for (int r = 0; r < rows; ++r) {
                        double e = 0, b = 0;
                        for (int k = 0; k < n_embd_dec; ++k) {
                            const double x = mine_rows[(size_t) r * n_embd_dec + k], y = it->second[(size_t) r * n_embd_dec + k];
                            e += (x - y) * (x - y); b += y * y;
                        }
                        char buf[32]; snprintf(buf, sizeof(buf), " %.3f", b > 0 ? std::sqrt(e / b) : -1.0);
                        line += buf;
                    }
                }
                LOG_INF("dflash dump round %d (rel. L2 error per row):%s\n", n_dump, line.c_str());
            }
            const auto & theirs = *dp.result;
            size_t k = 0;
            while (k < mine.size() && k < theirs.size() && mine[k] == theirs[k]) {
                ++k;
            }
            static int64_t n_cmp = 0, n_first = 0, sum_k = 0;
            n_cmp++; n_first += k > 0; sum_k += k;
            if (n_cmp % 100 == 0) {
                LOG_INF("dflash cmp: %lld rounds, first draft the same %.1f %%, %.2f drafts in common a round\n",
                        (long long) n_cmp, 100.0 * n_first / n_cmp, (double) sum_k / n_cmp);
            }
            return;
        }
        if (nat.d) {
            nat_draft(dparams);
            return;
        }
        draft_ref(dparams);
    }

    void draft_ref(common_speculative_draft_params_vec & dparams) {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode)
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;

            const int32_t n_block_tokens = n_draft + (is_dspark && sample_from_anchor ? 0 : 1);
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, !is_dflash2);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            if (is_dflash2) {
                const float * lattice = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

                const bool fixed = dp.fixed;
                if (fixed_last.size() < (size_t) n_seq) {
                    fixed_last.resize(n_seq, 0);
                }
                fixed_last[seq_id] = fixed;
                if (adapt_on && !fixed) {
                    adapt.begin(seq_id);
                }
                const bool reject_on = []() {
                    const char * v = getenv("LLAMA_DFLASH_REJECT");
                    return !v || atoi(v) != 0;
                }();
                const float temp_scale = []() {
                    const char * v = getenv("LLAMA_DFLASH_TEMP_SCALE");
                    return (v && v[0]) ? std::max(0.05f, (float) atof(v)) : 0.7f;
                }();
                const bool use_q = reject_on && !fixed && dp.result_q != nullptr && dp.temp > 0.0f;
                if (use_q) {
                    if (ref_rngs.size() < (size_t) n_seq) {
                        ref_rngs.resize(n_seq);
                    }
                    auto & rs = ref_rngs[(size_t) seq_id];
                    if (!rs.init || rs.seed != dp.seed) {
                        uint32_t s = dp.seed;
                        if (s == LLAMA_DEFAULT_SEED) {
                            s = (uint32_t) std::random_device{}();
                        }
                        rs.rng.seed(s ^ (0x9e3779b9u * (uint32_t) (seq_id + 1)));
                        rs.seed = dp.seed;
                        rs.init = true;
                    }
                }
                const float inv_t = use_q ? (1.0f / std::max(1e-5f, dp.temp * temp_scale)) : 1.0f;
                const bool want_p = !fixed && (citron_on || getenv("LLAMA_DFLASH_STATS") != nullptr);
                nat.stat_p.clear();
                int32_t predecessor = 0;
                std::vector<float> q_w;
                if (use_q) {
                    q_w.resize((size_t) selector_top_k);
                }
                for (int32_t i = 1; i < n_block_tokens; ++i) {
                    const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                    const float * scores = row + selector_top_k + (size_t) predecessor * selector_top_k;

                    const int32_t best_j = (int32_t) std::distance(scores,
                            std::max_element(scores, scores + selector_top_k));
                    if (!fixed && (params.p_min > 0.0f || adapt_on || want_p)) {
                        // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                        float sum = 0.0f;
                        for (int32_t k = 0; k < selector_top_k; ++k) {
                            sum += std::exp(scores[k] - scores[best_j]);
                        }
                        if (1.0f / sum < params.p_min) {
                            break;
                        }
                        if (adapt_on && !adapt.keep(seq_id, (int) result.size(), 1.0f / sum)) {
                            break;
                        }
                        nat.stat_p.push_back(1.0f / sum);   // LLAMA_DFLASH_STATS (the ggml drafter too)
                    }
                    if (use_q) {
                        const float bv = scores[best_j];
                        float z_t = 0.0f;
                        if (std::isfinite(bv)) {
                            for (int32_t k = 0; k < selector_top_k; ++k) {
                                q_w[(size_t) k] = std::exp((scores[k] - bv) * inv_t);
                                z_t += q_w[(size_t) k];
                            }
                        } else {
                            for (int32_t k = 0; k < selector_top_k; ++k) {
                                q_w[(size_t) k] = (k == best_j) ? 1.0f : 0.0f;
                            }
                            z_t = 1.0f;
                        }
                        const float inv_zt = 1.0f / z_t;
                        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
                        const float u = uni(ref_rngs[(size_t) seq_id].rng);
                        int32_t sj = best_j;
                        bool picked = false;
                        float cdf = 0.0f;
                        std::vector<llama_token_data> q_row;
                        q_row.reserve((size_t) selector_top_k);
                        for (int32_t k = 0; k < selector_top_k; ++k) {
                            const float qk = q_w[(size_t) k] * inv_zt;
                            if (qk > 0.0f) {
                                q_row.push_back({ (llama_token) row[k], 0.0f, qk });
                                if (!picked) {
                                    cdf += qk;
                                    if (u < cdf) {
                                        sj = k;
                                        picked = true;
                                    }
                                }
                            }
                        }
                        predecessor = sj;
                        result.push_back((llama_token) row[sj]);
                        dp.result_q->push_back(std::move(q_row));
                    } else {
                        predecessor = best_j;
                        result.push_back((llama_token) row[best_j]);
                    }
                }
                if (citron_on && !fixed) {
                    result.resize(cw.choose(nat.stat_p));
                    nat.stat_p.resize(result.size());
                    if (dp.result_q && dp.result_q->size() > result.size()) {
                        dp.result_q->resize(result.size());
                    }
                    cw.pending0 = result.empty();
                }

                // DIAGNOSTIC LLAMA_DFLASH_KEEP=k: the block computed at n_max + 1 rows, only its first k drafts kept (the
                // acceptance of a short window from a full block, as Strata's drafter always computes 8 rows)
                static const int keep_k = getenv("LLAMA_DFLASH_KEEP") ? atoi(getenv("LLAMA_DFLASH_KEEP")) : 0;
                if (keep_k > 0 && result.size() > (size_t) keep_k) {
                    result.resize(keep_k);
                    if (dp.result_q && dp.result_q->size() > (size_t) keep_k) {
                        dp.result_q->resize(keep_k);
                    }
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    if (dp.result_q) {
                        dp.result_q->clear();
                    }
                }
                if (adapt_on && !fixed && result.empty()) {
                    adapt.no_draft(seq_id);
                }
                continue;
            }

            if (is_dspark) {
                // DSpark: read from the first draft slot, truncate below the confidence threshold
                const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
                // bonus-anchor drafts read the mask positions only, like DFlash
                const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const int32_t idx = beg + i;

                    if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                        break;
                    }

                    common_sampler_sample(smpl, ctx_dft, idx, true);

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = cur_p->data[0].id;

                    common_sampler_accept(smpl, id, true);

                    result.push_back(id);
                }
            } else {
                // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
                for (int32_t i = 1; i < n_block_tokens; ++i) {
                    common_sampler_sample(smpl, ctx_dft, beg + i, true);

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = cur_p->data[0].id;

                    if (cur_p->data[0].p < params.p_min) {
                        break;
                    }

                    common_sampler_accept(smpl, id, true);

                    result.push_back(id);
                }
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }

        // On recurrent/hybrid targets, keep concurrent draft lengths synchronized across active slots so
        // llama_batch_allocr does not split verification into separate unequal-length ubatches.
        if (n_seq > 1 && this->params.ctx_tgt) {
            const llama_model * mt = llama_get_model(this->params.ctx_tgt);
            if (mt && (llama_model_is_recurrent(mt) || llama_model_is_hybrid(mt))) {
                size_t min_len = SIZE_MAX;
                int n_active = 0;
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_block_beg[seq_id] >= 0 && dparams[seq_id].result) {
                        min_len = std::min(min_len, dparams[seq_id].result->size());
                        ++n_active;
                    }
                }
                if (n_active > 1 && min_len < SIZE_MAX) {
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_block_beg[seq_id] >= 0 && dparams[seq_id].result && dparams[seq_id].result->size() > min_len) {
                            dparams[seq_id].result->resize(min_len);
                            if (dparams[seq_id].result_q && dparams[seq_id].result_q->size() > min_len) {
                                dparams[seq_id].result_q->resize(min_len);
                            }
                            if (adapt_on && min_len < adapt.st[seq_id].ch.size()) {
                                adapt.st[seq_id].ch.resize(min_len);
                            }
                        }
                    }
                }
            }
        }
    }

    static constexpr uint32_t DF2_STATE_MAGIC   = 0x44463253u; // "DF2S"
    static constexpr uint32_t DF2_STATE_VERSION = 1u;
    struct df2_spec_state_hdr {
        uint32_t magic;
        uint32_t version;
        int32_t  n_embd_enc;
        int32_t  pend_n;
        int64_t  pend_pos0;
        int64_t  ring_hi;
        uint64_t ring_bytes;
    };

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!nat.d || seq_id < 0 || seq_id >= nat.n_slots || !nat.state_size || (!nat.get_state_slot && (seq_id != 0 || !nat.get_state))) {
            return false;
        }
        const auto & sl   = nat.slots[(size_t) seq_id];
        int     pend_n    = sl.pend_n;
        int64_t pend_pos0 = sl.pend_pos0;
        std::vector<float> pend_rows;
        if (pend_n > 0 && pend_n <= block_size && pend_pos0 >= 0) {
            const size_t need_floats = (size_t) pend_n * (size_t) n_embd_enc;
            if (!sl.pend_dev) {
                if (sl.pend_host.size() >= need_floats) {
                    pend_rows.assign(sl.pend_host.begin(), sl.pend_host.begin() + need_floats);
                } else {
                    pend_n = 0;
                }
            } else if (nat.read_dev_taps && target_layer_ids_n > 0 && target_layer_ids_n <= 8) {
                auto * ctx_tgt = this->params.ctx_tgt;
                const float * layers[8] = {};
                bool ok_dev = true;
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    int64_t r0 = 0, nr = 0;
                    layers[k] = llama_get_layer_inp_dev(ctx_tgt, (uint32_t) target_layer_ids[k], &r0, &nr);
                    if (!layers[k] || sl.pend_dev_row0 + pend_n > nr) {
                        ok_dev = false;
                        break;
                    }
                }
                if (ok_dev) {
                    pend_rows.resize(need_floats);
                    if (!nat.read_dev_taps(nat.d, layers, (int) target_layer_ids_n, sl.pend_dev_row0, pend_n, pend_rows.data())) {
                        pend_rows.clear();
                        pend_n = 0;
                    }
                } else {
                    pend_n = 0;
                }
            } else {
                pend_n = 0;
            }
        } else {
            pend_n = 0;
        }

        const size_t ring_bytes = nat.state_size(nat.d, sl.ring_hi);
        const size_t pend_bytes = pend_rows.size() * sizeof(float);
        data.resize(sizeof(df2_spec_state_hdr) + pend_bytes + ring_bytes);
        df2_spec_state_hdr hdr = {
            DF2_STATE_MAGIC,
            DF2_STATE_VERSION,
            n_embd_enc,
            pend_n,
            pend_n > 0 ? pend_pos0 : -1,
            sl.ring_hi,
            (uint64_t) ring_bytes,
        };
        uint8_t * p = data.data();
        std::memcpy(p, &hdr, sizeof(hdr));
        p += sizeof(hdr);
        if (pend_bytes > 0) {
            std::memcpy(p, pend_rows.data(), pend_bytes);
            p += pend_bytes;
        }
        if (ring_bytes > 0) {
            if (this->params.ctx_tgt) {
                llama_synchronize(this->params.ctx_tgt);
            }
            const size_t written = nat.get_state_slot
                ? nat.get_state_slot(nat.d, (int) seq_id, sl.ring_hi, p, ring_bytes)
                : nat.get_state(nat.d, sl.ring_hi, p, ring_bytes);
            if (written != ring_bytes) {
                data.clear();
                return false;
            }
        }
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!nat.d || seq_id < 0 || seq_id >= nat.n_slots) {
            return;
        }
        if (data.empty()) {
            // Caller restored a KV checkpoint without a companion DFlash2 ring snapshot:
            // bump the slot's ring epoch and clear pending taps so stale K/V from an earlier request cannot leak.
            nat_reset_slot((int) seq_id);
            auto & sl        = nat.slots[(size_t) seq_id];
            sl.ring_hi       = 0;
            sl.pend_pos0     = -1;
            sl.pend_n        = 0;
            sl.pend_dev      = false;
            sl.pend_dev_row0 = 0;
            sl.pend_host.clear();
            sl.ring_stale    = false;
            return;
        }
        if ((!nat.set_state_slot && (seq_id != 0 || !nat.set_state)) || data.size() < sizeof(df2_spec_state_hdr)) {
            return;
        }
        df2_spec_state_hdr hdr;
        std::memcpy(&hdr, data.data(), sizeof(hdr));
        if (hdr.magic != DF2_STATE_MAGIC || hdr.version != DF2_STATE_VERSION ||
                hdr.n_embd_enc != n_embd_enc || hdr.pend_n < 0 || hdr.pend_n > block_size) {
            return;
        }
        const size_t pend_bytes = (size_t) hdr.pend_n * (size_t) n_embd_enc * sizeof(float);
        if (data.size() != sizeof(df2_spec_state_hdr) + pend_bytes + (size_t) hdr.ring_bytes) {
            return;
        }
        const uint8_t * p = data.data() + sizeof(df2_spec_state_hdr);
        const uint8_t * p_ring = p + pend_bytes;
        int64_t restored_hi = 0;
        if (hdr.ring_bytes > 0) {
            if (this->params.ctx_tgt) {
                llama_synchronize(this->params.ctx_tgt);
            }
            const bool ok_set = nat.set_state_slot
                ? nat.set_state_slot(nat.d, (int) seq_id, p_ring, (size_t) hdr.ring_bytes, &restored_hi)
                : nat.set_state(nat.d, p_ring, (size_t) hdr.ring_bytes, &restored_hi);
            if (!ok_set) {
                return;
            }
        }
        auto & sl        = nat.slots[(size_t) seq_id];
        sl.ring_hi       = hdr.ring_hi;
        sl.pend_pos0     = hdr.pend_n > 0 ? hdr.pend_pos0 : -1;
        sl.pend_n        = hdr.pend_n;
        sl.pend_dev      = false;
        sl.pend_dev_row0 = 0;
        sl.ring_stale    = false;
        sl.pend_host.resize((size_t) hdr.pend_n * (size_t) n_embd_enc);
        if (pend_bytes > 0) {
            std::memcpy(sl.pend_host.data(), p, pend_bytes);
        }
    }

    void nat_commit_pending_now(llama_seq_id seq_id) {
        if (!nat.d || seq_id < 0 || seq_id >= nat.n_slots) {
            return;
        }
        auto & sl = nat.slots[(size_t) seq_id];
        if (sl.pend_n <= 0 || sl.pend_pos0 < 0) {
            return;
        }
        if (sl.pend_dev) {
            auto * ctx_tgt = this->params.ctx_tgt;
            const float * layers[8] = {};
            bool ok = target_layer_ids_n > 0 && target_layer_ids_n <= 8;
            for (uint32_t k = 0; k < target_layer_ids_n && ok; ++k) {
                int64_t r0 = 0, nr = 0;
                layers[k] = llama_get_layer_inp_dev(ctx_tgt, (uint32_t) target_layer_ids[k], &r0, &nr);
                if (!layers[k]) {
                    ok = false;
                } else if (sl.pend_has_rows) {
                    if ((int) sl.pend_rows.size() < sl.pend_n) {
                        ok = false;
                    } else {
                        for (int ri = 0; ri < sl.pend_n; ++ri) {
                            if (sl.pend_rows[(size_t) ri] < 0 || sl.pend_rows[(size_t) ri] >= nr) {
                                ok = false;
                                break;
                            }
                        }
                    }
                } else if (sl.pend_dev_row0 + sl.pend_n > nr) {
                    ok = false;
                }
            }
            if (ok) {
                if (sl.pend_has_rows) {
                    nat_ctx_dev_rows_slot(seq_id, layers, (int) target_layer_ids_n, sl.pend_rows.data(), sl.pend_n, sl.pend_pos0);
                } else {
                    nat_ctx_dev_slot(seq_id, layers, (int) target_layer_ids_n, sl.pend_dev_row0, sl.pend_n, sl.pend_pos0);
                }
                sl.ring_hi = std::max<int64_t>(sl.ring_hi, sl.pend_pos0 + sl.pend_n);
            }
        } else if (!sl.pend_host.empty()) {
            nat_ctx_host_slot(seq_id, sl.pend_host.data(), sl.pend_n, sl.pend_pos0);
            sl.ring_hi = std::max<int64_t>(sl.ring_hi, sl.pend_pos0 + sl.pend_n);
        }
        sl.pend_n        = 0;
        sl.pend_pos0     = -1;
        sl.pend_dev      = false;
        sl.pend_dev_row0 = 0;
        sl.pend_has_rows = false;
        sl.pend_rows.clear();
    }

    void on_draft_skipped(llama_seq_id seq_id) override {
        if (nat.d && seq_id >= 0 && seq_id < nat.n_slots && nat.slots[(size_t) seq_id].pend_n > 0) {
            nat_commit_pending_now(seq_id);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        // a fixed draft (the server's warm-up): no statistics, the length rules learn nothing from it
        if (!is_other && seq_id >= 0 && (size_t) seq_id < fixed_last.size() && fixed_last[seq_id]) {
            fixed_last[seq_id] = 0;
            if (nat.d && seq_id < nat.n_slots) {
                nat.slots[(size_t) seq_id].stat_p.clear();
            } else {
                nat.stat_p.clear();
            }
            if (citron_on) {
                cw.t_start  = 0;
                cw.pending0 = false;
            }
            if (adapt_on && seq_id < (llama_seq_id) n_seq) {
                adapt.no_draft(seq_id);
            }
            return;
        }
        if (nat.d && seq_id >= 0 && seq_id < nat.n_slots) {
            auto & sl = nat.slots[(size_t) seq_id];
            if (!is_other) {
                if (sl.lookup.last_was_copy) {
                    sl.lookup.last_was_copy = false;
                    if (n_accepted < 2) {
                        sl.lookup.copy_cooldown = 8;
                    }
                } else if (sl.lookup.copy_cooldown > 0) {
                    sl.lookup.copy_cooldown--;
                }
            }
            if (sl.pend_n > 0) {
                sl.pend_n = std::min(sl.pend_n, (int) n_accepted + 1);
                sl.pend_has_rows = false;
                sl.pend_rows.clear();
                if (is_other) {
                    // WP 2.1: commit accepted verification tap rows immediately when preempted by another
                    // drafter (e.g. ngram-adaptive) so the next target decode never overwrites t_layer_inp.
                    nat_commit_pending_now(seq_id);
                }
            }
            if (!is_other) {
                static const char * sf = getenv("LLAMA_DFLASH_STATS");
                if (sf && !nat.stat_f) {
                    nat.stat_f = fopen(sf, "a");
                }
                if (nat.stat_f && !sl.stat_p.empty()) {
                    fprintf(nat.stat_f, "%zu %u", sl.stat_p.size(), (unsigned) n_accepted);
                    for (float q : sl.stat_p) {
                        fprintf(nat.stat_f, " %.4f", q);
                    }
                    fprintf(nat.stat_f, "\n");
                    fflush(nat.stat_f);
                }
                sl.stat_p.clear();
            }
        }
        if (citron_on) {
            if (!is_other && cw.t_start > 0 && !cw.pending0) {
                cw.observe(n_accepted, (ggml_time_us() - cw.t_start) / 1000.0);
            }
            cw.t_start  = 0;
            cw.pending0 = false;
        }
        if (adapt_on && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            if (is_other) {
                adapt.no_draft(seq_id);
            } else {
                adapt.accept(seq_id, n_accepted);
            }
        }
    }

    void accept_tree(llama_seq_id seq_id, const std::vector<int32_t> & accepted_rows, bool is_other) override {
        const uint16_t n_accepted = accepted_rows.size() > 1 ? (uint16_t) (accepted_rows.size() - 1) : 0;
        if (nat.d && seq_id >= 0 && seq_id < nat.n_slots) {
            auto & sl = nat.slots[(size_t) seq_id];
            if (!is_other) {
                sl.lookup.last_was_copy = false;
                if (sl.lookup.copy_cooldown > 0) {
                    sl.lookup.copy_cooldown--;
                }
            }
            if (sl.pend_n > 0 && !accepted_rows.empty()) {
                if (sl.pend_dev) {
                    sl.pend_rows.clear();
                    sl.pend_rows.reserve(accepted_rows.size());
                    for (int32_t r : accepted_rows) {
                        sl.pend_rows.push_back((int32_t) (sl.pend_dev_row0 + r));
                    }
                    sl.pend_has_rows = true;
                    sl.pend_n = (int) accepted_rows.size();
                } else if (!sl.pend_host.empty()) {
                    const size_t tn = (size_t) target_layer_ids_n * (size_t) n_embd_tgt;
                    std::vector<float> compact(accepted_rows.size() * tn);
                    for (size_t i = 0; i < accepted_rows.size(); ++i) {
                        const int32_t r = accepted_rows[i];
                        if (r >= 0 && (size_t) (r + 1) * tn <= sl.pend_host.size()) {
                            std::memcpy(compact.data() + i * tn, sl.pend_host.data() + (size_t) r * tn, tn * sizeof(float));
                        }
                    }
                    sl.pend_host = std::move(compact);
                    sl.pend_has_rows = false;
                    sl.pend_rows.clear();
                    sl.pend_n = (int) accepted_rows.size();
                }
                if (is_other) {
                    nat_commit_pending_now(seq_id);
                }
            }
            if (!is_other) {
                sl.stat_p.clear();
            }
        }
        if (adapt_on && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            adapt.no_draft(seq_id);
        }
        GGML_UNUSED(n_accepted);
    }
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    // catch-up rows of small batches (a verification) not decoded yet, per seq: each token with the hidden row it
    // pairs with. accept() drops the rejected ones and the next draft() decodes the rest in its first pass, one
    // graph instead of two; any other process() call decodes them first
    std::vector<std::vector<llama_token>> defer_tok;
    std::vector<std::vector<llama_pos>>   defer_pos;
    std::vector<std::vector<float>>       defer_h;
    int32_t n_defer_max = 0;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    std::vector<bool> kv_hash_due;   // LLAMA_MTP_KV_HASH: a prompt batch was processed since the last draft

    // DIAGNOSTIC LLAMA_MTP_STATS=file: one line per verified draft, "n_draft n_accepted step_ms" then each draft token's
    // probability over the draft's top 10 and its logit lead over the runner-up
    FILE *                           stat_f = nullptr;
    std::vector<std::vector<float>>  stat_p;
    int64_t                          stat_t = 0;
    uint64_t                         stat_cpu_rows = 0, stat_cpu_experts = 0, stat_cpu_later = 0;   // at the last line
    int64_t                          stat_draft_us = 0;   // the last draft()'s duration

    // The draft's length chosen token by token (LLAMA_MTP_ADAPT=0: always n_max). Draft token j's probability over the
    // draft's top 10 gives its chance of acceptance (mtp_chance, recorded steps), scaled by the request's acceptance
    // against those chances (obs / exp over its last ADAPT_WIN windows, bounded to [0.5, 1.5]: code that repeats runs above
    // 1, prose below). c_j, the product of the chances up to j, is what keeping j gains on average. Draft j, computed, is
    // kept while c_j >= R * dT_j, dT_j = s (G[j+1] - G[j]) + c m - t_d: R the request's tokens per ms; a step with k
    // drafts costs s G[k] + c e, G the GPU's part (a shape fitted at fixed lengths, 21 Nov., the tail skip off: steps
    // fitted on the length and their CPU experts, R2 0.94 - 0.99), e its distinct CPU experts per MoE block
    // (llama_moe_cpu_counts), c an expert's CPU time (49 - 66 us here); m the CPU experts a draft token adds in this
    // passage (counted in the step itself: the experts a block's tokens past the first bring first, per draft verified;
    // 1.5 on an English essay, 60 on a code edit: the text sets it, not the length chosen); t_d a draft pass (computed
    // already: only its verification is at stake). The first draft is always kept (a window without one verifies nothing:
    // a low scale would stop the drafts for good); draft j+1 is not computed when even the best chance could not pay its
    // dT, its pass included. s and c by recursive least squares on (G[k], e) -> the step's duration (a prior of ~200
    // steps at s 1, c 57 us; forgetting 0.995; bounded: s 0.67 - 1.5, c 20 - 150 us), each observation bounded to
    // [0.67, 1.5] of its prediction (a slow step, a graph's capture, cannot rule a length out); t_d EMA 0.2; R, m and
    // obs / exp over the request's last ADAPT_WIN windows. Two ggml_time_us and three atomic reads per step.
    // 21 Nov., replays of 10 kinds of text (Spec-Bench's six, an essay in English and in French, a code rewrite and a code
    // edit), the tail skip off, n_max 4 against 2 fixed drafts: +5.2 % on average, the worst -0.2 % (a window of 8:
    // +4.1 / -3.1 %, 32: +4.8 / -2.8 %, an exponential decay 0.97 with a fixed cost shape: +4.0 / -6.0 %); the server
    // (the tail skip on): +4.1 % (MTP), +5.5 % (ngram-simple with MTP) on tg-bench's short answers.
    static constexpr int ADAPT_KMAX = 16;
    static constexpr int ADAPT_SMAX = 8;
    static constexpr int ADAPT_WIN  = 16;
    bool               adapt_on = false;
    double             adapt_T[ADAPT_KMAX + 1];   // the GPU's part of a step with k drafts (ms, at s = 1)
    double             adapt_scale = 1.0;          // s
    double             adapt_c     = 0.057;        // a CPU expert (ms)
    // the least squares' covariance of (s, c): a prior worth ~200 steps (a step's noise ~4 ms2, G ~20 ms, e ~200 experts);
    // a weaker one (0.02, 4e-4: under a step) let the first steps, s and c rising together with the length, send them to
    // their bounds (21 Nov., the code edit: c 143 us, s 0.69, a draft's cost 9 ms instead of 5, windows of one draft)
    double             adapt_P[2][2] = { { 5e-5, 0.0 }, { 0.0, 5e-7 } };
    double             adapt_td    = 0.9;          // a draft pass (ms)
    uint64_t           adapt_ce = 0, adapt_cl = 0; // the CPU counters at the last step
    int                adapt_passes     = 0;       // the last draft()'s passes
    int                adapt_n_drafting = 0;       // sequences drafted in the last draft() call
    bool               sync_draft_len   = false;   // keep concurrent draft lengths equal on recurrent/hybrid targets
    // Empirical per-concurrency timing for synchronized multi-seq adaptive drafting:
    //   adapt_ver_ms[n_act][k]: target decode time (ms, excluding draft()) when n_act sequences verify k drafts each
    //   adapt_p1_ms[n_act]:     marginal draft pass time (ms, passes i >= 1) for n_act concurrent sequences
    uint64_t           adapt_step_seq      = 0;
    uint64_t           adapt_step_recorded = 0;
    double             adapt_step_l_per    = 0.0;
    int64_t            adapt_p1_us         = 0;
    double             adapt_ver_ms[ADAPT_SMAX + 1][ADAPT_KMAX + 1] = {};
    int                adapt_ver_n[ADAPT_SMAX + 1][ADAPT_KMAX + 1]  = {};
    double             adapt_p1_ms[ADAPT_SMAX + 1]                  = {};
    int                adapt_p1_n[ADAPT_SMAX + 1]                   = {};
    struct adapt_state {
        double c = 1.0, s = 1.0, R = 0.1;   // this window's product of chances, its scale and rate
        std::vector<float> ch;              // the chances of its drafts (unscaled)
        double obs = 0.0, exp = 0.0, tok = 0.0, ms = 0.0;   // sums over the last ADAPT_WIN windows
        double m = 0.0;                     // the CPU experts a draft token adds (per MoE block summed)
        double win[ADAPT_WIN][6] = {};      // per window: accepted, expected, tokens, ms, CPU experts brought late, drafts
        int    win_n = 0, win_h = 0;
        int64_t t_prev = 0;
    };
    std::vector<adapt_state> adapt;

    static float mtp_chance(float p) {
        // acceptance by bin of the stated probability (Basalt's bins), pooled over four positions: 1,785 steps of four
        // drafts recorded with LLAMA_MTP_STATS (tg-bench MTP: the essay and the code rewrite after 19k, 21 Nov.)
        static const float edge[] = { 0.3f,  0.5f,  0.7f,  0.8f,  0.9f,  0.95f, 0.99f };
        static const float rate[] = { 0.27f, 0.33f, 0.41f, 0.51f, 0.69f, 0.73f, 0.79f, 0.96f };
        int b = 0;
        while (b < 7 && p >= edge[b]) {
            ++b;
        }
        return rate[b];
    }

    // pipeline stages: the target's batch of several ubatches taken during its decode, ubatch by ubatch, from its rows
    // on the device (llama_set_nextn_rows_cb); process() then has nothing to replay
    bool         rows_cb_ok   = false;   // the current target batch is taken by on_rows
    llama_seq_id rows_cb_seq  = -1;
    int64_t      rows_cb_n    = 0;       // its rows taken so far
    int64_t      rows_cb_done = -1;      // the size of the batch taken whole, until process() sees it
    bool         rows_cb_window_ok = true; // cleared if draft KV seq_rm fails on a windowed batch

    static bool rows_cb(void * user, const llama_nextn_rows * r) {
        return static_cast<common_speculative_impl_draft_mtp *>(user)->on_rows(*r);
    }

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_out(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_out(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        if (const char * sf = getenv("LLAMA_MTP_STATS")) {
            stat_f = fopen(sf, "a");
            stat_p.resize(n_seq);
        }
        {
            const char * ad = getenv("LLAMA_MTP_ADAPT");
            adapt_on = (!ad || atoi(ad) != 0) && this->params.n_max >= 2;
        }
        if (adapt_on) {
            adapt.assign(n_seq, adapt_state{});
            char arch_buf[64] = {};
            const bool is_nemochonk = llama_model_meta_val_str(llama_get_model(ctx_tgt), "general.architecture", arch_buf, sizeof(arch_buf)) > 0
                && strcmp(arch_buf, "nemochonk") == 0;
            const char * nc_env = getenv("LLAMA_MTP_ADAPT_NEMOCHONK");
            const bool nc_priors = is_nemochonk && nc_env && atoi(nc_env) != 0;
            // the GPU's part fitted on 21 Nov. (RX 7900 XT, the QSA decode op, n_max 1 - 4, four texts; 0 drafts: 1 - (2 - 1)),
            // then +2.5 ms a draft; RLS adapts adapt_scale across models/GPUs (override with LLAMA_MTP_ADAPT_G0)
            double G0[5] = { 12.70, 14.79, 16.88, 19.11, 21.58 };
            double tail_slope = 2.5;
            if (nc_priors) {
                // NemoChonk-Nano-95B-A7B (ungated 2-matrix MoE, 40 layers): faster base step, ~38 us/CPU expert, ~1.4 ms draft pass
                const double nc_G0[5] = { 9.50, 11.40, 13.40, 15.60, 18.00 };
                for (int k = 0; k < 5; ++k) { G0[k] = nc_G0[k]; }
                adapt_c    = 0.038;
                adapt_td   = 1.4;
                tail_slope = 2.2;
            }
            if (const char * g_env = getenv("LLAMA_MTP_ADAPT_G0")) {
                double p[5] = {};
                if (sscanf(g_env, "%lf,%lf,%lf,%lf,%lf", &p[0], &p[1], &p[2], &p[3], &p[4]) == 5) {
                    for (int k = 0; k < 5; ++k) { G0[k] = p[k]; }
                }
            }
            for (int k = 0; k <= ADAPT_KMAX; ++k) {
                adapt_T[k] = k <= 4 ? G0[k] : G0[4] + tail_slope * (k - 4);
            }
            LOG_INF("%s: variable draft length, up to %d drafts%s\n", __func__, this->params.n_max,
                    nc_priors ? " (nemochonk priors)" : "");
        }

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend (disabled under LLAMA_TP_DRAFT=1 where TP vtopk handles sampling)
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && !llama_tp_draft_on()) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;
        {
            const auto * tgt_model = llama_get_model(ctx_tgt);
            sync_draft_len = llama_model_is_recurrent(tgt_model) || llama_model_is_hybrid(tgt_model);
        }

        // pipeline stages (the only targets that call it): a prompt batch taken ubatch by ubatch during the target's
        // decode; its host buffer then holds no nextn rows of a whole -b (raised to the context with the stages)
        static const bool h_dev_off = getenv("LLAMA_MTP_H_DEVICE") && atoi(getenv("LLAMA_MTP_H_DEVICE")) == 0;
        static const bool rows_off  = getenv("LLAMA_MTP_ROWS_CB") && atoi(getenv("LLAMA_MTP_ROWS_CB")) == 0;
        if (!h_dev_off && !rows_off && !chain_heads && !is_mem_shared && n_mtp_layers == 1) {
            llama_set_nextn_rows_cb(ctx_tgt, rows_cb, this);
        }
        // the target's output buffer at its final size now (nextn rows of a whole batch, the outputs of
        // a verification: n_max drafted tokens + 1 per sequence), not grown at the first requests
        llama_output_reserve(ctx_tgt, (int32_t) n_seq * (this->params.n_max + 1));

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = this->params.n_max;

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        kv_hash_due.assign(n_seq, false);
        defer_tok.assign(n_seq, {});
        defer_pos.assign(n_seq, {});
        defer_h.assign(n_seq, {});
        n_defer_max = (int32_t) n_seq * (this->params.n_max + 1);
    }

    int32_t n_deferred() const {
        int32_t n = 0;
        for (const auto & t : defer_tok) {
            n += (int32_t) t.size();
        }
        return n;
    }

    void defer_clear(llama_seq_id seq_id) {
        defer_tok[seq_id].clear();
        defer_pos[seq_id].clear();
        defer_h[seq_id].clear();
    }

    // the deferred rows of a seq are valid only right before pos: they are the positions just before the next row of
    // the seq. Rows left by another request (one slot served in turn, the other request's state reloaded from the
    // prompt cache) or by a cancelled prefill sit elsewhere and would be decoded at the head of the next batch: the
    // draft's M-RoPE check then fails (#5). Those are dropped
    void defer_keep_before(llama_seq_id seq_id, llama_pos pos) {
        while (!defer_pos[seq_id].empty() && defer_pos[seq_id].back() >= pos) {
            defer_tok[seq_id].pop_back();
            defer_pos[seq_id].pop_back();
            defer_h[seq_id].resize(defer_h[seq_id].size() - n_embd);
        }
        if (!defer_pos[seq_id].empty() && defer_pos[seq_id].back() + 1 != pos) {
            defer_clear(seq_id);
        }
    }

    // add the deferred rows of a seq to the batch (no output)
    void defer_add(llama_seq_id seq_id) {
        for (size_t r = 0; r < defer_tok[seq_id].size(); ++r) {
            const int32_t idx = batch.add(defer_tok[seq_id][r], defer_pos[seq_id][r], seq_id, false);
            batch.set_embd(idx, { defer_h[seq_id].data() + r * n_embd, 1, (size_t) n_embd });
        }
    }

    // LLAMA_MTP_WINDOW skips prompt rows before the tail window. Non-M-RoPE draft models require
    // consecutive KV positions (Y == X + 1), so clear only this sequence's draft KV before a
    // window-induced discontinuity. M-RoPE / IMRoPE draft models (n_pos_per_embd > 1) allow forward
    // position jumps and retain their prior draft KV. Returns false if the draft memory cannot clear
    // the sequence (caller falls back to unwindowed decode for that batch). Never touches ctx_tgt.
    bool ensure_draft_kv_for_window(llama_context * ctx_dft, llama_seq_id seq_id, llama_pos first_pos) {
        if (!ctx_dft) {
            return true;
        }
        if (const auto * model_dft = llama_get_model(ctx_dft)) {
            const auto rope_type = llama_model_rope_type(model_dft);
            if (rope_type == LLAMA_ROPE_TYPE_MROPE || rope_type == LLAMA_ROPE_TYPE_IMROPE) {
                return true;
            }
        }
        auto * mem_dft = llama_get_memory(ctx_dft);
        if (!mem_dft) {
            return true;
        }
        const llama_pos kv_pos_max = llama_memory_seq_pos_max(mem_dft, seq_id);
        if (kv_pos_max < 0 || first_pos <= kv_pos_max + 1) {
            return true;
        }
        if (!llama_memory_seq_rm(mem_dft, seq_id, -1, -1)) {
            SPC_WRN("LLAMA_MTP_WINDOW: failed to clear draft KV for seq %d (kv_pos_max=%d, first_pos=%d); "
                    "disabling window for this batch\n", (int) seq_id, (int) kv_pos_max, (int) first_pos);
            return false;
        }
        return true;
    }

    // the target's decode of a batch of several ubatches (pipeline stages): r.rows == NULL asks whether this impl takes
    // the batch; then each ubatch's rows, on the device until this returns: decoded by the draft as process() would
    // through llama_set_mtp_h_from, row 0 of each ubatch paired with the last row of the one before (pending_h)
    bool on_rows(const llama_nextn_rows & r) {
        auto * ctx_dft = this->params.ctx_dft;
        if (!r.rows) {
            rows_cb_done = -1;
            rows_cb_n    = 0;
            rows_cb_seq  = r.seq_id;
            rows_cb_window_ok = true;
            rows_cb_ok   = r.tokens && r.seq_id >= 0 && r.seq_id < (llama_seq_id) n_seq;
            return rows_cb_ok;
        }
        const llama_seq_id seq_id = rows_cb_seq;
        if (!rows_cb_ok || r.row0 != rows_cb_n || r.rows->ne[0] != n_embd) {
            return false;
        }
        if (r.row0 == 0) {
            // as process(): the draft's own cells from the batch on are dropped, the deferred rows before it decoded first
            // on their own
            const llama_pos pos_beg = r.pos[0];
            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pos_beg, -1);
            defer_keep_before(seq_id, pos_beg);
            if (n_deferred() > 0) {
                batch.clear();
                for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                    defer_add(s);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (rc != 0) {
                    SPC_ERR("llama_process(ctx_dft) of the deferred rows failed rc=%d\n", (int) rc);
                    return false;
                }
                for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                    defer_clear(s);
                }
            }
        }
        // TRIAL LLAMA_MTP_WINDOW=N (see process()): the draft decodes the last N rows of the batch only; the rows of this
        // ubatch before them are skipped, its last row still kept for the next ubatch (pending_h)
        // 32k prompts, N = 4096 (16 Nov.): -ub 32768 3109 / 3128 / 3090 / 3090 t/s -> 3173 / 3196 / 3135 / 3121, -ub 9536
        // 2568 / 2548 / 2569 / 2501 -> 2572 / 2568 / 2537 / 2573. After a 251k prompt (-b 32768, an imposed text, 8 runs
        // each, alternated): 501.4 tokens accepted of 600 against 503.5 (500 - 504 against 502 - 504), the step 29.85 ms
        // against 29.56: the generation 1.2 % slower. Off by default
        static const int mtp_window_cb = getenv("LLAMA_MTP_WINDOW") ? atoi(getenv("LLAMA_MTP_WINDOW")) : 0;
        if (r.row0 == 0 && mtp_window_cb > 0 && r.n_total > mtp_window_cb && !r.ev_done) {
            const int64_t win0_raw = r.n_total - mtp_window_cb;
            const llama_pos est_first_pos = win0_raw < r.n_rows ? r.pos[win0_raw] : (r.pos[0] + (llama_pos) win0_raw);
            if (!ensure_draft_kv_for_window(ctx_dft, seq_id, est_first_pos)) {
                rows_cb_window_ok = false;
            }
        }
        const int64_t win0    = (rows_cb_window_ok && mtp_window_cb > 0 && r.n_total > mtp_window_cb) ? r.n_total - mtp_window_cb : 0;
        const int64_t k_first = std::min<int64_t>(std::max<int64_t>(win0 - r.row0, 0), r.n_rows);
        if (k_first == r.n_rows && !r.ev_done) {
            ggml_backend_tensor_get(r.rows, pending_h[seq_id].data(), (size_t) (r.n_rows - 1) * r.rows->nb[1],
                    (size_t) n_embd * sizeof(float));
            rows_cb_n += r.n_rows;
            if (rows_cb_n == r.n_total) {
                rows_cb_done = r.n_total;
            }
            return true;
        }
        const int64_t i_beg = r.ev_done ? 0 : k_first;
        if (win0 > 0 && !r.ev_done && i_beg < r.n_rows) {
            if (!ensure_draft_kv_for_window(ctx_dft, seq_id, r.pos[i_beg])) {
                SPC_ERR("LLAMA_MTP_WINDOW: draft KV discontinuity at pos=%d could not be cleared\n", (int) r.pos[i_beg]);
                return false;
            }
        }
        if (!llama_set_mtp_h_rows_ev(ctx_dft, r.rows, r.n_rows, r.backend, pending_h[seq_id].data(), r.ev_ready)) {
            SPC_ERR("%s", "the draft has no backend on the device of the target's rows\n");
            return false;
        }
        if (k_first > 0 && !r.ev_done) {
            llama_set_mtp_h_window(ctx_dft, k_first);
        }
        batch.clear();
        for (int64_t i = r.ev_done ? 0 : k_first; i < r.n_rows; ++i) {
            batch.add(r.tokens[i], r.pos[i], seq_id, false);
        }
        const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            SPC_ERR("llama_process(ctx_dft) of the target rows [%lld, %lld) failed rc=%d\n", (long long) r.row0,
                    (long long) (r.row0 + r.n_rows), (int) rc);
            return false;
        }
        if (r.ev_done) {
            // the target's staging copy (LLAMA_MTP_ROWS_ASYNC): its next copy waits on the GPU for these reads, the draft
            // runs beside the target's next ubatch; its own later passes are behind it on its stream
            if (!llama_mtp_h_rows_record(ctx_dft, r.backend, r.ev_done)) {
                SPC_ERR("%s", "the draft has no backend on the device of the target's rows\n");
                return false;
            }
            memcpy(pending_h[seq_id].data(), r.last_row, (size_t) n_embd * sizeof(float));
        } else {
            // its copies from the target's rows done before the target's next ubatch overwrites them
            llama_synchronize(ctx_dft);
            ggml_backend_tensor_get(r.rows, pending_h[seq_id].data(), (size_t) (r.n_rows - 1) * r.rows->nb[1],
                    (size_t) n_embd * sizeof(float));
        }
        rows_cb_n += r.n_rows;
        if (rows_cb_n == r.n_total) {
            rows_cb_done = r.n_total;
        }
        return true;
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        if (this->params.ctx_tgt) {
            llama_set_nextn_rows_cb(this->params.ctx_tgt, nullptr, nullptr);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
        if (adapt_on) {
            adapt[seq_id] = adapt_state{};   // a request's own acceptance and rate (the cost table stays)
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos kv_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        const llama_pos def_pos_max = (seq_id >= 0 && seq_id < (llama_seq_id) n_seq && !defer_pos[seq_id].empty())
            ? defer_pos[seq_id].back() : -1;
        const llama_pos pos_max = std::max(kv_pos_max, def_pos_max);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d (kv=%d defer=%d) < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, (int) kv_pos_max, (int) def_pos_max, N - 1);
        }
    }

    static constexpr uint32_t MTP_STATE_MAGIC = 0x4D545031u; // "MTP1"

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }
        const uint32_t n_def = (uint32_t) defer_tok[seq_id].size();
        const size_t pend_bytes = (size_t) n_embd * sizeof(float);
        const size_t tok_bytes  = (size_t) n_def * sizeof(llama_token);
        const size_t pos_bytes  = (size_t) n_def * sizeof(llama_pos);
        const size_t dh_bytes   = (size_t) n_def * (size_t) n_embd * sizeof(float);
        if (pending_h[seq_id].size() != (size_t) n_embd || defer_pos[seq_id].size() != n_def ||
                defer_h[seq_id].size() != (size_t) n_def * (size_t) n_embd) {
            return false;
        }
        data.resize(3 * sizeof(uint32_t) + pend_bytes + tok_bytes + pos_bytes + dh_bytes);
        uint8_t * p = data.data();
        const uint32_t hdr[3] = { MTP_STATE_MAGIC, (uint32_t) n_embd, n_def };
        std::memcpy(p, hdr, sizeof(hdr)); p += sizeof(hdr);
        std::memcpy(p, pending_h[seq_id].data(), pend_bytes); p += pend_bytes;
        if (n_def > 0) {
            std::memcpy(p, defer_tok[seq_id].data(), tok_bytes); p += tok_bytes;
            std::memcpy(p, defer_pos[seq_id].data(), pos_bytes); p += pos_bytes;
            std::memcpy(p, defer_h[seq_id].data(),   dh_bytes);  p += dh_bytes;
        }
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || data.size() < 3 * sizeof(uint32_t)) {
            return;
        }
        uint32_t hdr[3];
        std::memcpy(hdr, data.data(), sizeof(hdr));
        if (hdr[0] != MTP_STATE_MAGIC || (int32_t) hdr[1] != n_embd) {
            return;
        }
        const uint32_t n_def = hdr[2];
        const size_t pend_bytes = (size_t) n_embd * sizeof(float);
        const size_t tok_bytes  = (size_t) n_def * sizeof(llama_token);
        const size_t pos_bytes  = (size_t) n_def * sizeof(llama_pos);
        const size_t dh_bytes   = (size_t) n_def * (size_t) n_embd * sizeof(float);
        if (data.size() != sizeof(hdr) + pend_bytes + tok_bytes + pos_bytes + dh_bytes) {
            return;
        }
        const uint8_t * p = data.data() + sizeof(hdr);
        pending_h[seq_id].resize(n_embd);
        std::memcpy(pending_h[seq_id].data(), p, pend_bytes); p += pend_bytes;
        defer_tok[seq_id].resize(n_def);
        defer_pos[seq_id].resize(n_def);
        defer_h[seq_id].resize((size_t) n_def * (size_t) n_embd);
        if (n_def > 0) {
            std::memcpy(defer_tok[seq_id].data(), p, tok_bytes); p += tok_bytes;
            std::memcpy(defer_pos[seq_id].data(), p, pos_bytes); p += pos_bytes;
            std::memcpy(defer_h[seq_id].data(),   p, dh_bytes);  p += dh_bytes;
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();
        if (n_tokens > 64) {   // LLAMA_MTP_KV_HASH: a prompt batch
            for (int k = 0; k < n_tokens; ++k) {
                const llama_seq_id sq = batch_in.tokens[k].seq_id;
                if (sq >= 0 && sq < (llama_seq_id) n_seq) {
                    kv_hash_due[sq] = true;
                }
            }
        }

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // the batch was taken during the target's decode (on_rows): its last row is pending_h, as below for a prompt batch
        {
            const int64_t done = rows_cb_done;
            rows_cb_done = -1;
            if (done == n_tokens && rows_cb_seq >= 0 && i_batch_beg[rows_cb_seq] == 0 && i_batch_end[rows_cb_seq] == n_tokens - 1) {
                verify_h_rows[rows_cb_seq] = 1;
                verify_h[rows_cb_seq] = pending_h[rows_cb_seq];
                return true;
            }
        }

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            // draft() wrote its own cells from the verified frontier on (the drafted positions,
            // with the draft's hidden rows): drop them before replaying the target rows there,
            // or the draft attention reads both the stale and the replayed cell of a position
            if (!chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        const llama_pos pos_beg = batch_in.tokens[i_batch_beg[seq_id]].pos[0];
                        llama_memory_seq_rm(mem_dft, seq_id, pos_beg, -1);
                        // so is a deferred row there, and one not right before this batch is stale
                        defer_keep_before(seq_id, pos_beg);
                    }
                }
            }

            // pair each token with the tgt embedding shifted right by one position, and
            // the first token of each sequence with the pending embedding from a previous run
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            const float * h_tgt = llama_get_embeddings_nextn(ctx_tgt);

            // a small batch (a verification) is decoded with the next draft's first pass
            if (!chain_heads && !batch_in.has_embd() && n_deferred() + n_tokens <= n_defer_max) {
                for (int k = 0; k < n_tokens; ++k) {
                    const llama_seq_id seq_id = batch_in.tokens[k].seq_id;

                    const float * h_row = k == i_batch_beg[seq_id]
                        ? pending_h[seq_id].data()
                        : h_tgt + (size_t) (k - 1) * n_embd;

                    defer_tok[seq_id].push_back(batch_in.tokens[k].id);
                    defer_pos[seq_id].push_back(batch_in.tokens[k].pos[0]);
                    defer_h[seq_id].insert(defer_h[seq_id].end(), h_row, h_row + n_embd);
                }
            } else {
                // flush deferred token rows first when they cannot share a batch with this pass
                // (overflowing n_batch, or this batch carries vision embeddings which cannot mix with tokens)
                if (!chain_heads && n_deferred() > 0 && (batch_in.has_embd() || n_deferred() + n_tokens > (int32_t) llama_n_batch(ctx_dft))) {
                    batch.clear();
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        defer_add(seq_id);
                    }
                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                    if (rc != 0) {
                        SPC_ERR("llama_process(ctx_dft) of the deferred rows failed rc=%d\n", (int) rc);
                        return false;
                    }
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        defer_clear(seq_id);
                    }
                }

                batch.clear();

                // one sequence with nothing deferred before it: the target's rows stay on the device, the draft copies
                // them there (llama_set_mtp_h_from); through the batch, 335 MB per 8192 rows went device -> host ->
                // batch -> device, host time between two ubatches of the prefill
                int n_seq_in = 0;
                llama_seq_id seq_in = 0;
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        n_seq_in++;
                        seq_in = seq_id;
                    }
                }
                static const bool h_dev_off = getenv("LLAMA_MTP_H_DEVICE") && atoi(getenv("LLAMA_MTP_H_DEVICE")) == 0;
                const bool is_mixed = batch_in.has_token() && batch_in.has_embd();
                const bool h_dev = !h_dev_off && !is_mixed && !chain_heads && n_mtp_layers == 1 && n_seq_in == 1 && n_deferred() == 0 &&
                    llama_set_mtp_h_from(ctx_dft, ctx_tgt, pending_h[seq_in].data());

                // TRIAL LLAMA_MTP_WINDOW=N: a prompt batch gives the draft its last N rows only (Strata's --mtp-window: the
                // draft layer then attends to the end of the context; its drafts are verified, so only the acceptance
                // can change)
                static const int mtp_window = getenv("LLAMA_MTP_WINDOW") ? atoi(getenv("LLAMA_MTP_WINDOW")) : 0;

                // per-sequence window start when host-staging a multi-seq or deferred batch
                std::vector<int32_t> seq_k_first(n_seq, 0);
                if (!h_dev && !chain_heads && mtp_window > 0) {
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] >= 0) {
                            const int32_t n_seq_tok = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
                            seq_k_first[seq_id] = n_seq_tok > mtp_window
                                ? (i_batch_end[seq_id] + 1 - mtp_window)
                                : i_batch_beg[seq_id];
                            if (seq_k_first[seq_id] > i_batch_beg[seq_id]) {
                                const llama_pos first_pos = batch_in.tokens[seq_k_first[seq_id]].pos[0];
                                if (!ensure_draft_kv_for_window(ctx_dft, seq_id, first_pos)) {
                                    seq_k_first[seq_id] = i_batch_beg[seq_id];
                                }
                            }
                        }
                    }
                }

                int k_first = h_dev && mtp_window > 0 && n_tokens > mtp_window ? n_tokens - mtp_window : 0;
                if (k_first > 0) {
                    const llama_pos first_pos = batch_in.tokens[k_first].pos[0];
                    if (!ensure_draft_kv_for_window(ctx_dft, seq_in, first_pos)) {
                        k_first = 0;
                    }
                }
                if (k_first > 0) {
                    llama_set_mtp_h_window(ctx_dft, k_first);
                }

                // MTP contexts do not support mixed token/embd batches: split mixed batches (e.g. llama-server prompts
                // packing text tokens and image embeddings together) into contiguous homogeneous runs
                auto fill_run = [&](int k_beg, int k_end, bool add_deferred) -> int {
                    batch.clear();
                    int n_added = 0;
                    if (add_deferred && !h_dev) {
                        // deferred rows first, they precede this batch (skip for sequences truncated by mtp_window)
                        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                            if (i_batch_beg[seq_id] >= 0 && seq_k_first[seq_id] > i_batch_beg[seq_id]) {
                                continue;
                            }
                            n_added += (int) defer_tok[seq_id].size();
                            defer_add(seq_id);
                        }
                    }
                    for (int k = k_beg; k < k_end; ++k) {
                        const auto & t = batch_in.tokens[k];
                        const llama_seq_id seq_id = t.seq_id;
                        if (!h_dev && !chain_heads && mtp_window > 0 && k < seq_k_first[seq_id]) {
                            continue;
                        }

                        // vision tokens carry an embedding instead of a token id
                        const int32_t idx = t.id != LLAMA_TOKEN_NULL
                            ? batch.add(t.id, t.pos[0], seq_id, false)
                            : batch.add_embd(t.embd, t.pos.data(), seq_id, false);
                        ++n_added;
                        if (h_dev) {
                            continue;
                        }

                        const float * h_row = k == i_batch_beg[seq_id]
                            ? pending_h[seq_id].data()
                            : h_tgt + (size_t) (k - 1) * n_embd;

                        if (t.id != LLAMA_TOKEN_NULL) {
                            batch.set_embd(idx, { h_row, 1, (size_t) n_embd });
                        } else {
                            batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                        }
                    }
                    return n_added;
                };

                if (!is_mixed) {
                    fill_run(k_first, n_tokens, true);
                }

                auto * mem_dft = llama_get_memory(ctx_dft);

                bool ok = true;
                for (int head = 0; head < n_mtp_layers; ++head) {
                    if (chain_heads) {
                        // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                            if (i_batch_beg[seq_id] < 0) {
                                continue;
                            }
                            llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                        }
                        llama_set_nextn_layer_offset(ctx_dft, head);
                    }

                    if (!is_mixed) {
                        const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                        if (rc != 0) {
                            SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                                    head, (int) rc, (int) batch_in.tokens[0].pos[0]);
                            ok = false;
                            break;
                        }
                    } else {
                        for (int k_beg = k_first; k_beg < n_tokens; ) {
                            const bool run_tok = batch_in.tokens[k_beg].id != LLAMA_TOKEN_NULL;
                            int k_end = k_beg + 1;
                            while (k_end < n_tokens && (batch_in.tokens[k_end].id != LLAMA_TOKEN_NULL) == run_tok) {
                                ++k_end;
                            }
                            if (fill_run(k_beg, k_end, false) == 0) {
                                k_beg = k_end;
                                continue;
                            }
                            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                            if (rc != 0) {
                                SPC_ERR("llama_process(ctx_dft) head=%d run=[%d,%d) failed rc=%d (pos=%d)\n",
                                        head, k_beg, k_end, (int) rc, (int) batch_in.tokens[k_beg].pos[0]);
                                ok = false;
                                break;
                            }
                            k_beg = k_end;
                        }
                        if (!ok) {
                            break;
                        }
                    }
                }

                if (chain_heads) {
                    llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
                }
                if (!ok) {
                    return false;
                }
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    defer_clear(seq_id);
                }
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            // a verification keeps every row for accept(); a prompt batch only its last one (pending_h): copying
            // the 8192 rows of a prompt batch took ~50 ms of host time between two ubatches of the prefill.
            // WP 2.1: allow up to max(n_max + 1, 17) rows so hybrid n-gram verifications retain all verify_h rows.
            const int32_t n_all      = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            const int32_t verify_cap = std::max<int32_t>(this->params.n_max + 1, 17);
            const int32_t n_rows     = n_all > verify_cap ? 1 : n_all;
            const int32_t i_beg  = i_batch_end[seq_id] - n_rows + 1;
            verify_h_rows[seq_id] = n_rows;
            verify_h[seq_id].resize((size_t) n_rows * n_embd);

            for (int32_t i = 0; i < n_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, i_beg + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (n_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        const int64_t stat_t0 = stat_f || adapt_on ? ggml_time_us() : 0;
        struct stat_scope {
            int64_t t0; int64_t & acc;
            ~stat_scope() { if (t0) { acc = ggml_time_us() - t0; } }
        } stat_sc { stat_t0, stat_draft_us };
        auto & ctx_dft = params.ctx_dft;

        // DIAGNOSTIC (LLAMA_MTP_KV_HASH=1): the draft's state of each drafting sequence at the first draft after a
        // prompt batch (its K/V of the prompt) and its deferred rows, hashed: the paths that feed it (host rows, device
        // rows per ubatch) compare on it
        {
            static const bool kv_hash = getenv("LLAMA_MTP_KV_HASH") && atoi(getenv("LLAMA_MTP_KV_HASH")) != 0;
            if (kv_hash) {
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (!dparams[seq_id].drafting || !kv_hash_due[seq_id]) {
                        continue;
                    }
                    kv_hash_due[seq_id] = false;
                    std::vector<uint8_t> st(llama_state_seq_get_size(ctx_dft, seq_id));
                    const size_t n = llama_state_seq_get_data(ctx_dft, st.data(), st.size(), seq_id);
                    uint64_t h = 1469598103934665603ull;
                    for (size_t i = 0; i < n; ++i) {
                        h = (h ^ st[i]) * 1099511628211ull;
                    }
                    uint64_t hd = 1469598103934665603ull;
                    for (float v : defer_h[seq_id]) {
                        uint32_t u; memcpy(&u, &v, 4);
                        hd = (hd ^ u) * 1099511628211ull;
                    }
                    if (const char * dump = getenv("LLAMA_MTP_KV_DUMP")) {   // the state itself, to compare offsets
                        static int n_dump = 0;
                        const std::string path = std::string(dump) + "." + std::to_string(n_dump++);
                        if (FILE * f = fopen(path.c_str(), "wb")) {
                            fwrite(st.data(), 1, n, f);
                            fclose(f);
                        }
                    }
                    LOG_INF("%s: MTP KV hash seq %d: state %zu bytes %016llx, pos_max %d, %zu deferred rows %016llx\n",
                            __func__, (int) seq_id, n, (unsigned long long) h,
                            (int) llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id), defer_tok[seq_id].size(),
                            (unsigned long long) hd);
                }
            }
        }

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            if (stat_f) {
                stat_p[seq_id].clear();
            }
            if (adapt_on) {
                auto & a = adapt[seq_id];
                a.c = 1.0;
                a.ch.clear();
                a.s = a.exp >= 0.5 ? std::min(1.5, std::max(0.5, a.obs / a.exp)) : 1.0;
                a.R = a.ms > 0.0 ? a.tok / a.ms : 0.1;
            }
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            // the catch-up rows process() deferred, in the same pass
            defer_keep_before(seq_id, dp.pos0);
            defer_add(seq_id);

            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            batch.set_embd(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });

            i_last[seq_id] = idx;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        adapt_n_drafting = n_drafting;
        ++adapt_step_seq;
        adapt_p1_us = 0;
        const bool sync_all = sync_draft_len && n_drafting > 1;
        int sync_n_max = params.n_max;
        if (sync_all) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (drafting[seq_id]) {
                    sync_n_max = std::min(sync_n_max, dparams[seq_id].n_max);
                }
            }
            if (sync_n_max <= 0) {
                n_drafting = 0;
            }
        }
        int i = 0;
        int n_passes = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            // LLAMA_MTP_PASS_TIME=1 (diagnostic): host time of a draft pass split into the launch (llama_process), the wait
            // for the device plus the sampling (the first read of the outputs synchronizes), and the rest
            static const bool pass_time = getenv("LLAMA_MTP_PASS_TIME") && atoi(getenv("LLAMA_MTP_PASS_TIME")) != 0;
            const int64_t pt0 = (pass_time || (adapt_on && i > 0)) ? ggml_time_us() : 0;

            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }
            n_passes++;
            const int64_t pt1 = pass_time ? ggml_time_us() : 0;
            if (pass_time) {
                llama_synchronize(ctx_dft);
            }
            const int64_t pt2 = pass_time ? ggml_time_us() : 0;

            if (i == 0) {
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        defer_clear(seq_id);
                    }
                }
            }
            struct pass_time_scope {
                bool on; int64_t t0, t1, t2; int first;
                ~pass_time_scope() {
                    if (!on) {
                        return;
                    }
                    static int64_t a_launch = 0, a_wait = 0, a_rest = 0, a_first = 0, n = 0, n_first = 0;
                    const int64_t t3 = ggml_time_us();
                    a_launch += t1 - t0; a_wait += t2 - t1; a_rest += t3 - t2; n++;
                    if (first) { a_first += t3 - t0; n_first++; }
                    if (n % 1000 == 0) {
                        LOG_INF("mtp pass time: %lld passes: launch %.1f us, device wait %.1f us, sample+rest %.1f us, "
                                "first pass %.1f us\n", (long long) n, (double) a_launch / n, (double) a_wait / n,
                                (double) a_rest / n, n_first ? (double) a_first / n_first : 0.0);
                        a_launch = a_wait = a_rest = a_first = n = n_first = 0;
                    }
                }
            } pts { pass_time, pt0, pt1, pt2, i == 0 };

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            batch.clear();

            if (sync_all) {
                // Recurrent/hybrid target requires equal_seqs(): keep all active sequences at the
                // exact same draft length so target verification stays in a single batched ubatch.
                struct sync_step_item {
                    llama_seq_id seq_id;
                    llama_token  id;
                    const float * h_row;
                    const llama_token_data_array * cur_p;
                    float  p0;
                    float  q;
                    double c_next;
                };
                std::vector<sync_step_item> items;
                items.reserve(n_drafting);

                double sum_c  = 0.0;
                double sum_R  = 0.0;
                double sum_m  = 0.0;
                double sum_p0 = 0.0;
                bool   any_above_pmin = false;

                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (!drafting[seq_id]) {
                        continue;
                    }
                    auto * smpl = smpls[seq_id].get();
                    const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                    const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);
                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;
                    const float p0 = cur_p->data[0].p;
                    if (p0 >= params.p_min) {
                        any_above_pmin = true;
                    }
                    sum_p0 += p0;

                    float q = 0.0f;
                    double c_next = 0.0;
                    if (adapt_on) {
                        const auto & a = adapt[seq_id];
                        q = mtp_chance(p0);
                        c_next = a.c * std::min(1.0, a.s * q);
                        sum_c += c_next;
                        sum_R += a.R;
                        sum_m += a.m;
                    }
                    items.push_back({ seq_id, id, h_row, cur_p, p0, q, c_next });
                }

                const int n_act = (int) items.size();
                if (adapt_on && i > 0 && pt0 > 0) {
                    adapt_p1_us += ggml_time_us() - pt0;
                }
                const int sa = std::min(n_act, ADAPT_SMAX);
                const auto sync_verify_delta = [&](int k_from) -> double {
                    const int kf = std::min(k_from, ADAPT_KMAX - 1);
                    if (adapt_ver_n[sa][kf] >= 2 && adapt_ver_n[sa][kf + 1] >= 2) {
                        return std::max(0.2, adapt_ver_ms[sa][kf + 1] - adapt_ver_ms[sa][kf]);
                    }
                    const double solo_d = std::max(0.3, adapt_scale * (adapt_T[kf + 1] - adapt_T[kf]) - 0.9);
                    return std::max(0.3, 0.90 * (double) n_act * solo_d + adapt_c * sum_m);
                };
                const double sync_draft_pass_ms = adapt_p1_n[sa] >= 1 ? adapt_p1_ms[sa] : std::max(0.5, adapt_td);
                bool stop_now = n_act == 0;
                if (!stop_now && params.p_min > 0.0f && (!any_above_pmin || (i > 0 && sum_p0 < params.p_min * n_act))) {
                    stop_now = true;
                }
                if (!stop_now && adapt_on && i > 0) {
                    const double verify_ms = sync_verify_delta(i);
                    if (sum_c < sum_R * verify_ms) {
                        stop_now = true;
                    }
                }
                if (stop_now) {
                    break;
                }

                bool stop_after = (i + 1 >= sync_n_max);
                if (!stop_after && adapt_on) {
                    const double next_total_ms = sync_verify_delta(i + 1) + sync_draft_pass_ms;
                    if (sum_c * 0.96 < sum_R * next_total_ms) {
                        stop_after = true;
                    }
                }

                for (const auto & it : items) {
                    const llama_seq_id seq_id = it.seq_id;
                    if (adapt_on) {
                        auto & a = adapt[seq_id];
                        a.c = it.c_next;
                        a.ch.push_back(it.q);
                    }
                    if (stat_f) {
                        stat_p[seq_id].push_back(it.cur_p->data[0].p);
                        stat_p[seq_id].push_back(it.cur_p->size > 1 ? it.cur_p->data[0].logit - it.cur_p->data[1].logit : 99.0f);
                    }

                    common_sampler_accept(smpls[seq_id].get(), it.id, true);

                    auto & dp = dparams.at(seq_id);
                    auto & result = *dp.result;
                    result.push_back(it.id);

                    if (dp.result_q) {
                        dp.result_q->emplace_back(it.cur_p->data, it.cur_p->data + it.cur_p->size);
                    }

                    if (stop_after) {
                        continue;
                    }

                    if (chain_heads) {
                        chain_h[seq_id].insert(chain_h[seq_id].end(), it.h_row, it.h_row + n_embd);

                        const int n_rows = (int) result.size() + 1;
                        for (int t = 0; t < n_rows; ++t) {
                            const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                            const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                            batch.set_embd(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                            i_last[seq_id] = idx;
                        }
                    } else if (is_mem_shared) {
                        const int32_t idx = batch.add(it.id, dp.pos0, seq_id, true);
                        batch.set_embd(idx, { it.h_row, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    } else {
                        const int32_t idx = batch.add(it.id, dp.pos0 + i + 1, seq_id, true);
                        batch.set_embd(idx, { it.h_row, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                }

                if (stop_after || batch.size() == 0) {
                    break;
                }

                ++i;
                continue;
            }

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // the server's warm-up: n_max drafts, no rule, no statistics
                const bool fixed = dparams.at(seq_id).fixed;

                // only collect very high-confidence draft tokens
                if (!fixed && cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                bool adapt_last = false;   // kept, but the next draft could not be: not computed
                if (adapt_on && !fixed) {
                    auto & a = adapt[seq_id];
                    const size_t j = dparams.at(seq_id).result->size();   // drafted so far
                    const float  q = mtp_chance(cur_p->data[0].p);
                    const double c = a.c * std::min(1.0, a.s*q);
                    const int    jj = std::min<int>((int) j, ADAPT_KMAX - 2);
                    const auto solo_ver_delta = [&](int k_from) -> double {
                        const int kf = std::min(k_from, ADAPT_KMAX - 1);
                        if (adapt_ver_n[1][kf] >= 2 && adapt_ver_n[1][kf + 1] >= 2) {
                            return std::max(0.1, adapt_ver_ms[1][kf + 1] - adapt_ver_ms[1][kf]);
                        }
                        return std::max(0.1, adapt_scale*(adapt_T[kf + 1] - adapt_T[kf]) + adapt_c*a.m - adapt_td);
                    };
                    const double solo_p1_ms = adapt_p1_n[1] >= 1 ? adapt_p1_ms[1] : adapt_td;
                    const double verify_ms = solo_ver_delta(jj);
                    if (j > 0 && c < a.R*verify_ms) {
                        drafting[seq_id] = false;
                        n_drafting--;

                        continue;
                    }
                    a.c = c;
                    a.ch.push_back(q);
                    const double next_cost = (adapt_ver_n[1][jj + 1] >= 2 && adapt_ver_n[1][jj + 2] >= 2)
                        ? std::max(0.1, adapt_ver_ms[1][jj + 2] - adapt_ver_ms[1][jj + 1]) + solo_p1_ms
                        : std::max(0.1, adapt_scale*(adapt_T[jj + 2] - adapt_T[jj + 1]) + adapt_c*a.m);
                    adapt_last = (int) j + 1 < params.n_max && c*std::min(1.0, a.s*0.96) < a.R*next_cost;
                }

                if (stat_f && !fixed) {
                    stat_p[seq_id].push_back(cur_p->data[0].p);
                    stat_p[seq_id].push_back(cur_p->size > 1 ? cur_p->data[0].logit - cur_p->data[1].logit : 99.0f);
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if (params.n_max <= (int) result.size() || adapt_last) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                        batch.set_embd(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    const int32_t idx = batch.add(id, dp.pos0, seq_id, true);
                    batch.set_embd(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                } else {
                    const int32_t idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    batch.set_embd(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }
        adapt_passes = n_passes;

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
            if (adapt_on && dp.result->empty()) {
                adapt[seq_id].ch.clear();
                adapt[seq_id].t_prev = 0;   // a step without drafts: the next one's clock starts again
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other_mtp) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (adapt_on) {
            auto & a = adapt[seq_id];
            const int k = (int) a.ch.size();
            if (is_other_mtp) {
                // another drafter's window was verified: not one of ours, its time neither
                a.ch.clear();
                a.t_prev = 0;
            } else if (k > 0) {
                double c = 1.0, e = 0.0;
                for (float q : a.ch) {
                    c *= q;
                    e += c;
                }
                const int64_t t_now = ggml_time_us();
                const double dt = a.t_prev > 0 ? (t_now - a.t_prev) / 1000.0 : 0.0;
                const bool first_in_step = adapt_step_recorded != adapt_step_seq;
                uint64_t cr = 0, ce = 0, cl = 0;
                const bool has_cpu = llama_moe_cpu_counts(&cr, &ce, &cl);
                double e_cpu = 0.0;
                double l = 0.0;
                if (first_in_step) {
                    adapt_step_recorded = adapt_step_seq;
                    e_cpu = has_cpu ? (double) (ce - adapt_ce) : 0.0;
                    l     = has_cpu ? (double) (cl - adapt_cl) : 0.0;
                    adapt_ce = ce;
                    adapt_cl = cl;
                    adapt_step_l_per = adapt_n_drafting > 0 ? l / (double) adapt_n_drafting : 0.0;
                } else {
                    l = adapt_step_l_per;
                }
                double w_tok = 0.0, w_ms = 0.0, w_l = 0.0, w_k = 0.0;   // this window's entry
                // a step's own duration only (the first of a request, or one after a step without drafts, spans more);
                // only update the shared single-stream RLS cost model when one sequence drafted
                if (dt > 0.0 && adapt_n_drafting <= 1) {
                    const int    kk   = std::min(k, ADAPT_KMAX);
                    const double x[2] = { adapt_T[kk], e_cpu };
                    const double pred = adapt_scale*x[0] + adapt_c*x[1];
                    const double obs  = std::min(1.5*pred, std::max(0.67*pred, dt));
                    // recursive least squares on (G[k], e) -> the step: the length's cost and the text's CPU work told
                    // apart by the experts counted, not by the lengths the rule chose (a cost per length learned from the
                    // steps it chose lost its order, 21 Nov.: T2 < T1 on a code rewrite)
                    const double lambda = 0.995;   // ~200 steps: a text of one length (the edit at 4) leaves s, c apart
                    const double Px[2]  = { adapt_P[0][0]*x[0] + adapt_P[0][1]*x[1], adapt_P[1][0]*x[0] + adapt_P[1][1]*x[1] };
                    const double den    = lambda + x[0]*Px[0] + x[1]*Px[1];
                    const double K[2]   = { Px[0]/den, Px[1]/den };
                    const double err    = obs - pred;
                    adapt_scale = std::min(4.0,   std::max(0.25, adapt_scale + K[0]*err));
                    adapt_c     = std::min(0.300, std::max(0.005, adapt_c + K[1]*err));
                    for (int i = 0; i < 2; ++i) {
                        for (int j = 0; j < 2; ++j) {
                            adapt_P[i][j] = (adapt_P[i][j] - K[i]*Px[j]) / lambda;
                        }
                    }
                    w_tok = n_accepted + 1; w_ms = obs;
                    if (has_cpu) {
                        w_l = l; w_k = k;   // the experts the k drafts brought first
                    }
                    if (stat_draft_us > 0) {
                        const double ver_obs = obs - stat_draft_us / 1000.0;
                        if (ver_obs > 0.5) {
                            if (adapt_ver_n[1][kk] == 0) {
                                adapt_ver_ms[1][kk] = ver_obs;
                            } else {
                                const double prev = adapt_ver_ms[1][kk];
                                const double cl_v = std::min(1.5 * prev, std::max(0.67 * prev, ver_obs));
                                adapt_ver_ms[1][kk] = prev + 0.15 * (cl_v - prev);
                            }
                            ++adapt_ver_n[1][kk];
                        }
                    }
                } else if (dt > 0.0) {
                    const int kk = std::min(k, ADAPT_KMAX);
                    const int sa = std::min(adapt_n_drafting, ADAPT_SMAX);
                    const double cap_ms = 4.0 * adapt_scale * adapt_T[kk];
                    const double dt_clamped = std::min(dt, cap_ms);
                    w_tok = n_accepted + 1;
                    w_ms  = dt_clamped;
                    if (has_cpu) {
                        w_l = adapt_step_l_per; w_k = k;
                    }
                    // Record empirical target decode time and marginal draft pass time once per concurrent step
                    if (first_in_step && dt < cap_ms && stat_draft_us > 0) {
                        const double draft_ms = stat_draft_us / 1000.0;
                        const double ver_obs  = dt - draft_ms;
                        if (ver_obs > 0.5) {
                            if (adapt_ver_n[sa][kk] == 0) {
                                adapt_ver_ms[sa][kk] = ver_obs;
                            } else {
                                const double prev = adapt_ver_ms[sa][kk];
                                const double cl_v = std::min(1.5 * prev, std::max(0.67 * prev, ver_obs));
                                adapt_ver_ms[sa][kk] = prev + 0.15 * (cl_v - prev);
                            }
                            ++adapt_ver_n[sa][kk];
                        }
                        if (adapt_passes >= 2 && adapt_p1_us > 0) {
                            const double p1_obs = (adapt_p1_us / 1000.0) / (double) (adapt_passes - 1);
                            if (p1_obs > 0.1) {
                                if (adapt_p1_n[sa] == 0) {
                                    adapt_p1_ms[sa] = p1_obs;
                                } else {
                                    const double prev = adapt_p1_ms[sa];
                                    const double cl_p = std::min(2.0 * prev, std::max(0.5 * prev, p1_obs));
                                    adapt_p1_ms[sa] = prev + 0.15 * (cl_p - prev);
                                }
                                ++adapt_p1_n[sa];
                            }
                        }
                    }
                }
                // the request's acceptance, rate and CPU experts per draft over its last ADAPT_WIN windows
                double * w = a.win[a.win_h];
                w[0] = n_accepted; w[1] = e; w[2] = w_tok; w[3] = w_ms; w[4] = w_l; w[5] = w_k;
                a.win_h = (a.win_h + 1) % ADAPT_WIN;
                a.win_n = std::min(a.win_n + 1, ADAPT_WIN);
                double sum[6] = {};
                for (int i = 0; i < a.win_n; ++i) {
                    for (int f = 0; f < 6; ++f) {
                        sum[f] += a.win[i][f];
                    }
                }
                a.obs = sum[0]; a.exp = sum[1]; a.tok = sum[2]; a.ms = sum[3];
                if (sum[5] > 0.0) {
                    a.m = sum[4] / sum[5];
                }
                if (first_in_step && adapt_n_drafting <= 1 && stat_draft_us > 0 && adapt_passes > 0) {
                    const double td = stat_draft_us / 1000.0 / adapt_passes;
                    adapt_td += 0.2*(std::min(3.0*adapt_td, td) - adapt_td);
                }
                // DIAGNOSTIC LLAMA_MTP_ADAPT_LOG=1: the learned costs, the rate and the scale every 100 steps
                static const bool alog = getenv("LLAMA_MTP_ADAPT_LOG") && atoi(getenv("LLAMA_MTP_ADAPT_LOG")) != 0;
                static int alog_n = 0;
                if (alog && ++alog_n % 100 == 0) {
                    LOG_INF("adapt %d: s %.3f c %.1f us m %.1f td %.2f | dT %.2f %.2f %.2f %.2f | R %.4f obs/exp %.3f\n", alog_n,
                            adapt_scale, 1000*adapt_c, a.m, adapt_td,
                            adapt_scale*(adapt_T[1] - adapt_T[0]) + adapt_c*a.m - adapt_td,
                            adapt_scale*(adapt_T[2] - adapt_T[1]) + adapt_c*a.m - adapt_td,
                            adapt_scale*(adapt_T[3] - adapt_T[2]) + adapt_c*a.m - adapt_td,
                            adapt_scale*(adapt_T[4] - adapt_T[3]) + adapt_c*a.m - adapt_td,
                            a.ms > 0 ? a.tok/a.ms : 0.0, a.exp > 0 ? a.obs/a.exp : 0.0);
                }
                a.t_prev = t_now;
                a.ch.clear();
            } else {
                a.t_prev = 0;
            }
        }
        if (stat_f && !stat_p[seq_id].empty()) {
            // the step's duration (from the previous verified draft; the first of a request is meaningless)
            const int64_t t_now = ggml_time_us();
            fprintf(stat_f, "%d %d %.3f", (int) stat_p[seq_id].size()/2, (int) n_accepted, (t_now - stat_t) / 1000.0);
            fprintf(stat_f, " d%.3f t%.3f", stat_draft_us / 1000.0, t_now / 1000.0);
            // the step's hosted MoE work on the CPU (drafts and verification): distinct experts per block, rows
            uint64_t cr = 0, ce = 0, cl = 0;
            if (llama_moe_cpu_counts(&cr, &ce, &cl)) {
                fprintf(stat_f, " e%llu r%llu l%llu", (unsigned long long) (ce - stat_cpu_experts),
                        (unsigned long long) (cr - stat_cpu_rows), (unsigned long long) (cl - stat_cpu_later));
                stat_cpu_rows = cr; stat_cpu_experts = ce; stat_cpu_later = cl;
            }
            stat_t = t_now;
            for (float v : stat_p[seq_id]) {
                fprintf(stat_f, " %.4f", v);
            }
            fputc('\n', stat_f);
            fflush(stat_f);
            stat_p[seq_id].clear();
        }
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);

        // the deferred rows of the rejected draft tokens (the last rows of the verification) are never decoded
        const size_t n_keep = defer_tok[seq_id].size() - std::min<size_t>(defer_tok[seq_id].size(), n_rows - 1 - i_h);
        defer_tok[seq_id].resize(n_keep);
        defer_pos[seq_id].resize(n_keep);
        defer_h[seq_id].resize(n_keep * n_embd);
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    bool reads_prompt() const override { return true; }

    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    bool reads_prompt() const override { return true; }

    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    bool reads_prompt() const override { return true; }

    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    bool reads_prompt() const override { return true; }

    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        sinfos[seq_id].cache_size = 0;
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();
        }

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// WP 2.1: Online-calibrated adaptive suffix n-gram drafter.
// Indexes 3-grams via per-sequence singly-linked occurrence chains (walk <= 24, backward match <= 40),
// tracks per-length-class acceptance rate via shadow EMA on every step (even when not chosen),
// and preempts slower neural drafters only when calibrated acceptance exceeds LLAMA_SPEC_NGRAM_THRESH.
struct common_speculative_impl_ngram_adaptive : public common_speculative_impl {
    struct seq_state {
        std::vector<llama_token>        hist;
        std::unordered_map<uint64_t, int32_t> head;
        std::vector<int32_t>            prev;
        bool                            pending_shadow = false;
        int                             pending_cls    = -1;
        size_t                          pending_base   = 0;
        std::vector<llama_token>        pending_pred;
        bool                            last_emitted   = false;
    };

    const llama_vocab * vocab = nullptr;
    std::vector<seq_state> seqs;
    float rate[4] = { 0.35f, 0.50f, 0.70f, 0.85f };
    float thresh  = 0.40f;
    bool  hybrid  = false;

    static uint64_t hash3(llama_token a, llama_token b, llama_token c) {
        uint64_t h = (uint64_t) (uint32_t) a * 0x9e3779b97f4a7c15ull;
        h ^= (uint64_t) (uint32_t) b * 0xbf58476d1ce4e5b9ull;
        h = (h ^ (h >> 30)) * 0x94d049bb133111ebull;
        h ^= (uint64_t) (uint32_t) c * 0x9e3779b97f4a7c15ull;
        return h ^ (h >> 31);
    }

    static int class_of_len(int match_len) {
        if (match_len <= 4)  return 0;
        if (match_len <= 8)  return 1;
        if (match_len <= 20) return 2;
        return 3;
    }

    static bool is_stop_token(const llama_vocab * v, llama_token tok) {
        return v != nullptr && (llama_vocab_is_eog(v, tok) || llama_vocab_is_control(v, tok));
    }

    void reset_seq(seq_state & s) {
        s.hist.clear();
        s.head.clear();
        s.prev.clear();
        s.pending_shadow = false;
        s.pending_cls    = -1;
        s.pending_base   = 0;
        s.pending_pred.clear();
        s.last_emitted   = false;
    }

    void index_upto(seq_state & s, size_t old_n) {
        const size_t n = s.hist.size();
        s.prev.resize(n, -1);
        const size_t start = std::max<size_t>(2, old_n);
        for (size_t i = start; i < n; ++i) {
            const uint64_t key = hash3(s.hist[i - 2], s.hist[i - 1], s.hist[i]);
            auto it = s.head.find(key);
            s.prev[i] = (it != s.head.end()) ? it->second : -1;
            s.head[key] = (int32_t) i;
        }
    }

    void sync_hist(seq_state & s, const llama_tokens & prompt) {
        const size_t pn = prompt.size();
        bool need_reset = pn < s.hist.size();
        if (!need_reset && !s.hist.empty()) {
            const size_t chk0 = 0;
            const size_t chk1 = s.hist.size() - 1;
            if (prompt[chk0] != s.hist[chk0] || prompt[chk1] != s.hist[chk1]) {
                need_reset = true;
            }
        }
        if (need_reset) {
            reset_seq(s);
        }
        const size_t old_n = s.hist.size();
        if (pn > old_n) {
            s.hist.insert(s.hist.end(), prompt.begin() + old_n, prompt.end());
            index_upto(s, old_n);
        }
    }

    void update_shadow(seq_state & s, const llama_tokens & prompt, llama_token id_last) {
        if (!s.pending_shadow || s.pending_cls < 0 || s.pending_cls >= 4 || s.pending_pred.empty()) {
            s.pending_shadow = false;
            return;
        }
        const size_t total_len = prompt.size() + 1;
        if (total_len <= s.pending_base) {
            s.pending_shadow = false;
            return;
        }
        const size_t avail = std::min(s.pending_pred.size(), total_len - s.pending_base);
        constexpr float alpha = 0.06f;
        for (size_t k = 0; k < avail; ++k) {
            const size_t idx = s.pending_base + k;
            const llama_token actual = (idx < prompt.size()) ? prompt[idx] : id_last;
            const bool matched = (actual == s.pending_pred[k]);
            rate[s.pending_cls] = (1.0f - alpha) * rate[s.pending_cls] + alpha * (matched ? 1.0f : 0.0f);
            if (!matched) {
                break;
            }
        }
        s.pending_shadow = false;
        s.pending_pred.clear();
    }

    common_speculative_impl_ngram_adaptive(const common_params_speculative & params, uint32_t n_seq, bool is_hybrid, int32_t max_len)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_ADAPTIVE, n_seq, max_len > 0 ? max_len : 16)
        , seqs(n_seq)
        , hybrid(is_hybrid)
    {
        if (params.draft.ctx_tgt != nullptr) {
            vocab = llama_model_get_vocab(llama_get_model(params.draft.ctx_tgt));
        }
        const char * env_t = getenv("LLAMA_SPEC_NGRAM_THRESH");
        if (env_t && *env_t) {
            thresh = std::min(0.99f, std::max(0.05f, (float) atof(env_t)));
        } else {
            thresh = is_hybrid ? 0.80f : 0.40f;
        }
    }

    bool process_early() const override { return true; }
    bool reads_prompt()  const override { return true; }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        auto & s = seqs[seq_id];
        reset_seq(s);
        if (!prompt.empty()) {
            s.hist = prompt;
            index_upto(s, 0);
        }
    }

    bool process(const common_batch & /*batch*/) override {
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting || !dp.prompt || !dp.result) {
                continue;
            }
            auto & s = seqs[seq_id];
            const auto & prompt = *dp.prompt;
            update_shadow(s, prompt, dp.id_last);
            sync_hist(s, prompt);
            s.last_emitted = false;

            const size_t n = s.hist.size();
            if (n < 3) {
                continue;
            }
            const llama_token t0 = s.hist[n - 2];
            const llama_token t1 = s.hist[n - 1];
            const llama_token t2 = dp.id_last;
            const uint64_t key = hash3(t0, t1, t2);
            auto it = s.head.find(key);
            if (it == s.head.end()) {
                continue;
            }

            int32_t best_occ = -1;
            int     best_len = 0;
            int     walks    = 0;
            for (int32_t occ = it->second; occ >= 2 && walks < 24; occ = s.prev[occ], ++walks) {
                // Need at least 1 continuation token after occ within s.hist
                if ((size_t) (occ + 1) >= n) {
                    continue;
                }
                if (s.hist[occ] != t2 || s.hist[occ - 1] != t1 || s.hist[occ - 2] != t0) {
                    continue;
                }
                int mlen = 3;
                const int max_ext = std::min<int>(40, (int) std::min<size_t>((size_t) occ, n));
                while (mlen < max_ext && s.hist[occ - mlen] == s.hist[n - mlen]) {
                    ++mlen;
                }
                if (mlen > best_len) {
                    best_len = mlen;
                    best_occ = occ;
                    if (best_len >= 40) {
                        break;
                    }
                }
            }
            if (best_occ < 0 || best_len < 3) {
                continue;
            }

            const int cls = class_of_len(best_len);
            const float p = rate[cls];
            const int32_t cap = std::min<int32_t>(this->n_max, dp.n_max > 0 ? dp.n_max : this->n_max);

            // Always capture shadow continuation (up to 8 tokens) so online EMA calibrates even when not preempting
            s.pending_pred.clear();
            const size_t max_shadow = std::min<size_t>((size_t) std::max<int32_t>(cap, 8), n - (size_t) (best_occ + 1));
            for (size_t k = 0; k < max_shadow; ++k) {
                const llama_token cand = s.hist[(size_t) best_occ + 1 + k];
                if (is_stop_token(vocab, cand)) {
                    break;
                }
                s.pending_pred.push_back(cand);
            }
            if (s.pending_pred.empty()) {
                continue;
            }
            s.pending_shadow = true;
            s.pending_cls    = cls;
            s.pending_base   = n + 1; // next token index after [prompt..., id_last]

            if (p < thresh) {
                continue;
            }

            // Dynamic draft length: continue while rate[cls]^k > 0.35
            float prob_pow = p;
            int k_emit = 0;
            const int k_lim = std::min<int>(cap, (int) s.pending_pred.size());
            while (k_emit < k_lim && (k_emit == 0 || prob_pow > 0.35f)) {
                dp.result->push_back(s.pending_pred[k_emit]);
                ++k_emit;
                prob_pow *= p;
            }
            s.last_emitted = !dp.result->empty();
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // Shadow EMA updates cleanly on the next draft() when exact committed tokens arrive in prompt/id_last.
    }
};

static bool common_speculative_is_neural(common_speculative_type t) {
    switch (t) {
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE2:
            return true;
        default:
            return false;
    }
}

struct common_speculative_rest_state {
    double  ema_spec_tok     = 0.0;
    double  ema_spec_ms      = 0.0;
    double  ema_base_ms      = 0.0;
    int64_t t_last_accept_us = 0;
    int     rest_tokens      = 0;
    int     spec_steps       = 0;
    int     base_steps       = 0;
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;

    // WP 2.1 wall-clock auto-backoff controller (LLAMA_SPEC_ADAPT_REST=1, default 0)
    bool adapt_rest = false;
    std::vector<common_speculative_rest_state> rest;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    uint16_t n_draft = 8; // TODO get from config?

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:          return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:  return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:  return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:     return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:  return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:  return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE2: return "draft-dspine2";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:  return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:   return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:      return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:    return "ngram-cache";
        case COMMON_SPECULATIVE_TYPE_NGRAM_ADAPTIVE: return "ngram-adaptive";
        default:                                     return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch == "dspine2") {
        SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", "draft-dspine2");
        return { COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE2 };
    }
    if (arch != "dflash") {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // the Markov head distinguishes draft-dspark from draft-dflash
    const auto type = gguf_find_tensor(gguf_ctx.get(), "markov_w1.weight") >= 0
                    ? COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK
                    : COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE2:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_ADAPTIVE:
                n_max = std::max(n_max, spec->draft.n_max > 0 ? spec->draft.n_max : (int32_t) 16);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        if (params_spec.n_ubatch > 0) {
            result.n_ubatch          = params_spec.n_ubatch;
        }
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.defer_reserve = false;
    // one MoE cache per device: a draft session would size itself on the free memory first
    // (the target reserve is deferred) and leave the target's cache nothing
    result.moe_cache.mode          = COMMON_MOE_CACHE_MODE_OFF;
    result.moe_cache.mode_explicit = true; // otherwise left to the provider, which would give the draft a session too
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH || t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    std::vector<llama_sampler *> samplers; // the MTP draft's backend samplers at creation, freed after the context
    llama_context_ptr context;
    bool              native_engine = false;

    ~impl() {
        context.reset();
        for (auto * s : samplers) {
            llama_sampler_free(s);
        }
    }
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    // the draft context holds as many tokens per sequence as the target context, and takes its batches whole
    // (process() replays each target batch): the target's batch may exceed -b (pipeline stages raise it to the context)
    cparams.n_ctx   = llama_n_ctx(ctx_tgt);
    cparams.n_batch = std::max(cparams.n_batch, llama_n_batch(ctx_tgt));

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    // the MTP draft samples on the backend with a top-k chain per sequence (common_speculative_impl_draft_mtp): the
    // context is created with chains of that shape, so its first reservations already include the sampling graph.
    // Attached only later, they made the context reserve again with a compute buffer a few KiB larger: freed and
    // allocated again (694 MiB at 256k) after the expert cache was sized, a step above the VRAM peak.
    const bool tp_draft_split = spec_mtp && has_draft && llama_tp_draft_on();
    std::vector<llama_sampler_seq_config> sampler_configs;
    if (spec_mtp && params.speculative.draft.backend_sampling && !tp_draft_split) {
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) cparams.n_seq_max; ++seq_id) {
            llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));
            pimpl->samplers.push_back(chain);
            sampler_configs.push_back({ seq_id, chain });
        }
        cparams.samplers   = sampler_configs.data();
        cparams.n_samplers = sampler_configs.size();
    }

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'%s\n", __func__, model_path.c_str(),
                tp_draft_split ? " (LLAMA_TP_DRAFT=1: 2-GPU TP split)" : "");
        if (tp_draft_split) {
            mparams.tp_rank   = 0;
            mparams.tp_nranks = 2;
            llama_tp_set_draft_model_path(model_path.c_str());
            llama_tp_set_draft_buft_overrides(mparams.tensor_buft_overrides);
        }

        const bool spec_dspine2 = std::find(params.speculative.types.begin(),
                                            params.speculative.types.end(),
                                            COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE2) != params.speculative.types.end();
        if (spec_dspine2) {
            if (cparams.n_seq_max > 1) {
                LOG_WRN("%s: native DSpine2 drafter currently supports single-slot (--parallel 1) only; skipping for --parallel %u\n",
                        __func__, cparams.n_seq_max);
                return;
            }
            g_ds2_pre = ds2_native_create_gguf(model_path, model_tgt);
            g_ds2_pre_src = model_path;
            pimpl->native_engine = (g_ds2_pre != nullptr);
            if (!pimpl->native_engine) {
                LOG_ERR("%s: failed to initialize native DSpine2 drafter '%s'\n", __func__, model_path.c_str());
            }
            return;
        }

        const bool spec_dflash = std::any_of(params.speculative.types.begin(),
                                             params.speculative.types.end(),
                                             [](common_speculative_type t) {
                                                 return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
                                                        t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
                                             });

        // Read optional --spec-draft-vocab list once so both native GPU DFlash2 and ggml/MTP paths can use it
        std::vector<int32_t> cli_vocab;
        if ((spec_mtp || spec_dflash) && !params.speculative.draft.vocab_path.empty()) {
            const std::string & vpath = params.speculative.draft.vocab_path;
            std::ifstream vf(vpath, std::ios::binary);
            if (vf) {
                vf.seekg(0, std::ios::end);
                cli_vocab.resize((size_t) vf.tellg() / sizeof(int32_t));
                vf.seekg(0);
                vf.read((char *) cli_vocab.data(), (std::streamsize) (cli_vocab.size() * sizeof(int32_t)));
            }
            if (!vf || cli_vocab.empty()) {
                LOG_ERR("%s: cannot read the draft vocabulary '%s'\n", __func__, vpath.c_str());
                return;
            }
        } else if (!params.speculative.draft.vocab_path.empty()) {
            LOG_WRN("%s: --spec-draft-vocab applies to MTP / DFlash drafts only: ignored\n", __func__);
        }

        // For DFlash2 with native GPU drafter (not in LLAMA_DFLASH_CMP side-by-side mode), load the draft GGUF on CPU
        // first so we avoid duplicating 450-1200 MiB of weights/KV/compute buffers on GPU alongside dflash2.cu.
        const bool df2_cmp        = getenv("LLAMA_DFLASH_CMP") && atoi(getenv("LLAMA_DFLASH_CMP")) != 0;
        const char * df2_pack     = (cparams.n_seq_max == 1) ? df2_pack_env() : nullptr;
        const bool want_df2_nat   = spec_dflash && cparams.n_seq_max >= 1 && cparams.n_seq_max <= 32 && !g_df2_pre &&
                                    (df2_pack != nullptr || df2_native_env_on() || df2_dspine_native_env_on());
        bool nat_active           = false;

        llama_model * model_dft = nullptr;
        int32_t evict_th_init = params.spec_prefill_evict_tokens;
        if (const char * ev_env = getenv("LLAMA_DFLASH_PREFILL_EVICT_TOKENS"); ev_env && ev_env[0]) {
            evict_th_init = std::max(0, atoi(ev_env));
        }
        if (want_df2_nat && !df2_cmp) {
            auto mparams_cpu = mparams;
            mparams_cpu.n_gpu_layers = 0;
            model_dft = llama_model_load_from_file(model_path.c_str(), mparams_cpu);
            if (model_dft == NULL) {
                LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
                return;
            }
            const bool is_ds = llama_model_is_dspine(model_dft);
            const bool allow_nat = is_ds ? df2_dspine_native_env_on() : (df2_pack != nullptr || df2_native_env_on());
            if (allow_nat && llama_model_dflash_selector_top_k(model_dft) > 0) {
                if (evict_th_init > 0 && df2_native_can_create(model_tgt, model_dft)) {
                    // Phase 2B: defer GPU init until after ctx_tgt sizes moe-cache so zero startup VRAM is
                    // committed in PAL/ROCr allocator caches outside moe-cache.
                    g_df2_defer_evict   = true;
                    g_df2_defer_n_slots = (int32_t) cparams.n_seq_max;
                    g_df2_defer_vocab   = cli_vocab;
                    g_df2_defer_pack    = (df2_pack && !is_ds) ? df2_pack : "";
                    g_df2_defer_src     = !g_df2_defer_pack.empty() ? g_df2_defer_pack : model_path;
                    nat_active          = true;
                } else {
                    if (df2_pack && !is_ds) {
                        g_df2_pre     = df2_native_create(df2_pack, model_tgt, model_dft, g_df2_pre_gpu_embd);
                        g_df2_pre_src = df2_pack;
                    } else {
                        g_df2_pre     = df2_native_create_from_model(model_tgt, model_dft, cli_vocab, g_df2_pre_gpu_embd, (int32_t) cparams.n_seq_max);
                        g_df2_pre_src = model_path;
                    }
                    nat_active = (g_df2_pre != nullptr);
                }
            }
            if (!nat_active) {
                // Not a compatible DFlash2 model (e.g. DFlash1/DSpark) or native init declined: reload with requested -ngld
                llama_model_free(model_dft);
                model_dft = nullptr;
            }
        }

        if (!model_dft) {
            model_dft = llama_model_load_from_file(model_path.c_str(), mparams);
            if (model_dft == NULL) {
                LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
                return;
            }
        }

        pimpl->model.reset(model_dft);

        if (!nat_active && (spec_mtp || spec_dflash) && !cli_vocab.empty()) {
            if (!llama_model_cut_mtp_head(model_dft, model_tgt, cli_vocab.data(), cli_vocab.size())) {
                LOG_ERR("%s: cannot cut the draft head to '%s'\n", __func__, params.speculative.draft.vocab_path.c_str());
                return;
            }
            LOG_INF("%s: %s draft vocabulary '%s': %zu tokens\n", __func__,
                    spec_mtp ? "MTP" : "DFlash", params.speculative.draft.vocab_path.c_str(), cli_vocab.size());
        } else if (nat_active && !cli_vocab.empty()) {
            LOG_INF("%s: DFlash2 native GPU draft vocabulary '%s': %zu tokens\n", __func__,
                    params.speculative.draft.vocab_path.c_str(), cli_vocab.size());
        }

        if (spec_mtp && !llama_model_share_mtp_io(model_dft, model_tgt)) {
            LOG_ERR("%s: the MTP draft model '%s' lacks tensors the target cannot provide\n", __func__, model_path.c_str());
            return;
        }

        if (want_df2_nat && df2_cmp && !g_df2_pre && llama_model_dflash_selector_top_k(model_dft) > 0) {
            const bool is_ds = llama_model_is_dspine(model_dft);
            const bool allow_nat = is_ds ? df2_dspine_native_env_on() : (df2_pack != nullptr || df2_native_env_on());
            if (allow_nat) {
                if (df2_pack && !is_ds) {
                    g_df2_pre     = df2_native_create(df2_pack, model_tgt, model_dft, g_df2_pre_gpu_embd);
                    g_df2_pre_src = df2_pack;
                } else {
                    g_df2_pre     = df2_native_create_from_model(model_tgt, model_dft, cli_vocab, g_df2_pre_gpu_embd, (int32_t) cparams.n_seq_max);
                    g_df2_pre_src = model_path;
                }
            }
        }

        auto cparams_dft = cparams;
        cparams_dft.kv_host_sparse = false;
        if (nat_active) {
            // Phase 2B: when prefill eviction is requested, shadow tiled weights in host RAM and free initial
            // cudaMalloc BEFORE ctx_tgt's deferred reserve sizes moe-cache so moe-cache gets the full slab VRAM.
            int32_t evict_th = params.spec_prefill_evict_tokens;
            if (const char * ev_env = getenv("LLAMA_DFLASH_PREFILL_EVICT_TOKENS"); ev_env && ev_env[0]) {
                evict_th = std::max(0, atoi(ev_env));
            }
            if (evict_th > 0 && g_df2_pre) {
                auto prep_fn = (bool (*)(void *)) df2_proc("ggml_backend_cuda_dflash2_prepare_evict");
                if (prep_fn && !prep_fn(g_df2_pre)) {
                    LOG_WRN("%s: dflash2 prepare_evict failed; drafter will stay statically resident in VRAM\n", __func__);
                }
            }
            // Native GPU DFlash2 owns its own KV ring & compute scratch; keep ctx_dft as a tiny deferred CPU stub (0 MiB VRAM)
            cparams_dft.n_ctx           = 64;
            cparams_dft.n_batch         = 64;
            cparams_dft.n_ubatch        = 64;
            cparams_dft.offload_kqv     = false;
            cparams_dft.op_offload      = false;
            cparams_dft.defer_reserve   = true;
            cparams_dft.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            cparams_dft.type_k          = GGML_TYPE_F16;
            cparams_dft.type_v          = GGML_TYPE_F16;
        }

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams_dft);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create draft context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

bool common_speculative_init_result::has_native_engine() const {
    return pimpl->native_engine;
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 13);

        // WP 2.1 (LLAMA_SPEC_NGRAM_HYBRID=1, default 0): auto-attach adaptive suffix n-gram drafter
        // ahead of any configured neural drafter when no explicit n-gram drafter is already enabled.
        static const bool ngram_hybrid_env = getenv("LLAMA_SPEC_NGRAM_HYBRID") && atoi(getenv("LLAMA_SPEC_NGRAM_HYBRID")) != 0;
        const bool has_explicit_ngram = (enabled_configs & (
            (1u << COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE)   |
            (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K)    |
            (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V)  |
            (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MOD)      |
            (1u << COMMON_SPECULATIVE_TYPE_NGRAM_CACHE)    |
            (1u << COMMON_SPECULATIVE_TYPE_NGRAM_ADAPTIVE))) != 0;
        const bool has_neural_avail =
            ((enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE)) != 0) ||
            ((enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3)) != 0 && params.draft.ctx_dft != nullptr) ||
            ((enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_MTP))    != 0 && params.draft.ctx_dft != nullptr) ||
            ((enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)) != 0 && params.draft.ctx_dft != nullptr) ||
            ((enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)) != 0 && params.draft.ctx_dft != nullptr) ||
            ((enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE2)) != 0 && g_ds2_pre != nullptr);
        if (ngram_hybrid_env && has_neural_avail && !has_explicit_ngram) {
            enabled_configs |= (1u << COMMON_SPECULATIVE_TYPE_NGRAM_ADAPTIVE);
        }

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_ADAPTIVE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,    params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK, params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE2, g_ds2_pre != nullptr);
    }

    bool has_neural_in_configs = false;
    for (const auto & c : configs) {
        if (common_speculative_is_neural(c.type)) {
            has_neural_in_configs = true;
            break;
        }
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(
                        config.params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE2: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dspine2>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_ADAPTIVE: {
                const int32_t lim = has_neural_in_configs && config.params.draft.n_max > 0
                    ? config.params.draft.n_max
                    : (config.params.draft.n_max > 0 ? config.params.draft.n_max : 16);
                auto na = std::make_unique<common_speculative_impl_ngram_adaptive>(config.params, n_seq, has_neural_in_configs, lim);
                SPC_INF("WP 2.1 ngram-adaptive enabled (hybrid=%d, thresh=%.2f, n_max=%d)\n",
                        (int) has_neural_in_configs, (double) na->thresh, (int) na->n_max);
                impls.push_back(std::move(na));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    static const bool adapt_rest_env = getenv("LLAMA_SPEC_ADAPT_REST") && atoi(getenv("LLAMA_SPEC_ADAPT_REST")) != 0;
    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
        /* .adapt_rest  = */ adapt_rest_env && has_neural_in_configs,
        /* .rest        = */ std::vector<common_speculative_rest_state>(n_seq),
    });

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
    if (seq_id >= 0 && (size_t) seq_id < spec->rest.size()) {
        spec->rest[seq_id] = {};
    }
}

bool common_speculative_reads_prompt(common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }
    for (auto & impl : spec->impls) {
        if (impl->reads_prompt()) {
            return true;
        }
    }
    return false;
}

bool common_speculative_process_early(common_speculative * spec) {
    if (spec == nullptr || spec->impls.empty()) {
        return false;
    }
    for (auto & impl : spec->impls) {
        if (!impl->process_early()) {
            return false;
        }
    }
    return true;
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

void common_speculative_set_prompt_rem(common_speculative * spec, int32_t rem_after_batch) {
    if (spec == nullptr) {
        return;
    }
    for (auto & impl : spec->impls) {
        impl->set_prompt_rem(rem_after_batch);
    }
}

int32_t common_speculative_tail_window(const common_speculative * spec) {
    if (spec == nullptr) {
        return 0;
    }
    int32_t win = 0;
    for (const auto & impl : spec->impls) {
        win = std::max(win, impl->get_tail_window());
    }
    return win;
}

void common_speculative_set_taps_enabled(common_speculative * spec, bool enabled) {
    if (spec == nullptr) {
        return;
    }
    for (auto & impl : spec->impls) {
        impl->set_taps_enabled(enabled);
    }
}

bool common_speculative_bind_moe_cache(common_speculative * spec, llama_context * ctx_tgt) {
    if (spec == nullptr) {
        return false;
    }
    bool ok = false;
    for (auto & impl : spec->impls) {
        ok |= impl->bind_moe_cache(ctx_tgt);
    }
    return ok;
}

bool common_speculative_evict_vram(common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }
    bool evicted = false;
    for (auto & impl : spec->impls) {
        evicted |= impl->evict_vram();
    }
    return evicted;
}

bool common_speculative_restore_vram(common_speculative * spec) {
    if (spec == nullptr) {
        return true;
    }
    bool ok = true;
    for (auto & impl : spec->impls) {
        ok &= impl->restore_vram();
    }
    return ok;
}

bool common_speculative_is_vram_evicted(const common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }
    for (const auto & impl : spec->impls) {
        if (impl->is_vram_evicted()) {
            return true;
        }
    }
    return false;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    // Reset impl_last for sequences attempting a new draft so resting / non-drafting steps are distinguished cleanly.
    std::vector<bool> want_draft(dparams.size(), false);
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        if (dparams[seq_id].drafting) {
            want_draft[seq_id] = true;
            spec->impl_last[seq_id] = nullptr;
        }
    }

    for (auto & impl : spec->impls) {
        // WP 2.1 wall-clock auto-backoff: temporarily skip neural drafters for resting sequences
        // while still allowing free n-gram suffix copies to run.
        const bool is_neural = common_speculative_is_neural(impl->type);
        std::vector<bool> held_rest;
        bool any_active_for_impl = false;
        if (spec->adapt_rest && is_neural) {
            held_rest.assign(dparams.size(), false);
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
                if (dparams[seq_id].drafting && spec->rest[seq_id].rest_tokens > 0) {
                    held_rest[seq_id] = true;
                    dparams[seq_id].drafting = false;
                }
                if (dparams[seq_id].drafting) {
                    any_active_for_impl = true;
                }
            }
        } else {
            for (const auto & dp : dparams) {
                if (dp.drafting) {
                    any_active_for_impl = true;
                    break;
                }
            }
        }

        if (any_active_for_impl) {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        if (!held_rest.empty()) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
                if (held_rest[seq_id]) {
                    dparams[seq_id].drafting = true;
                }
            }
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                        result.resize(dp.n_max);

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q && !dp.result_q->empty()) {
                            dp.result_q->resize(dp.n_max);
                        }
                    }
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // Notify any stateful neural drafter whose draft() was skipped (preempted by n-gram or resting)
    // so pending target verification tap rows are committed before the next target decode.
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        if (!want_draft[seq_id]) {
            continue;
        }
        for (auto & impl : spec->impls) {
            if (spec->impl_last[seq_id] != impl.get()) {
                impl->on_draft_skipped(seq_id);
            }
        }
    }

    // these sequences failed to generate a draft (or rested with no n-gram hit)
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
            if (spec->adapt_rest && spec->rest[seq_id].rest_tokens > 0) {
                const int64_t now_us = ggml_time_us();
                auto & rs = spec->rest[seq_id];
                if (rs.t_last_accept_us > 0) {
                    const double dt_ms = (double) (now_us - rs.t_last_accept_us) / 1000.0;
                    if (dt_ms >= 0.5 && dt_ms <= 5000.0) {
                        rs.ema_base_ms = rs.base_steps == 0 ? dt_ms : (0.85 * rs.ema_base_ms + 0.15 * dt_ms);
                        rs.base_steps++;
                    }
                }
                rs.t_last_accept_us = now_us;
                rs.rest_tokens = std::max(0, rs.rest_tokens - 1);
            }
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }

    // WP 2.1 wall-clock auto-backoff accounting
    if (spec->adapt_rest && seq_id >= 0 && (size_t) seq_id < spec->rest.size()) {
        auto & rs = spec->rest[seq_id];
        const int64_t now_us = ggml_time_us();
        const double tok_step = (double) n_accepted + 1.0;
        if (rs.t_last_accept_us > 0) {
            const double dt_ms = (double) (now_us - rs.t_last_accept_us) / 1000.0;
            if (dt_ms >= 0.5 && dt_ms <= 5000.0) {
                if (common_speculative_is_neural(impl->type)) {
                    rs.ema_spec_tok = rs.spec_steps == 0 ? tok_step : (0.90 * rs.ema_spec_tok + 0.10 * tok_step);
                    rs.ema_spec_ms  = rs.spec_steps == 0 ? dt_ms    : (0.90 * rs.ema_spec_ms  + 0.10 * dt_ms);
                    rs.spec_steps++;
                    if (rs.spec_steps >= 16) {
                        if (rs.base_steps == 0 && rs.ema_spec_tok < 1.35) {
                            // Short 4-token baseline probe to measure unspeculated ms/tok before deciding to rest
                            rs.rest_tokens = 4;
                        } else if (rs.base_steps > 0 && rs.ema_base_ms > 0.0) {
                            const double spec_ms_per_tok = rs.ema_spec_ms / std::max(1.0, rs.ema_spec_tok);
                            if (spec_ms_per_tok > 1.02 * rs.ema_base_ms) {
                                rs.rest_tokens = 60;
                                rs.spec_steps  = 0;
                            }
                        }
                    }
                } else if (rs.rest_tokens > 0) {
                    rs.rest_tokens = std::max(0, rs.rest_tokens - (int) tok_step);
                }
            }
        }
        rs.t_last_accept_us = now_us;
    }
}

void common_speculative_accept_tree(common_speculative * spec, llama_seq_id seq_id, const std::vector<int32_t> & accepted_rows) {
    common_speculative_impl * impl = spec->impl_last[seq_id];
    const uint16_t n_accepted = accepted_rows.size() > 1 ? (uint16_t) (accepted_rows.size() - 1) : 0;

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept_tree(seq_id, accepted_rows, false);
        impl->n_call_accept++;
    }

    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept_tree(seq_id, accepted_rows, true);
        }
    }

    if (spec->adapt_rest && seq_id >= 0 && (size_t) seq_id < spec->rest.size()) {
        auto & rs = spec->rest[seq_id];
        rs.t_last_accept_us = ggml_time_us();
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }
}
