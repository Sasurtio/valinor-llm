#pragma once

// tensor-parallel decode (plan T2): post-load slicing of the rank-local weight families
// for qwen4exp (TP-DESIGN.md). The pack loads unmodified; this runs after load_all_data.

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

struct ggml_context;
struct ggml_backend_buffer;
struct llama_model_base;
struct llama_model_loader;

// slices the loaded tensors down to `rank` of `nranks` (pointer surgery for contiguous
// row slices, gather into a private buffer for multi-segment and column families) and
// then localizes the model hparams. call right after load_all_data, before ctx creation
bool llama_tp_post_load(llama_model_base & model, llama_model_loader & ml,
                        int rank, int nranks, std::string & err);
// zero-bloat load-time TP for dense architectures (e.g. muse-glimmer): shrinks sliced tensor
// shapes BEFORE backend buffer allocation so peak VRAM stays at 1.0x sliced size (allows Q8_0 /
// Q6_K / Q5_K_XL on 2x 20 GiB cards without OOMing during full-model staging).
bool llama_tp_pre_alloc(llama_model_base & model, llama_model_loader & ml,
                        int rank, int nranks, bool & did_pre_slice, std::string & err);
// streams only this rank's sliced rows/cols straight from GGUF files into the pre-allocated
// buffers and localizes model hparams.
bool llama_tp_load_sliced_data(llama_model_base & model, llama_model_loader & ml,
                               const std::vector<std::pair<ggml_context *, std::vector<ggml_backend_buffer *>>> & ctx_bufs,
                               int rank, int nranks,
                               bool (*progress_callback)(float progress, void * user_data),
                               void * progress_callback_user_data,
                               std::string & err);
// when LLAMA_TP_VOCAB_SPLIT slices rank 0's output.weight to half the vocabulary, remember the shard file path
// and offset of the full tensor so llama_model::cut_mtp_head() can still cut any target vocab id at load time
bool llama_tp_get_output_source(const struct ggml_tensor * output, std::string & path, size_t & offs,
                                int64_t & full_rows, int & type, size_t & row_bytes);
void llama_tp_erase_output_source(const struct ggml_tensor * output);
// wraps a rank's partial hidden state with GGML_OP_TP_ADD_PEER when the rank pair is active: every batch exchanges,
// in rounds of up to 1024 rows
struct ggml_tensor * llama_tp_wrap(struct ggml_context * ctx, struct ggml_tensor * cur, int64_t n_tokens);

#ifdef __cplusplus
extern "C" {
#endif
void llama_tp_share_ple_set(void * data, size_t bytes);
void * llama_tp_share_ple_get(size_t bytes);
bool llama_tp_expert_split_on(void);
bool llama_tp_vocab_split_on(void);
bool llama_tp_draft_on(void);
bool llama_tp_nemochonk_shexp_split_on(void);
#ifdef __cplusplus
}
// Direct-VRAM expert-parallel upload for NemoChonk under LLAMA_TP=1 (called after VRAM compaction)
bool llama_nemochonk_tp_upload_experts(llama_model_base & model, int rank, int nranks);
// Upcast 1D BF16 norm/bias tensors to F32 at load time (for Magnitude GGUFs; zero runtime cast overhead)
void llama_nemochonk_upcast_1d_bf16(llama_model_base & model);
#endif


