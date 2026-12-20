#pragma once

#include "common.cuh"

// ggml_qsa_decode (see ggml.h)
void ggml_cuda_op_qsa_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_qsa_decode_supported(const ggml_tensor * op);
// its temporary memory, in the scheduler's scratch (GGML_SCHED_SCRATCH_SRC): its buffers, the top-k's and the attention's
size_t ggml_cuda_qsa_decode_scratch_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Optional DSpine2 sink: exports visible selected KV cell IDs & counts during qsa_decode.
// Pass k_ptr == nullptr to clear all sinks.
void ggml_backend_cuda_qsa_sel_sink_set(
        const void * k_ptr, int32_t * out_slots, int32_t * out_cnt,
        int32_t * out_step_tag, int32_t max_rows, int32_t k_sel_cap);
