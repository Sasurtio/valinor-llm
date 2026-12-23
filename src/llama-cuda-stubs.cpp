// Stubs for CUDA/HIP-only symbols unconditionally referenced by llama-context.cpp,
// llama-graph.cpp, and llama-tp.cpp when building without GGML_CUDA/GGML_HIP/GGML_MUSA.
#include "ggml-cuda.h"

#include <cstdio>

extern "C" {

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t /*backend*/) {
    return false;
}

GGML_BACKEND_API bool ggml_backend_cuda_tp_init(int64_t /*n_embd*/, int64_t /*n_max*/) {
    return false;
}

GGML_BACKEND_API void ggml_backend_cuda_tp_reset(void) {
}

GGML_BACKEND_API bool ggml_backend_cuda_tp_check(char * msg, size_t n) {
    if (msg && n > 0) {
        std::snprintf(msg, n, "CUDA/HIP backend not built");
    }
    return false;
}

GGML_BACKEND_API uint32_t ggml_backend_cuda_tp_seq(int /*rank*/, int /*row*/) {
    return 0;
}

GGML_BACKEND_API void ggml_backend_cuda_h2d_batch_begin(void) {
}

GGML_BACKEND_API void ggml_backend_cuda_h2d_batch_end(void) {
}

GGML_BACKEND_API bool ggml_backend_cuda_vtopk_reserve(ggml_backend_t /*backend*/, int64_t /*ncols*/) {
    return false;
}

GGML_BACKEND_API const ggml_cuda_vtopk_row * ggml_backend_cuda_vtopk_async(
        ggml_backend_t /*backend*/, const struct ggml_tensor * /*t*/,
        int32_t /*n_rows*/, int32_t /*id_off*/) {
    return nullptr;
}

GGML_BACKEND_API bool ggml_backend_cuda_vtopk_fetch(
        ggml_backend_t /*backend*/, int32_t /*n_rows*/, int64_t /*ncols*/,
        float * /*dst*/, int64_t /*dst_stride*/) {
    return false;
}

GGML_BACKEND_API const ggml_cuda_gumbel_row * ggml_backend_cuda_gumbel_sample_async(
        ggml_backend_t /*backend*/, const struct ggml_tensor * /*t*/,
        int32_t /*n_rows*/, int32_t /*id_off*/,
        float /*temp*/, float /*min_p*/, uint64_t /*seed*/, int64_t /*pos_base*/) {
    return nullptr;
}

GGML_BACKEND_API int ggml_backend_cuda_reset_graphs(ggml_backend_t /*backend*/) {
    return 0;
}

GGML_BACKEND_API bool ggml_backend_cuda_batch_get_tensors(const struct ggml_cuda_tensor_copy_desc * /*descs*/, size_t /*n*/) {
    return false;
}

GGML_BACKEND_API bool ggml_backend_cuda_batch_set_tensors(const struct ggml_cuda_tensor_copy_desc * /*descs*/, size_t /*n*/) {
    return false;
}

}
