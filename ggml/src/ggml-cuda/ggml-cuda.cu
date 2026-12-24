#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/moe-cache.cuh"
#include "ggml-cuda/moe-cache-nemochonk.cuh"
#include "ggml-cuda/moe-f16.cuh"
#include "ggml-cuda/dflash2.cuh"
#include "ggml-cuda/dspine2.cuh"
#include "../ggml-backend-moe-cache.h"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diagmask.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/fwht-gate-body.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/q8-planar.cuh"
#include "ggml-cuda/q4k-planar.cuh"
#include "ggml-cuda/quant-wmma.cuh"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/qwen4-hc.cuh"
#include "ggml-cuda/mk.cuh"
#include "ggml-cuda/gdn-wmma.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/gdn-ab.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/dflash-conv.cuh"
#include "ggml-cuda/qsa-select.cuh"
#include "ggml-cuda/qsa-decode.cuh"
#include "ggml-cuda/tp-add-peer.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <utility>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_set>
#include <vector>
#if defined(GGML_USE_HIP) && !defined(_WIN32)
#include <dlfcn.h>
#endif

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

// HRX is the one libamdhip64 exporting hipHRXSetDeviceEventSink
bool ggml_cuda_runtime_is_hrx() {
#if defined(GGML_USE_HIP) && !defined(_WIN32)
    static const bool hrx = dlsym(RTLD_DEFAULT, "hipHRXSetDeviceEventSink") != nullptr;
    return hrx;
#else
    return false;
#endif
}

cudaError_t ggml_cuda_stream_create_copy(cudaStream_t * stream, unsigned int flags, bool * transfer, bool own_queue) {
    if (transfer) {
        *transfer = false;
    }
#if defined(GGML_USE_HIP) && !defined(_WIN32)
    static const bool off = getenv("GGML_CUDA_HRX_SDMA") && atoi(getenv("GGML_CUDA_HRX_SDMA")) == 0;
    typedef hipError_t (*transfer_fn)(hipStream_t *, unsigned int);
    static const transfer_fn create_transfer = ggml_cuda_runtime_is_hrx() && !off ?
        (transfer_fn) dlsym(RTLD_DEFAULT, "hipHRXStreamCreateTransfer") : nullptr;
    if (create_transfer && create_transfer(stream, flags) == hipSuccess) {
        if (transfer) {
            *transfer = true;
        }
        static std::once_flag noted;
        std::call_once(noted, [] { GGML_LOG_INFO("%s: HRX runtime: copy streams on an SDMA queue\n", __func__); });
        return cudaSuccess;
    }
    (void) cudaGetLastError();
#endif
    return ggml_cuda_stream_create(stream, flags, 0, own_queue);
}

cudaError_t ggml_cuda_stream_create(cudaStream_t * stream, unsigned int flags, int priority, bool own_queue) {
    // GGML_CUDA_HRX_ALL_QUEUES=1: every stream on a queue of its own (9 queues or more here: GPU busy while idle)
    static const bool all = getenv("GGML_CUDA_HRX_ALL_QUEUES") && atoi(getenv("GGML_CUDA_HRX_ALL_QUEUES")) != 0;
    if (priority == 0 && (own_queue || all) && ggml_cuda_runtime_is_hrx()) {
        int least = 0, greatest = 0;
        if (cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess && greatest != 0) {
            static std::once_flag noted;
            std::call_once(noted, [greatest] {
                GGML_LOG_INFO("%s: HRX runtime: %s at priority %d, on a hardware queue of its own "
                              "(ROCm/hrx-system#2968)\n", __func__, all ? "every stream" : "the compute and ring streams",
                              greatest);
            });
            priority = greatest;
        } else {
            (void) cudaGetLastError();
        }
    }
    return priority != 0 ? cudaStreamCreateWithPriority(stream, flags, priority) : cudaStreamCreateWithFlags(stream, flags);
}

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
static int ggml_cuda_physical_device_share_count(int device);

// the logical (possibly virtual) device last set by this thread, for the VRAM count of virtual devices
static thread_local int g_cuda_logical_device = -1;

#if defined(GGML_USE_HIP)
bool ggml_cuda_vtrack_on = false;
static std::mutex g_vtrack_mu;
static std::unordered_map<void *, std::pair<int, size_t>> g_vtrack_ptrs;
static size_t g_vtrack_used[GGML_CUDA_MAX_DEVICES] = {};

void ggml_cuda_vtrack_alloc(void * ptr, size_t size) {
    const int dev = g_cuda_logical_device;
    if (!ptr || dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_vtrack_mu);
    g_vtrack_ptrs[ptr] = {dev, size};
    g_vtrack_used[dev] += size;
}

void ggml_cuda_vtrack_free(void * ptr) {
    std::lock_guard<std::mutex> lock(g_vtrack_mu);
    const auto it = g_vtrack_ptrs.find(ptr);
    if (it != g_vtrack_ptrs.end()) {
        g_vtrack_used[it->second.first] -= it->second.second;
        g_vtrack_ptrs.erase(it);
    }
}
#endif

// virtual devices sharing one physical GPU: from the physical free / total memory, those of logical device `device`
// as if it were a card of its own of total/N: its share of the total, minus what it allocated, minus its share of what
// nobody counted (runtime, queues, other processes)
void ggml_cuda_virtual_memory(int device, size_t * free, size_t * total) {
    const int share_count = ggml_cuda_physical_device_share_count(device);
    if (share_count <= 1) {
        return;
    }
    const size_t used_phys = *total > *free ? *total - *free : 0;
    *total /= share_count;
#if defined(GGML_USE_HIP)
    if (ggml_cuda_vtrack_on) {
        const int physical = ggml_cuda_get_physical_device(device);
        size_t counted = 0;
        size_t own     = 0;
        {
            std::lock_guard<std::mutex> lock(g_vtrack_mu);
            for (int d = 0; d < ggml_cuda_info().device_count; d++) {
                if (ggml_cuda_get_physical_device(d) == physical) {
                    counted += g_vtrack_used[d];
                }
            }
            own = g_vtrack_used[device];
        }
        const size_t other = used_phys > counted ? (used_phys - counted) / share_count : 0;
        const size_t used  = own + other;
        *free = *total > used ? *total - used : 0;
        return;
    }
#endif
    *free /= share_count;
}

void ggml_cuda_set_device(int device) {
    g_cuda_logical_device = device;
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

// The out-of-memory spare: device memory held back when the expert cache is sized and handed to an allocation that
// fails. Taking it frees nothing and waits for nothing, so it works in the middle of a prompt and in a graph capture.
// Three blocks (1/8, 1/8, 3/4): permanent callers (buffer pool, captured graphs) free them normally, while transient
// eager elided rescues return the intact block via ggml_cuda_oom_spare_return so the spare stays reusable.
// GGML_CUDA_OOM_SPARE_MB: its size, 512 under LLAMA_TP and 0 (none) otherwise
static constexpr int ggml_cuda_oom_spare_blocks = 3;
struct ggml_cuda_oom_spare_block {
    void * ptr  = nullptr;
    size_t size = 0;
};
static std::mutex g_oom_spare_mu;
static bool g_oom_spare_asked[GGML_CUDA_MAX_DEVICES] = {};
static ggml_cuda_oom_spare_block g_oom_spare[GGML_CUDA_MAX_DEVICES][ggml_cuda_oom_spare_blocks];

void ggml_cuda_oom_spare_hold(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_oom_spare_mu);
    if (g_oom_spare_asked[device]) {
        return;
    }
    g_oom_spare_asked[device] = true;

    const char * env = getenv("GGML_CUDA_OOM_SPARE_MB");
    const char * tp  = getenv("LLAMA_TP");
    const long long mb = env && *env ? atoll(env) : (tp && atoi(tp) != 0 ? 512 : 0);
    if (mb < 8) {
        return;
    }
    const size_t total = (size_t) mb << 20;
    const size_t sizes[ggml_cuda_oom_spare_blocks] = { total / 8, total / 8, total - 2 * (total / 8) };
    size_t held = 0;
    for (int i = 0; i < ggml_cuda_oom_spare_blocks; ++i) {
        void * ptr = nullptr;
        if (ggml_cuda_device_malloc(&ptr, sizes[i], device) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        g_oom_spare[device][i] = { ptr, sizes[i] };
        held += sizes[i];
    }
    fprintf(stderr, "ggml_cuda: CUDA%d holds %zu MiB back for an allocation that would fail (GGML_CUDA_OOM_SPARE_MB)\n",
            device, held >> 20);
}

// the smallest block of the spare that holds 'need' bytes, or nullptr
static void * ggml_cuda_oom_spare_take(int device, size_t need, size_t * size) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_oom_spare_mu);
    ggml_cuda_oom_spare_block * best = nullptr;
    for (auto & b : g_oom_spare[device]) {
        if (b.ptr && b.size >= need && (!best || b.size < best->size)) {
            best = &b;
        }
    }
    if (!best) {
        fprintf(stderr, "ggml_cuda: CUDA%d: no block of the spare holds %.1f MiB\n", device, need / 1048576.0);
        return nullptr;
    }
    void * ptr = best->ptr;
    *size = best->size;
    *best = {};
    size_t left = 0;
    for (const auto & b : g_oom_spare[device]) {
        left += b.size;
    }
    fprintf(stderr, "ggml_cuda: CUDA%d: %zu MiB of the spare given to it, %zu MiB left\n", device, *size >> 20, left >> 20);
    return ptr;
}

// Return an intact (unsplit) spare block back to g_oom_spare[device] so transient rescues never exhaust the spare.
static bool ggml_cuda_oom_spare_return(int device, void * ptr, size_t size) {
    if (!ptr || size == 0 || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_oom_spare_mu);
    for (auto & b : g_oom_spare[device]) {
        if (b.ptr == nullptr) {
            b = { ptr, size };
            size_t total = 0;
            for (const auto & s : g_oom_spare[device]) {
                total += s.size;
            }
            fprintf(stderr, "ggml_cuda: CUDA%d: %zu MiB returned to the spare, %zu MiB available\n",
                    device, size >> 20, total >> 20);
            return true;
        }
    }
    return false;
}

// an allocation failed: said on stderr (the server's log drops the library's INFO and DEBUG lines)
static void ggml_cuda_oom_report(int device, const char * who, size_t need, size_t pool_bytes) {
    fprintf(stderr, "ggml_cuda: out of memory: %s on CUDA%d wants %.1f MiB (its pool holds %.1f MiB); free:", who, device,
            need / 1048576.0, pool_bytes / 1048576.0);
    const int n_devices = ggml_cuda_info().device_count;
    for (int i = 0; i < n_devices; ++i) {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        ggml_cuda_set_device(i);
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
            fprintf(stderr, " CUDA%d %.0f of %.0f MiB", i, free_bytes / 1048576.0, total_bytes / 1048576.0);
        } else {
            (void) cudaGetLastError();
        }
    }
    fprintf(stderr, "\n");
    fflush(stderr);
    ggml_cuda_set_device(device);
}

// DIAGNOSTIC GGML_CUDA_OOM_INJECT=N: the N-th new buffer of each device's pool after its spare is held fails once, to
// exercise the path above
static bool ggml_cuda_oom_injected(int device) {
    static const long long at = getenv("GGML_CUDA_OOM_INJECT") ? atoll(getenv("GGML_CUDA_OOM_INJECT")) : 0;
    if (at <= 0 || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(g_oom_spare_mu);
        if (!g_oom_spare_asked[device]) {
            return false;
        }
    }
    static std::atomic<long long> n_new[GGML_CUDA_MAX_DEVICES];
    if (n_new[device].fetch_add(1) + 1 != at) {
        return false;
    }
    fprintf(stderr, "ggml_cuda: CUDA%d: allocation failure injected (GGML_CUDA_OOM_INJECT)\n", device);
    return true;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(const char * devName) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    // Extract the base architecture model ("gfx908:sramecc+:xnack-" -> "908")
    std::string archName = devName;
    archName.erase(0, 3);
    archName = archName.substr(0, archName.find(':'));

    const auto hex = [](const std::string & s) { return (int) strtoul(s.c_str(), nullptr, 16); };

    int cc = 0;

    // tease out the version information
    if (archName.size() > 8) {
        // versions labeled generic use '-' as delimiter
        if (archName.compare(archName.size() - 8, 8, "-generic") == 0) {
            archName.resize(archName.size() - 8);
            const size_t sep = archName.find('-');
            cc = 0x100 * hex(archName.substr(0, sep));
            if (sep != std::string::npos) {
                cc += 0x10 * hex(archName.substr(sep + 1));
            }
        }
    } else if (archName.size() >= 3) {
        // ordinary IDs are the version in hex
        cc = hex(archName);
    }

    return GGML_CUDA_CC_OFFSET_AMD + cc;
}
#endif // defined(GGML_USE_HIP)

#if defined(GGML_USE_HIP)
// ROCm gives a process 4 hardware queues per device by default and maps further streams onto
// them round-robin: two streams on one queue run one after the other. With a second context
// (an MTP sidecar), the expert prefetch stream landed on the queue of the target's compute
// stream and the uploads stopped overlapping the compute (45% -> 5% of the copy time under a
// kernel, prefill -20%). One process drives up to 8 streams at once (target compute and
// prefetch, draft compute, MoE cache fills and zone moves, VBR transcodes, null stream,
// auxiliaries): 8 queues give each its own. Set at library load, before the HIP runtime reads
// its settings on its first call; an explicit GPU_MAX_HW_QUEUES is kept.
//
// rocBLAS (behind hipBLAS) gives each handle 32 MiB of device memory at its first GEMM, which it
// offers to Tensile for the solutions that use a workspace; ggml makes one handle per backend
// context, after the MoE cache was sized from the free memory (target and MTP draft: 64 MiB on top
// of the peak). The GEMMs ggml sends run without it: with 64 KiB (0 would mean the managed 32 MiB)
// the prefill is unchanged (956 vs 955 t/s, 11k prompt) and nothing fails. An explicit
// ROCBLAS_DEVICE_MEMORY_SIZE is kept.
//
// A queue's scratch (the private memory of kernels that spill, the prefill's D=256 flash attention: 564 B per thread)
// is sized by ROCr for every wave the device can hold (84 CUs x 32 waves x 32 lanes x 576 B = 47.25 MiB) when it is
// under HSA_SCRATCH_SINGLE_LIMIT (default 140 MiB), and for the dispatch's grid above it: the target's 8192-token
// batches 42.7 MiB (47.25 for the reservation's grid, which fills the device), the MTP draft's 256-token batches
// under 1 MiB (with the 140 MiB scratch of the first kernel that used any: 234.5 -> 48 MiB). 1 MiB is under the device-wide size of any kernel that spills (16 B x 86016 lanes = 1.3 MiB), so every
// one is sized on its dispatch; ggml_cuda_prime_queues repeats the largest dispatch before the MoE cache is sized. An
// explicit HSA_SCRATCH_SINGLE_LIMIT is kept.
//
// A scratch sized on its dispatch is released by ROCr once the dispatch ends (scratch reclaim) and allocated again by the
// next one that spills. On an RX 7800 XT (gfx1101, ROCm 7.2.4) that path never finished: the first dispatch over the
// limit (ggml_cuda_prime_queues' k_scratch_prime, 192 x 256 threads, 480 B each) kept the GPU busy forever, and the
// context was never created (HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0 did not help). Without the reclaim the scratch grows to
// the largest dispatch and stays, which is the size ggml_cuda_prime_queues reserves anyway. An explicit
// HSA_NO_SCRATCH_RECLAIM is kept.
//
// ROCclr pins the host pages of a copy from pageable memory larger than GPU_PINNED_MIN_XFER_SIZE (128 MiB: the prefetch
// of an expert tensor not registered in place) for the time of the copy, against KFD's system memory limit; when that
// limit is full (a 32 or 48 GB machine, or another process), the pin waits forever (ROCm/legacy-rocm-build#6582).
// Never pinning sends those copies through ROCclr's staging buffer. An explicit GPU_PINNED_MIN_XFER_SIZE is kept.
__attribute__((constructor)) static void ggml_hip_set_hw_queues() {
    // the shared expert on a second stream (GGML_CUDA_MOE_SHEXP_STREAM) takes the process from 6 to 9 compute queues, and
    // from 8 MES keeps the GPU busy while idle (MTP: a cap of 4 was not enough): 3 queues then.
    // 7, not 8: the cap counts the queues of one priority. With MTP the load opens 8 compute queues (7 of them under the
    // cap, the fill worker's low-priority stream outside it); the prefill ring's copy stream, created at the first long
    // prompt, opened a 9th and the GPU stayed at 99 % while idle (ROCm 10.2, RX 7900 XT; Avalon#45, #67). Under a cap of 7
    // it shares a queue: 8 queues, the GPU idle; prefill and generation unchanged (replay 19k, 2 pairs: 20.38 / 20.37
    // against 20.43 / 20.36 ms a pass)
    const char * sx = getenv("GGML_CUDA_MOE_SHEXP_STREAM");
    const char * hw_queues = sx && atoi(sx) != 0 ? "3" : "7";
#ifndef _WIN32
    // RDNA2 (gfx103x) opens 3 compute queues past the cap instead of 1: an RX 6700 XT (gfx1031, ROCm 7.13) reached 9 at load
    // and 10 after the first long prompt under the cap of 7, the runlist oversubscribed and requests hung (1 of 6 cycles);
    // a cap of 5 kept it at 8 queues, nothing hung, prefill and generation faster (Avalon#102). The GPUs read once from KFD's
    // topology, before the HIP runtime starts: a cap of 5 as soon as one of them is gfx103x
    if (!(sx && atoi(sx) != 0)) {
        for (int node = 0; node < 64; node++) {
            char path[96];
            snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%d/properties", node);
            FILE * f = fopen(path, "r");
            if (!f) {
                break;
            }
            char key[64];
            unsigned long long value = 0;
            bool rdna2 = false;
            while (fscanf(f, "%63s %llu", key, &value) == 2) {
                if (strcmp(key, "gfx_target_version") == 0) {
                    rdna2 = value >= 100300 && value < 100400;
                    break;
                }
            }
            fclose(f);
            if (rdna2) {
                hw_queues = "5";
                break;
            }
        }
    }
#endif
#ifdef _WIN32
    const auto set_default = [](const char * name, const char * value) {
        if (!getenv(name)) {
            _putenv_s(name, value);
        }
    };
    set_default("GPU_MAX_HW_QUEUES", hw_queues);
    set_default("ROCBLAS_DEVICE_MEMORY_SIZE", "65536");
    set_default("HSA_SCRATCH_SINGLE_LIMIT", "1048576");
    set_default("HSA_NO_SCRATCH_RECLAIM", "1");
    set_default("GPU_PINNED_MIN_XFER_SIZE", "1048576");
#else
    setenv("GPU_MAX_HW_QUEUES", hw_queues, /*overwrite =*/ 0);
    setenv("ROCBLAS_DEVICE_MEMORY_SIZE", "65536", /*overwrite =*/ 0);
    setenv("HSA_SCRATCH_SINGLE_LIMIT", "1048576", /*overwrite =*/ 0);
    setenv("HSA_NO_SCRATCH_RECLAIM", "1", /*overwrite =*/ 0);
    setenv("GPU_PINNED_MIN_XFER_SIZE", "1048576", /*overwrite =*/ 0);
    // the prompt's expert ring (GGML_CUDA_MOE_RING_PREFILL, as on NVIDIA below): RX 7900 XT, 262k context with MTP, ABBA,
    // prefill and steps as with the prefetch's 4 slots, 900 MiB lent by the cache during a prefill instead of 1 800 and
    // ~10 % fewer entries moved and evicted per loan. Not measured on Windows. An explicit value is kept, 0 turns it off.
    setenv("GGML_CUDA_MOE_RING_PREFILL", "900", /*overwrite =*/ 0);
#endif
    // Under fewer than 3 hardware queues (a user's GPU_MAX_HW_QUEUES), the MoE cache's fill stream must not share the queue
    // of the compute stream: a kernel there that waits for the host (the hosted block's entry, k_moe_split_wait) holds the
    // queue, and a barrier ROCclr puts on the fill stream every DEBUG_CLR_MAX_BATCH_SIZE commands waits behind it, while
    // the host waits for that stream's copies: the GPU hangs (ROCm 10.2, an image batch then a text batch; Avalon#147,
    // #117). The fill stream is created at the least priority, but ROCm 10.2 maps every priority onto the same queues
    // unless DEBUG_HIP_IGNORE_STREAM_PRIORITY=0: then it gets a queue of its own (one more queue; under the default cap the
    // count is unchanged: 8 compute queues after a long prompt either way). An explicit value is kept
    {
        const char * q = getenv("GPU_MAX_HW_QUEUES");
        if (q && atoi(q) > 0 && atoi(q) < 3) {
#ifdef _WIN32
            set_default("DEBUG_HIP_IGNORE_STREAM_PRIORITY", "0");
#else
            setenv("DEBUG_HIP_IGNORE_STREAM_PRIORITY", "0", /*overwrite =*/ 0);
#endif
        }
    }
}
#elif !defined(GGML_USE_MUSA) && !defined(_WIN32)
// CUDA loads a module lazily, at the first launch of one of its kernels (the default since CUDA 12.2), and loading it
// waits for the device: with a hosted MoE block waiting for the host thread to serve its mailbox, the first launch of a
// kernel made meanwhile hung (cudaFuncGetAttributes -> cuLibraryGetModule, the first mul_mat_vec_f of the warm-up on an
// RTX 4090). Every module loaded with the library instead; an explicit CUDA_MODULE_LOADING is kept.
//
// The prompt's expert ring (GGML_CUDA_MOE_RING_PREFILL, MiB of the zones the scheduler borrows) on NVIDIA by default: the
// MoE blocks of a prompt hosted, their experts streamed through the ring and read in place from the cache, gate and up
// grouped (every RTX 4090 measurement of the 8th and 9th of November ran with 900). An explicit value is kept, 0 turns it off.
__attribute__((constructor)) static void ggml_cuda_set_module_loading() {
    setenv("CUDA_MODULE_LOADING", "EAGER", /*overwrite =*/ 0);
    setenv("GGML_CUDA_MOE_RING_PREFILL", "900", /*overwrite =*/ 0);
}
#endif

static bool ggml_cuda_tp_same_gpu() {
    static const bool on = getenv("LLAMA_TP") && atoi(getenv("LLAMA_TP")) != 0 &&
                           getenv("LLAMA_TP_SAME_GPU") && atoi(getenv("LLAMA_TP_SAME_GPU")) != 0;
    return on;
}

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    } else if (ggml_cuda_tp_same_gpu() && info.physical_device_count > 0) {
        // Expose 2 virtual devices per physical GPU so both TP ranks get distinct logical devices,
        // independent streams, vtopk buffers, and halved virtual VRAM budgets on the same GPU.
        info.device_count = info.physical_device_count * 2;
        GGML_LOG_INFO("%s: LLAMA_TP_SAME_GPU=1: exposing %d virtual device(s) on %d physical device(s)\n",
                      __func__, info.device_count, info.physical_device_count);
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
#if defined(GGML_USE_HIP)
        ggml_cuda_vtrack_on = true;
#endif
    }
    total_vram = 0;

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        info.devices[id].total_vram   = device_vram; // the MoE cache's automatic reserve is bounded by it
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].prop_integrated = prop.integrated > 0;
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
        GGML_LOG_INFO(
            "Consider compiling with CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual and DGGML_CUDA_FORCE_MMQ to force the use of the Pascal code for Turing.\n");
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (getenv("GGML_CUDA_P2P") != nullptr) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    ggml_backend_cuda_context & ctx;
    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    // captured CUDA graphs can still use freed buffers, so they must be captured again
    void invalidate_cuda_graphs() {
#ifdef USE_CUDA_GRAPH
        int n_captured = 0;
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            n_captured += graph->instance != nullptr;
        }
        if (n_captured > 0) {
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: memory freed, %d captured CUDA graphs must be captured again\n", device, n_captured);
        }
        ctx.cuda_graphs.clear();
#endif // USE_CUDA_GRAPH
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_oom_injected(device) ? cudaErrorMemoryAllocation
                                                         : ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            ggml_cuda_oom_report(device, "the buffer pool", look_ahead_size, pool_size);
            size_t spare_size = 0;
            if (void * spare = ggml_cuda_oom_spare_take(device, look_ahead_size, &spare_size)) {
                *actual_size = spare_size;
                pool_size += spare_size;
                return spare;
            }
            // the MoE kernels waiting on the host are on other streams: a plain device wait would never end, so their
            // blocks are served first (not in a capture, where nothing is launched)
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(ctx.stream(), &capture) == cudaSuccess && capture == cudaStreamCaptureStatusNone) {
                (void) ggml_cuda_moe_hosted_wait((void *) ctx.stream(), nullptr, device);
                ggml_cuda_set_device(device);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            invalidate_cuda_graphs();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaErrorMemoryAllocation) {
                // last resort: surrender MoE cache storage before aborting
                (void)cudaGetLastError();
                if (ggml_moe_cache_trim(device) > 0) {
                    err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
                }
            }
            fprintf(stderr, "ggml_cuda: CUDA%d: the buffer pool's allocation %s after its own buffers were flushed\n", device,
                    err == cudaSuccess ? "succeeded" : "still failed");
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        invalidate_cuda_graphs();
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, CUDA_POOL_VMM_MAX_SIZE));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            GGML_ASSERT(pool_size + reserve_size <= CUDA_POOL_VMM_MAX_SIZE);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            // on OOM, surrender MoE cache storage and retry once; each vendor returns its own
            // error enum from cuMemCreate (CUresult on CUDA, hipError_t on HIP, MUresult on MUSA)
            auto create_result = cuMemCreate(&handle, reserve_size, &prop, 0);
            const bool out_of_memory =
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
                create_result == cudaErrorMemoryAllocation;
#else
                create_result == CUDA_ERROR_OUT_OF_MEMORY;
#endif
            if (out_of_memory && ggml_moe_cache_trim(device) > 0) {
                create_result = cuMemCreate(&handle, reserve_size, &prop, 0);
            }
            CU_CHECK(create_result);

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CU_CHECK(cuMemAddressReserve(&pool_addr, CUDA_POOL_VMM_MAX_SIZE, 0, 0, 0));
            }

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = getenv("GGML_CUDA_P2P") != nullptr;
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(ctx, device));
}

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

static std::mutex g_cuda_contexts_mutex;
static std::vector<ggml_backend_cuda_context *> g_cuda_contexts;

void ggml_cuda_register_context(ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(g_cuda_contexts_mutex);
    g_cuda_contexts.push_back(ctx);
}

void ggml_cuda_unregister_context(ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(g_cuda_contexts_mutex);
    g_cuda_contexts.erase(std::remove(g_cuda_contexts.begin(), g_cuda_contexts.end(), ctx), g_cuda_contexts.end());
}

static __global__ void k_queue_prime() {}

// N bytes of private memory per thread (the compiler adds a little): the volatile array stays in scratch
template <int N>
static __global__ void k_scratch_prime(int * out, int sel) {
    volatile int buf[N/4];
    for (int i = 0; i < N/4; ++i) {
        buf[i] = i*sel + (int) threadIdx.x;
    }
    if (sel == 0x7fffffff) {
        out[threadIdx.x] = buf[(sel + threadIdx.x) % (N/4)];
    }
}

typedef void (*scratch_prime_t)(int *, int);
template <size_t... I>
static std::array<scratch_prime_t, sizeof...(I)> ggml_cuda_scratch_primes(std::index_sequence<I...>) {
    return {{ k_scratch_prime<16*(I + 1)>... }};
}

// the prime kernel with the least private memory that covers `bytes` (steps of 16 B up to 2 KiB), or nullptr
static scratch_prime_t ggml_cuda_pick_scratch_prime(size_t bytes, size_t & got) {
    static const auto kernels = ggml_cuda_scratch_primes(std::make_index_sequence<128>{});
    static std::vector<size_t> sizes;
    if (sizes.empty()) {
        for (scratch_prime_t k : kernels) {
            cudaFuncAttributes attr = {};
            sizes.push_back(cudaFuncGetAttributes(&attr, (const void *) k) == cudaSuccess ? attr.localSizeBytes : 0);
        }
    }
    for (size_t i = 0; i < kernels.size(); ++i) {
        if (sizes[i] >= bytes) {
            got = sizes[i];
            return kernels[i];
        }
    }
    return nullptr;
}

void ggml_cuda_prime_queues(int device) {
    std::lock_guard<std::mutex> lock(g_cuda_contexts_mutex);
    // the null stream too: the hosted MoE's first memset runs there, and since the buffer-init padding memsets moved to
    // the per-thread stream (#28782) nothing else dispatched on it before the cache was sized (a 38.4 MiB save area)
    {
        static bool null_primed[GGML_CUDA_MAX_DEVICES] = {};
        if (!null_primed[device]) {
            ggml_cuda_set_device(device);
            k_queue_prime<<<1, 1, 0, 0>>>();
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(0));
            null_primed[device] = true;
        }
    }
    for (ggml_backend_cuda_context * ctx : g_cuda_contexts) {
        if (ctx->device != device) {
            continue;
        }
        cudaStream_t stream = ctx->stream();
        if (!ctx->primed) {
            k_queue_prime<<<1, 1, 0, stream>>>();
#if defined(GGML_USE_HIP)
            // Phase C1.2 (Carnelian): deterministically prime stream 0 then stream 1 ("nn" order) on Linux RDNA3/4
            // before MoE cache sizing so MES assigns them to separate compute pipes (eliminating ~25% bimodal slow starts)
            // and stream 1's queue context save area is accounted for before the cache reserve.
            static const bool prime_s1 = []() {
                const char * no = getenv("GGML_CUDA_NO_PRIME_S1");
                if (no && atoi(no) != 0) {
                    return false;
                }
                const char * cap = getenv("GPU_MAX_HW_QUEUES");
                if (cap && atoi(cap) >= 1 && atoi(cap) <= 2) {
                    return false;
                }
                return true;
            }();
            if (prime_s1 && GGML_CUDA_MAX_STREAMS > 1) {
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaStreamSynchronize(stream));
                cudaStream_t s1 = ctx->stream(device, 1);
                k_queue_prime<<<1, 1, 0, s1>>>();
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaStreamSynchronize(s1));
                GGML_LOG_INFO("%s: %s: primed stream 0 and stream 1 in fixed order (GGML_CUDA_NO_PRIME_S1=1 to disable)\n",
                        __func__, ctx->name.c_str());
            }
#endif
            ctx->primed = true;
        }
        if (ctx->fattn_private > ctx->primed_private) {
            size_t got = 0;
            scratch_prime_t k = ggml_cuda_pick_scratch_prime(ctx->fattn_private, got);
            if (k) {
                // the scratch is sized on the dispatch (HSA_SCRATCH_SINGLE_LIMIT), up to every thread the device holds:
                // a grid past that (64 blocks of 256 per CU) sizes it as the largest launch of any kernel of that
                // private memory (the dense attention of a few queries fills the device: 86016 threads on an RX 7900 XT)
                const int blocks = 64*ggml_cuda_info().devices[device].nsm;
                k<<<blocks, 256, 0, stream>>>(nullptr, 0);
                GGML_LOG_INFO("%s: %s: queue scratch for %zu B of private memory per thread (prime kernel %zu B)\n",
                        __func__, ctx->name.c_str(), ctx->fattn_private, got);
                ctx->primed_private = got;
                ctx->primed_lanes = (size_t) blocks*256;
            }
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

// Phase C3.2 (Carnelian STRATA_SIDE_MIXER): Lock-free HIP-event 2-stream overlap for QSA mixer layers.
// Overlaps the contiguous QSA indexer branch on stream 1 with main Q/K/V + RoPE + KV-write on stream 0,
// strictly joined before GGML_OP_QSA_DECODE / GGML_OP_FLASH_ATTN_EXT (zero MoE/TP/doorbell interaction).
struct ggml_cuda_side_mixer_span {
    const ggml_tensor * fork_root = nullptr;   // shared input (hc_pre / attn_norm)
    const ggml_tensor * s1_first  = nullptr;   // first node of stream 1 (indexer)
    const ggml_tensor * s0_first  = nullptr;   // first node of stream 0 (Q/K/V)
    const ggml_tensor * join_node = nullptr;   // QSA_DECODE / FLASH_ATTN_EXT
    int                 s1_first_idx = -1;
    int                 s1_last_idx  = -1;
    int                 s0_first_idx = -1;
    int                 join_idx     = -1;
};

struct ggml_cuda_side_mixer_state {
    const ggml_cgraph *                    cgraph = nullptr;
    std::vector<ggml_cuda_side_mixer_span> spans;
    cudaEvent_t                            ev_fork = nullptr;
    cudaEvent_t                            ev_join = nullptr;
};

static std::mutex g_side_mixer_mu;
static std::unordered_map<const ggml_backend_cuda_context *, ggml_cuda_side_mixer_state> g_side_mixer_map;

static bool ggml_cuda_side_mixer_enabled(int device) {
#if defined(GGML_USE_HIP)
    static const int env = []() {
        const char * v = getenv("GGML_CUDA_SIDE_MIXER");
        if (v) {
            return atoi(v);
        }
        // Respect GPU_MAX_HW_QUEUES<=2 where stream 1 shares stream 0's queue
        const char * cap = getenv("GPU_MAX_HW_QUEUES");
        if (cap && atoi(cap) >= 1 && atoi(cap) <= 2) {
            return 0;
        }
        return 0;
    }();
    if (env <= 0 || GGML_CUDA_MAX_STREAMS <= 1) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    return GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc);
#else
    GGML_UNUSED(device);
    return false;
#endif
}


ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    h2d_run_close();
    delete mk_owned;
    ggml_cuda_unregister_context(this);
    {
        std::lock_guard<std::mutex> sm_lock(g_side_mixer_mu);
        auto it = g_side_mixer_map.find(this);
        if (it != g_side_mixer_map.end()) {
            if (it->second.ev_fork) { (void) cudaEventDestroy(it->second.ev_fork); }
            if (it->second.ev_join) { (void) cudaEventDestroy(it->second.ev_join); }
            g_side_mixer_map.erase(it);
        }
    }
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    if (q8_1_reuse.buf != nullptr) {
        CUDA_CHECK(cudaFree(q8_1_reuse.buf));
    }
    for (auto & m : rescue_mem_eager) {
        CUDA_CHECK(cudaFree(m.first));
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
    }
}


// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;

    // false when the memory is not ours to free (borrowed from the MoE cache)
    bool owned = true;

    // host memory registered for reading in place (ggml_backend_cuda_buffer_from_host_range)
    bool host_range = false;

    // set when the memory was borrowed from the MoE cache instead of allocated
    void *      moe_cache_session = nullptr;
    ggml_backend_t moe_cache_backend = nullptr;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr, bool owned = true) :
        device(device), dev_ptr(dev_ptr), owned(owned),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
        if (moe_cache_session) {
            if (moe_cache_backend && ggml_moe_cache.give_back) {
                ggml_moe_cache.give_back(moe_cache_session, moe_cache_backend, dev_ptr);
            } else if (!moe_cache_backend && ggml_moe_cache.give_back_transient) {
                ggml_moe_cache.give_back_transient(moe_cache_session, device, dev_ptr);
            }
        } else if (owned) {
            CUDA_CHECK(cudaFree(dev_ptr));
        }
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    // GGML_CUDA_DRAFT_HEAD_SCREEN: the screening copy of a head in this buffer (mmvq.cu)
    ggml_cuda_head_screen_release(ctx->dev_ptr, buffer->size);
    ggml_cuda_head_prune_release(ctx->dev_ptr, buffer->size);
    ggml_cuda_qwen4_hc_repack_release(ctx->device, ctx->dev_ptr, buffer->size);
    extern void ggml_cuda_router_f16_pair_release(int device, const void * base, size_t size);
    ggml_cuda_router_f16_pair_release(ctx->device, ctx->dev_ptr, buffer->size);
    ggml_cuda_q8_planar_release(ctx->device, ctx->dev_ptr, buffer->size);
    ggml_cuda_q4k_planar_release(ctx->device, ctx->dev_ptr, buffer->size);
    ggml_cuda_quant_wmma_release(ctx->device, ctx->dev_ptr, buffer->size);
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static __global__ void k_ggml_cuda_memset8(char * dst, unsigned char value, size_t n) {
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        dst[i] = value;
    }
}

// the stream of the backend buffers' one-shot synchronous ops: not the per-thread default stream, whose
// sync waits for more than the op itself (a prefill's background work then held a KV memset for good)
static cudaStream_t ggml_cuda_once_stream(int device) {
    static cudaStream_t st[GGML_CUDA_MAX_DEVICES] = {};
    ggml_cuda_set_device(device);
    cudaStream_t & s = st[device];
    if (!s && ggml_cuda_stream_create(&s, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        s = nullptr;
    }
    return s;
}

// a small fill by the compute engine: a DMA can sit behind a held copy lane for good, the kernel cannot
static void ggml_cuda_memset_by_kernel(void * dst, unsigned char value, size_t size, int device) {
    cudaStream_t st = ggml_cuda_once_stream(device);
    if (!st) {
        CUDA_CHECK(cudaMemsetAsync(dst, value, size, cudaStreamPerThread));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return;
    }
    const int blocks = (int) std::min<size_t>(4096, (size + 4095) / 4096);
    k_ggml_cuda_memset8<<<blocks > 0 ? blocks : 1, 256, 0, st>>>((char *) dst, value, size);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(st));
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_memset_by_kernel((char *)tensor->data + original_size, 0, padded_size - original_size, ctx->device);
        }
    }
    return GGML_STATUS_SUCCESS;
}

struct ggml_cuda_h2d_desc {
    void   * dst;
    uint32_t off;
    uint32_t size;
};
static constexpr int    GGML_CUDA_H2D_MAX_DESCS   = 64;
static constexpr size_t GGML_CUDA_H2D_DESC_BYTES  = 4096;
static constexpr size_t GGML_CUDA_H2D_STAGE_BYTES = 1u << 20;
static constexpr size_t GGML_CUDA_H2D_MAX_SINGLE  = 256u << 10;

static __global__ void k_ggml_cuda_h2d_scatter(
        const ggml_cuda_h2d_desc * __restrict__ descs,
        const char * __restrict__ stage,
        int n_descs) {
    const int idx = blockIdx.x;
    if (idx >= n_descs) {
        return;
    }
    const ggml_cuda_h2d_desc d = descs[idx];
    char * dst = (char *) d.dst;
    const char * src = stage + d.off;
    const uint32_t n = d.size;
    const uint32_t tid = threadIdx.x;
    if ((((uintptr_t) dst | (uintptr_t) src) & 15u) == 0u) {
        const uint32_t n16 = n >> 4;
        for (uint32_t i = tid; i < n16; i += blockDim.x) {
            ((int4 *) dst)[i] = ((const int4 *) src)[i];
        }
        for (uint32_t i = (n16 << 4) + tid; i < n; i += blockDim.x) {
            dst[i] = src[i];
        }
    } else {
        for (uint32_t i = tid; i < n; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

// GGML_CUDA_H2D_ASYNC (plan 2P.4, default on): a flushed batch is not waited for on the host. The batch's staging is a
// ring of GGML_CUDA_H2D_SLOTS slots (a slot is reused once its scatter's event completed), and the next graph of the
// thread on that device waits for the scatter's event on its own stream (ggml_cuda_h2d_wait_pending) before it starts.
// Every other reader of the inputs runs on the once stream, after the scatter, as before. 0: one slot, host sync.
static constexpr int GGML_CUDA_H2D_SLOTS = 4;
static bool ggml_cuda_h2d_async() {
    static const bool on = !getenv("GGML_CUDA_H2D_ASYNC") || atoi(getenv("GGML_CUDA_H2D_ASYNC")) != 0;
    return on;
}

struct ggml_cuda_h2d_batch_state {
    int    depth = 0;
    void * h_mem[GGML_CUDA_MAX_DEVICES]   = {};   // the current slot's
    void * d_mem[GGML_CUDA_MAX_DEVICES]   = {};
    int    n_descs[GGML_CUDA_MAX_DEVICES] = {};
    size_t used[GGML_CUDA_MAX_DEVICES]    = {};
    bool   oom[GGML_CUDA_MAX_DEVICES]     = {};
    void *      h_slot[GGML_CUDA_MAX_DEVICES][GGML_CUDA_H2D_SLOTS]    = {};
    void *      d_slot[GGML_CUDA_MAX_DEVICES][GGML_CUDA_H2D_SLOTS]    = {};
    cudaEvent_t ev[GGML_CUDA_MAX_DEVICES][GGML_CUDA_H2D_SLOTS]        = {};
    bool        ev_used[GGML_CUDA_MAX_DEVICES][GGML_CUDA_H2D_SLOTS]   = {};
    int         slot[GGML_CUDA_MAX_DEVICES]                           = {};
    cudaEvent_t pending[GGML_CUDA_MAX_DEVICES]                        = {};   // the last scatter not waited for
};
static thread_local ggml_cuda_h2d_batch_state g_h2d_batch;

static bool ggml_cuda_h2d_batch_ensure(int device) {
    if (g_h2d_batch.h_mem[device] && g_h2d_batch.d_mem[device]) {
        return true;
    }
    if (g_h2d_batch.oom[device]) {
        return false;
    }
    ggml_cuda_set_device(device);
    const size_t total = GGML_CUDA_H2D_DESC_BYTES + GGML_CUDA_H2D_STAGE_BYTES;
    const int n_slots = ggml_cuda_h2d_async() ? GGML_CUDA_H2D_SLOTS : 1;
    for (int s = 0; s < n_slots; ++s) {
        void * h = nullptr;
        void * d = nullptr;
#if defined(GGML_USE_HIP)
        if (hipHostMalloc(&h, total, hipHostMallocMapped | hipHostMallocPortable) != hipSuccess ||
            hipHostGetDevicePointer(&d, h, 0) != hipSuccess) {
            if (h) { (void) hipHostFree(h); }
            (void) hipGetLastError();
            g_h2d_batch.oom[device] = true;
            return false;
        }
#else
        if (cudaHostAlloc(&h, total, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
            if (h) { (void) cudaFreeHost(h); }
            (void) cudaGetLastError();
            g_h2d_batch.oom[device] = true;
            return false;
        }
#endif
        if (n_slots > 1 && cudaEventCreateWithFlags(&g_h2d_batch.ev[device][s], cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            g_h2d_batch.oom[device] = true;
            return false;
        }
        g_h2d_batch.h_slot[device][s] = h;
        g_h2d_batch.d_slot[device][s] = d;
    }
    g_h2d_batch.slot[device]  = 0;
    g_h2d_batch.h_mem[device] = g_h2d_batch.h_slot[device][0];
    g_h2d_batch.d_mem[device] = g_h2d_batch.d_slot[device][0];
    return true;
}

static void ggml_cuda_h2d_batch_flush_dev(int device) {
    const int n = g_h2d_batch.n_descs[device];
    if (n <= 0) {
        return;
    }
    std::atomic_thread_fence(std::memory_order_release);
    cudaStream_t st = ggml_cuda_once_stream(device);
    if (!st) {
        st = cudaStreamPerThread;
    }
    k_ggml_cuda_h2d_scatter<<<n, 256, 0, st>>>(
        (const ggml_cuda_h2d_desc *) g_h2d_batch.d_mem[device],
        (const char *) g_h2d_batch.d_mem[device] + GGML_CUDA_H2D_DESC_BYTES,
        n);
    CUDA_CHECK(cudaGetLastError());
    const int s = g_h2d_batch.slot[device];
    if (ggml_cuda_h2d_async() && g_h2d_batch.ev[device][s]) {
        CUDA_CHECK(cudaEventRecord(g_h2d_batch.ev[device][s], st));
        g_h2d_batch.ev_used[device][s] = true;
        g_h2d_batch.pending[device]    = g_h2d_batch.ev[device][s];
        // the next slot, once the scatter that last read it is done (four flushes ago: long since, as a rule)
        const int s1 = (s + 1) % GGML_CUDA_H2D_SLOTS;
        if (g_h2d_batch.ev_used[device][s1]) {
            CUDA_CHECK(cudaEventSynchronize(g_h2d_batch.ev[device][s1]));
        }
        g_h2d_batch.slot[device]  = s1;
        g_h2d_batch.h_mem[device] = g_h2d_batch.h_slot[device][s1];
        g_h2d_batch.d_mem[device] = g_h2d_batch.d_slot[device][s1];
    } else {
        CUDA_CHECK(cudaStreamSynchronize(st));
    }
    g_h2d_batch.n_descs[device] = 0;
    g_h2d_batch.used[device] = 0;
}

// before work on the device's compute stream that may read inputs of this thread's last flush (a graph)
static void ggml_cuda_h2d_wait_pending(ggml_backend_cuda_context * ctx) {
    cudaEvent_t & ev = g_h2d_batch.pending[ctx->device];
    if (ev) {
        CUDA_CHECK(cudaStreamWaitEvent(ctx->stream(), ev, 0));
        ev = nullptr;
    }
}

void ggml_backend_cuda_h2d_batch_begin(void) {
    static const bool on = !getenv("GGML_CUDA_H2D_BATCH") || atoi(getenv("GGML_CUDA_H2D_BATCH")) != 0;
    if (on) {
        ++g_h2d_batch.depth;
    }
}

void ggml_backend_cuda_h2d_batch_end(void) {
    if (g_h2d_batch.depth > 0 && --g_h2d_batch.depth == 0) {
        for (int dev = 0; dev < GGML_CUDA_MAX_DEVICES; ++dev) {
            if (g_h2d_batch.n_descs[dev] > 0) {
                ggml_cuda_h2d_batch_flush_dev(dev);
            }
        }
    }
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
    ggml_cuda_h2d_batch_flush_dev(ctx->device);

    ggml_cuda_memset_by_kernel((char *) tensor->data + offset, value, size, ctx->device);
}

// hipMemcpy2DAsync copies zeros from a memory-mapped file on Windows: one copy per row there (elsewhere the pageable
// sources go through the bounce buffer before this)
static cudaError_t ggml_cuda_memcpy_2d_h2d_async(void * dst, size_t dpitch, const void * src, size_t spitch,
        size_t width, size_t height, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    // hipMemcpy2DAsync rejects pitch 0 (ROCclr reads it literally, CUDA reads it as contiguous) and copies
    // zeros from mmap'ed files on Windows: resolve pitch 0 to the width and copy per row
    const size_t dp = dpitch ? dpitch : width;
    const size_t sp = spitch ? spitch : width;
    for (size_t i = 0; i < height; i++) {
        const cudaError_t err = cudaMemcpyAsync((char *) dst + i*dp, (const char *) src + i*sp, width, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) {
            return err;
        }
    }
    return cudaSuccess;
#else
    return cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, cudaMemcpyHostToDevice, stream);
#endif
}

// A source that starts inside host memory registered with the GPU and runs past it: the expert cache registers the
// model's mapping by whole pages (an expert tensor's range rounded outwards, the arena's too), which takes in the first or
// last bytes of a neighbour tensor, and ROCm then refuses the copy's size (invalid argument). Seen when --fit leaves such
// a neighbour on the CPU and the scheduler copies it to the GPU at every graph (two slots: the shared expert's weights of
// a layer, Avalon#66). Copied through a pinned staging buffer then, a chunk at a time, on the caller's stream, which
// set_tensor synchronizes anyway.
static cudaError_t ggml_cuda_h2d_staged(void * dst, const void * src, size_t size, int device, cudaStream_t st) {
    constexpr size_t chunk = 16u << 20;
    static std::mutex mu;
    static void * buf[GGML_CUDA_MAX_DEVICES] = {};   // never freed: at exit, the runtime may be gone first
    std::lock_guard<std::mutex> lock(mu);
    if (!buf[device] && cudaMallocHost(&buf[device], chunk) != cudaSuccess) {
        buf[device] = nullptr;
        return cudaErrorInvalidValue;
    }
    for (size_t off = 0; off < size; off += chunk) {
        const size_t n = std::min(chunk, size - off);
        memcpy(buf[device], (const char *) src + off, n);
        cudaError_t err = cudaMemcpyAsync((char *) dst + off, buf[device], n, cudaMemcpyHostToDevice, st);
        if (err == cudaSuccess) {
            err = cudaStreamSynchronize(st);
        }
        if (err != cudaSuccess) {
            return err;
        }
    }
    return cudaSuccess;
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
    const int dev = ctx->device;
    if (g_h2d_batch.depth > 0 && size > 0 && size <= GGML_CUDA_H2D_MAX_SINGLE && ggml_cuda_h2d_batch_ensure(dev)) {
        size_t off = (g_h2d_batch.used[dev] + 15u) & ~(size_t) 15u;
        if (g_h2d_batch.n_descs[dev] >= GGML_CUDA_H2D_MAX_DESCS || off + size > GGML_CUDA_H2D_STAGE_BYTES) {
            ggml_cuda_h2d_batch_flush_dev(dev);
            off = 0;
        }
        memcpy((char *) g_h2d_batch.h_mem[dev] + GGML_CUDA_H2D_DESC_BYTES + off, data, size);
        ((ggml_cuda_h2d_desc *) g_h2d_batch.h_mem[dev])[g_h2d_batch.n_descs[dev]++] = {
            (char *) tensor->data + offset, (uint32_t) off, (uint32_t) size
        };
        g_h2d_batch.used[dev] = off + size;
        return;
    }
    ggml_cuda_h2d_batch_flush_dev(dev);

    cudaStream_t st = ggml_cuda_once_stream(dev);
    cudaError_t err = cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, st);
    if (err == cudaErrorInvalidValue && size > 0) {
        (void) cudaGetLastError();
        static bool said = false;
        if (!said) {
            said = true;
            GGML_LOG_INFO("%s: %s copied through a pinned staging buffer (its host source runs past memory registered with "
                    "the GPU)\n", __func__, tensor->name);
        }
        err = ggml_cuda_h2d_staged((char *) tensor->data + offset, data, size, ctx->device, st);
    }
    CUDA_CHECK(err);
    CUDA_CHECK(cudaStreamSynchronize(st));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
    ggml_cuda_h2d_batch_flush_dev(ctx->device);

    cudaStream_t st = ggml_cuda_once_stream(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    // GGML_CUDA_HEAD_PRUNE: the LM head in planes reads back as its Q8_0 rows
    if (tensor->type == GGML_TYPE_Q8_0) {
        ggml_cuda_head_prune_fix_get(tensor, data, offset, size);
    }
}

// Batched multi-slice D2H / H2D state transfer for fragmented unified KV caches (prompt_save / prompt_load).
// Uses per-device double-buffered mapped pinned staging (0 extra VRAM) with 1-launch grid-stride GPU
// gather/scatter for fragmented runs and SDMA cudaMemcpyAsync for large contiguous runs, overlapped across TP GPUs.
static __global__ void k_ggml_cuda_h2d_scatter_grid(
        const ggml_cuda_h2d_desc * __restrict__ descs,
        const char * __restrict__ stage,
        int n_descs) {
    const uint32_t tid = threadIdx.x;
    for (int idx = blockIdx.x; idx < n_descs; idx += gridDim.x) {
        const ggml_cuda_h2d_desc d = descs[idx];
        char * dst = (char *) d.dst;
        const char * src = stage + d.off;
        const uint32_t n = d.size;
        if ((((uintptr_t) dst | (uintptr_t) src) & 15u) == 0u) {
            const uint32_t n16 = n >> 4;
            for (uint32_t i = tid; i < n16; i += blockDim.x) {
                ((int4 *) dst)[i] = ((const int4 *) src)[i];
            }
            for (uint32_t i = (n16 << 4) + tid; i < n; i += blockDim.x) {
                dst[i] = src[i];
            }
        } else {
            for (uint32_t i = tid; i < n; i += blockDim.x) {
                dst[i] = src[i];
            }
        }
    }
}

static __global__ void k_ggml_cuda_d2h_gather_grid(
        const ggml_cuda_h2d_desc * __restrict__ descs,
        char * __restrict__ stage,
        int n_descs) {
    const uint32_t tid = threadIdx.x;
    for (int idx = blockIdx.x; idx < n_descs; idx += gridDim.x) {
        const ggml_cuda_h2d_desc d = descs[idx];
        const char * src = (const char *) d.dst;
        char * dst = stage + d.off;
        const uint32_t n = d.size;
        if ((((uintptr_t) dst | (uintptr_t) src) & 15u) == 0u) {
            const uint32_t n16 = n >> 4;
            for (uint32_t i = tid; i < n16; i += blockDim.x) {
                ((int4 *) dst)[i] = ((const int4 *) src)[i];
            }
            for (uint32_t i = (n16 << 4) + tid; i < n; i += blockDim.x) {
                dst[i] = src[i];
            }
        } else {
            for (uint32_t i = tid; i < n; i += blockDim.x) {
                dst[i] = src[i];
            }
        }
    }
}

namespace {
constexpr int    GGML_CUDA_SIO_SLOTS       = 2;
constexpr int    GGML_CUDA_SIO_MAX_DESCS   = 16384;
constexpr size_t GGML_CUDA_SIO_DESC_BYTES  = (size_t) GGML_CUDA_SIO_MAX_DESCS * sizeof(ggml_cuda_h2d_desc);
constexpr size_t GGML_CUDA_SIO_STAGE_BYTES = 8u << 20;

struct ggml_cuda_state_io_dev {
    std::mutex  mu;
    bool        oom = false;
    void      * h_desc[GGML_CUDA_SIO_SLOTS]  = {};
    void      * d_desc[GGML_CUDA_SIO_SLOTS]  = {};
    void      * h_stage[GGML_CUDA_SIO_SLOTS] = {};
    void      * d_stage[GGML_CUDA_SIO_SLOTS] = {};
    cudaEvent_t ev[GGML_CUDA_SIO_SLOTS]      = {};
};

static ggml_cuda_state_io_dev g_state_io[GGML_CUDA_MAX_DEVICES];

static bool ggml_cuda_state_io_ensure(int device, ggml_cuda_state_io_dev & st) {
    if (st.h_stage[0] && st.h_stage[1]) {
        return true;
    }
    if (st.oom) {
        return false;
    }
    ggml_cuda_set_device(device);
    const size_t total = GGML_CUDA_SIO_DESC_BYTES + GGML_CUDA_SIO_STAGE_BYTES;
    for (int s = 0; s < GGML_CUDA_SIO_SLOTS; ++s) {
        void * h = nullptr;
        void * d = nullptr;
#if defined(GGML_USE_HIP)
        if (hipHostMalloc(&h, total, hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable) != hipSuccess ||
            hipHostGetDevicePointer(&d, h, 0) != hipSuccess) {
            if (h) { (void) hipHostFree(h); }
            (void) hipGetLastError();
            st.oom = true;
            return false;
        }
#else
        if (cudaHostAlloc(&h, total, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
            if (h) { (void) cudaFreeHost(h); }
            (void) cudaGetLastError();
            st.oom = true;
            return false;
        }
#endif
        if (cudaEventCreateWithFlags(&st.ev[s], cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            st.oom = true;
            return false;
        }
        st.h_desc[s]  = h;
        st.d_desc[s]  = d;
        st.h_stage[s] = (char *) h + GGML_CUDA_SIO_DESC_BYTES;
        st.d_stage[s] = (char *) d + GGML_CUDA_SIO_DESC_BYTES;
    }
    return true;
}

struct ggml_cuda_sio_item {
    void * dev_ptr;
    void * host_ptr;
    size_t size;
};

static bool ggml_cuda_state_io_run_dev(int dev, const std::vector<ggml_cuda_sio_item> & items, bool is_get) {
    ggml_cuda_state_io_dev & st_dev = g_state_io[dev];
    std::lock_guard<std::mutex> lk(st_dev.mu);
    if (!ggml_cuda_state_io_ensure(dev, st_dev)) {
        return false;
    }
    ggml_cuda_set_device(dev);
    cudaStream_t stream = ggml_cuda_once_stream(dev);

    struct host_unpack {
        void   * host_ptr;
        uint32_t off;
        uint32_t size;
    };
    std::vector<host_unpack> unpack[GGML_CUDA_SIO_SLOTS];
    bool inflight[GGML_CUDA_SIO_SLOTS] = { false, false };

    int      slot  = 0;
    int      n_cur = 0;
    uint32_t u_cur = 0;

    auto wait_slot = [&](int s) {
        if (!inflight[s]) {
            return;
        }
        CUDA_CHECK(cudaEventSynchronize(st_dev.ev[s]));
        inflight[s] = false;
        if (is_get && !unpack[s].empty()) {
            std::atomic_thread_fence(std::memory_order_acquire);
            const char * src_base = (const char *) st_dev.h_stage[s];
            for (const auto & u : unpack[s]) {
                memcpy(u.host_ptr, src_base + u.off, u.size);
            }
            unpack[s].clear();
        }
    };

    auto launch_slot = [&](int s, int n_d) {
        if (n_d <= 0) {
            return;
        }
        auto * hd = (ggml_cuda_h2d_desc *) st_dev.h_desc[s];
        // Use hardware SDMA cudaMemcpyAsync when the slot holds a small number of large contiguous
        // slices (e.g. Mamba-2/GDN recurrent state tensors or large contiguous KV runs >= 64 KiB);
        // use the 1-launch grid-stride GPU gather/scatter kernel for fragmented multi-slice KV caches.
        bool all_large = (n_d <= 16);
        if (all_large) {
            for (int k = 0; k < n_d; ++k) {
                if (hd[k].size < (64u << 10)) {
                    all_large = false;
                    break;
                }
            }
        }
        if (all_large) {
            char * stage = (char *) st_dev.h_stage[s];
            for (int k = 0; k < n_d; ++k) {
                if (is_get) {
                    CUDA_CHECK(cudaMemcpyAsync(stage + hd[k].off, hd[k].dst, hd[k].size, cudaMemcpyDeviceToHost, stream));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(hd[k].dst, stage + hd[k].off, hd[k].size, cudaMemcpyHostToDevice, stream));
                }
            }
        } else {
            std::atomic_thread_fence(std::memory_order_release);
            const int blocks = std::min(n_d, 1024);
            if (is_get) {
                k_ggml_cuda_d2h_gather_grid<<<blocks, 256, 0, stream>>>(
                    (const ggml_cuda_h2d_desc *) st_dev.d_desc[s], (char *) st_dev.d_stage[s], n_d);
            } else {
                k_ggml_cuda_h2d_scatter_grid<<<blocks, 256, 0, stream>>>(
                    (const ggml_cuda_h2d_desc *) st_dev.d_desc[s], (const char *) st_dev.d_stage[s], n_d);
            }
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaEventRecord(st_dev.ev[s], stream));
        inflight[s] = true;
    };

    for (const auto & it : items) {
        size_t rem = it.size;
        size_t pos = 0;
        while (rem > 0) {
            const uint32_t chunk = (uint32_t) std::min(rem, GGML_CUDA_SIO_STAGE_BYTES);
            const uint32_t off   = (u_cur + 15u) & ~15u;
            if (n_cur >= GGML_CUDA_SIO_MAX_DESCS || (size_t) off + chunk > GGML_CUDA_SIO_STAGE_BYTES) {
                launch_slot(slot, n_cur);
                slot ^= 1;
                wait_slot(slot);
                n_cur = 0;
                u_cur = 0;
            }
            const uint32_t off2 = (u_cur + 15u) & ~15u;
            auto * hd = (ggml_cuda_h2d_desc *) st_dev.h_desc[slot];
            hd[n_cur++] = { (char *) it.dev_ptr + pos, off2, chunk };
            if (is_get) {
                unpack[slot].push_back({ (char *) it.host_ptr + pos, off2, chunk });
            } else {
                memcpy((char *) st_dev.h_stage[slot] + off2, (const char *) it.host_ptr + pos, chunk);
            }
            u_cur = off2 + chunk;
            pos += chunk;
            rem -= chunk;
        }
    }

    if (n_cur > 0) {
        launch_slot(slot, n_cur);
    }
    wait_slot(0);
    wait_slot(1);
    if (!is_get) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    return true;
}

static bool ggml_backend_cuda_batch_transfer_impl(const ggml_cuda_tensor_copy_desc * descs, size_t n, bool is_get) {
    const char * ev_batch = getenv("GGML_CUDA_BATCH_STATE_IO");
    const bool enabled = !ev_batch || !ev_batch[0] || atoi(ev_batch) != 0;
    if (!enabled || !descs || n == 0) {
        return false;
    }
    std::vector<ggml_cuda_sio_item> per_dev[GGML_CUDA_MAX_DEVICES];
    std::vector<size_t> fallback_idx;
    size_t total_cuda_bytes = 0;

    for (size_t i = 0; i < n; ++i) {
        const auto & d = descs[i];
        if (!d.tensor || d.size == 0) {
            continue;
        }
        ggml_backend_buffer_t buf = d.tensor->view_src ? d.tensor->view_src->buffer : d.tensor->buffer;
        if (!buf || !ggml_backend_buffer_is_cuda(buf)) {
            fallback_idx.push_back(i);
            continue;
        }
        auto * bctx = (ggml_backend_cuda_buffer_context *) buf->context;
        const int dev = bctx->device;
        if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
            fallback_idx.push_back(i);
            continue;
        }
        per_dev[dev].push_back({ (char *) d.tensor->data + d.offset, d.host_ptr, d.size });
        total_cuda_bytes += d.size;
    }

    std::vector<int> active_devs;
    for (int dev = 0; dev < GGML_CUDA_MAX_DEVICES; ++dev) {
        if (!per_dev[dev].empty()) {
            // Flush thread-local H2D scatter batch and pre-init per-device once_stream on calling thread
            // before spawning device workers.
            ggml_cuda_h2d_batch_flush_dev(dev);
            (void) ggml_cuda_once_stream(dev);
            active_devs.push_back(dev);
        }
    }

    bool ok_all = true;
    if (active_devs.size() > 1 && total_cuda_bytes >= (1u << 20)) {
        std::vector<std::thread> workers;
        std::vector<char> ok_vec(active_devs.size(), 1);
        workers.reserve(active_devs.size() - 1);
        for (size_t k = 1; k < active_devs.size(); ++k) {
            const int dev = active_devs[k];
            workers.emplace_back([&, k, dev]() {
                if (!ggml_cuda_state_io_run_dev(dev, per_dev[dev], is_get)) {
                    ok_vec[k] = 0;
                }
            });
        }
        if (!ggml_cuda_state_io_run_dev(active_devs[0], per_dev[active_devs[0]], is_get)) {
            ok_vec[0] = 0;
        }
        for (auto & t : workers) {
            t.join();
        }
        for (char v : ok_vec) {
            if (!v) { ok_all = false; }
        }
    } else {
        for (int dev : active_devs) {
            if (!ggml_cuda_state_io_run_dev(dev, per_dev[dev], is_get)) {
                ok_all = false;
                break;
            }
        }
    }

    if (!ok_all) {
        return false;
    }

    for (size_t idx : fallback_idx) {
        const auto & d = descs[idx];
        if (is_get) {
            ggml_backend_tensor_get(d.tensor, d.host_ptr, d.offset, d.size);
        } else {
            ggml_backend_tensor_set(d.tensor, d.host_ptr, d.offset, d.size);
        }
    }
    const char * ev_verify = getenv("GGML_CUDA_BATCH_STATE_IO_VERIFY");
    if (ev_verify && atoi(ev_verify) != 0) {
        size_t n_bad = 0;
        size_t tot_bytes = 0;
        std::vector<uint8_t> ref;
        for (size_t i = 0; i < n; ++i) {
            const auto & d = descs[i];
            if (!d.tensor || d.size == 0) {
                continue;
            }
            tot_bytes += d.size;
            ref.resize(d.size);
            ggml_backend_tensor_get(d.tensor, ref.data(), d.offset, d.size);
            if (memcmp(ref.data(), d.host_ptr, d.size) != 0) {
                if (n_bad < 5) {
                    size_t first_diff = 0;
                    const uint8_t * hp = (const uint8_t *) d.host_ptr;
                    while (first_diff < d.size && ref[first_diff] == hp[first_diff]) {
                        ++first_diff;
                    }
                    fprintf(stderr, "[state-io] MISMATCH is_get=%d desc=%zu/%zu tensor=%s off=%zu size=%zu first_diff=%zu ref=0x%02x got=0x%02x\n",
                            (int) is_get, i, n, d.tensor->name, d.offset, d.size, first_diff, ref[first_diff], hp[first_diff]);
                }
                ++n_bad;
            }
        }
        fprintf(stderr, "[state-io] VERIFY is_get=%d descs=%zu bytes=%zu mismatches=%zu\n",
                (int) is_get, n, tot_bytes, n_bad);
    }
    return true;
}
} // namespace

bool ggml_backend_cuda_batch_get_tensors(const ggml_cuda_tensor_copy_desc * descs, size_t n) {
    return ggml_backend_cuda_batch_transfer_impl(descs, n, /*is_get=*/ true);
}

bool ggml_backend_cuda_batch_set_tensors(const ggml_cuda_tensor_copy_desc * descs, size_t n) {
    return ggml_backend_cuda_batch_transfer_impl(descs, n, /*is_get=*/ false);
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
    ggml_cuda_h2d_batch_flush_dev(ctx->device);

    cudaStream_t st = ggml_cuda_once_stream(ctx->device);
    CUDA_CHECK(ggml_cuda_memcpy_2d_h2d_async(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    ggml_cuda_h2d_batch_flush_dev(ctx->device);

    cudaStream_t st = ggml_cuda_once_stream(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
}

#if defined(GGML_USE_HIP)
static bool ggml_cuda_host_copy_by_kernel(void * dst, const void * src, size_t size, bool to_host, cudaStream_t stream, bool force = false);
#endif
static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        ggml_cuda_h2d_batch_flush_dev(src_ctx->device);
        ggml_cuda_h2d_batch_flush_dev(dst_ctx->device);
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            // the runtime's peer copy stages through host memory on the SDMA ring, whose one command
            // lane a prefill's expert fills can hold for good (Avalon issue #1, with and without
            // GGML_CUDA_P2P): two plain DMAs through pinned host memory instead, each on its device's
            // own stream. On HIP each hop goes by a kernel on the compute engine: a DMA queued behind
            // the ring's held lane never runs (the host then waits in its sync for good)
            static std::mutex mu;
            static void * host = nullptr;
            static size_t host_bytes = 0;
#if defined(GGML_USE_HIP)
            static cudaStream_t hop[GGML_CUDA_MAX_DEVICES] = {};
#endif
            const size_t nbytes = ggml_nbytes(src);
            std::lock_guard<std::mutex> lock(mu);
            if (host_bytes < nbytes) {
                if (host) {
                    (void) cudaFreeHost(host);
                    host = nullptr;
                    host_bytes = 0;
                }
                cudaError_t err = nbytes <= (size_t) 1 << 30 ? cudaMallocHost(&host, nbytes) : cudaErrorMemoryAllocation;
                if (err == cudaSuccess) {
                    host_bytes = nbytes;
                } else {
                    (void) cudaGetLastError();
                    host = nullptr;
                }
            }
            if (!host) {
                return false;
            }
#if defined(GGML_USE_HIP)
            const auto hop_copy = [&](int device, bool to_host, void * d, const void * s) -> bool {
                ggml_cuda_set_device(device);
                cudaStream_t & st = hop[device];
                if (!st && ggml_cuda_stream_create(&st, hipStreamDefault) != hipSuccess) {
                    (void) cudaGetLastError();
                    st = nullptr;
                }
                if (!st) {
                    return false;
                }
                if (!ggml_cuda_host_copy_by_kernel(d, s, nbytes, to_host, st)) {
                    CUDA_CHECK(cudaMemcpyAsync(d, s, nbytes, to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, st));
                }
                CUDA_CHECK(cudaStreamSynchronize(st));
                return true;
            };
            return hop_copy(src_ctx->device, true, host, src->data) &&
                   hop_copy(dst_ctx->device, false, dst->data, host);
#else
            ggml_cuda_set_device(src_ctx->device);
            CUDA_CHECK(cudaMemcpyAsync(host, src->data, nbytes, cudaMemcpyDeviceToHost, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            ggml_cuda_set_device(dst_ctx->device);
            CUDA_CHECK(cudaMemcpyAsync(dst->data, host, nbytes, cudaMemcpyHostToDevice, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            return true;
#endif
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    ggml_cuda_h2d_batch_flush_dev(ctx->device);

    ggml_cuda_memset_by_kernel(ctx->dev_ptr, value, buffer->size, ctx->device);
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    // a node its fusion never writes (ggml_backend_cuda_graph_optimize): a stub; computed after all, it takes memory of
    // its own (ggml_cuda_elided_rescue)
    if (tensor->flags & GGML_TENSOR_FLAG_ELIDED) {
        if (ggml_nbytes(tensor) < 256 && getenv("GGML_CUDA_ELIDED_SMALL_LOG")) {   // diagnostic
            fprintf(stderr, "ELIDED_SMALL %s %s [%ld %ld %ld %ld] %zu bytes\n", ggml_op_name(tensor->op), tensor->name, (long) tensor->ne[0],
                    (long) tensor->ne[1], (long) tensor->ne[2], (long) tensor->ne[3], ggml_nbytes(tensor));
        }
        return std::min<size_t>(256, ggml_nbytes(tensor));   // (never more than the node: ggml_backend_buft_get_alloc_size asserts it)
    }
    // a node its backend writes at half its precision (ggml_backend_cuda_graph_optimize): the first half of its bytes;
    // written in full after all, it takes memory of its own too
    if (tensor->flags & GGML_TENSOR_FLAG_HALF) {
        return ggml_cuda_half_bytes(tensor);
    }
    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Compute buffers that borrow from the MoE cache.
//
// During a prefill the cache is bypassed, so its memory can host the compute buffer of
// the graph instead of being idle; the memory goes back to the cache when the buffer is
// freed. The buffer type keeps the name of the normal CUDA type, so every
// ggml_backend_buft_is_cuda check still holds, and only allocation differs. If the cache
// cannot lend, the normal allocation is used.
struct ggml_backend_cuda_borrowed_buffer_type_context {
    int device;
    void * session;
    ggml_backend_t backend;
    std::string name;
};

static size_t ggml_backend_cuda_borrowed_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    // the cache lends contiguous runs: ask ggml-alloc for chunks it can serve, the largest piece the device lends now
    // (the bands: all of the slab's free room, a graph's buffer in one chunk; pools apart: 1 GiB at most, see
    // moe_cache_largest_lend), rounded down to 64 MiB, 64 MiB at least (a single larger tensor keeps a chunk of its
    // own: ggml-alloc never splits a tensor). It was 256 MiB at least: on a card whose pools lend 173 MiB at most
    // (RTX 3060 Ti, Qwen4-35B-A3B) every chunk went to cudaMalloc, 255 MiB a prompt ubatch, 768 MiB at the reserve.
    // GGML_SCHED_BORROW_CHUNK_MB=N: N MiB at most. Chunks of 1 GiB at most
    // with the bands lost up to 400 MiB to placement (tensors of 200 - 670 MiB at a 9536-token ubatch)
    static const size_t max_chunk = [] () -> size_t {
        const char * text = getenv("GGML_SCHED_BORROW_CHUNK_MB");
        const long long value = text && text[0] ? atoll(text) : 0;
        return value > 0 ? (size_t)value << 20 : SIZE_MAX;
    }();
    const auto * ctx = (const ggml_backend_cuda_borrowed_buffer_type_context *) buft->context;
    const size_t lend = ggml_moe_cache.largest_lend ? ggml_moe_cache.largest_lend(ctx->session, ctx->backend) : 0;
    if (lend > 0) {
        const size_t mib64 = (size_t) 64 << 20;
        return std::min(max_chunk, std::max<size_t>(mib64, lend / mib64 * mib64));
    }
    return std::min(max_chunk, (size_t) 1 << 30);
}

static ggml_backend_buffer_t ggml_backend_cuda_borrowed_buffer_type_alloc_buffer(
        ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_borrowed_buffer_type_context * ctx =
        (ggml_backend_cuda_borrowed_buffer_type_context *)buft->context;

    void * ptr = ggml_moe_cache.borrow ? ggml_moe_cache.borrow(ctx->session, ctx->backend, size) : nullptr;
    if (!ptr) {
        return ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_cuda_buffer_type(ctx->device), size);
    }

    ggml_backend_cuda_buffer_context * buf_ctx =
        new ggml_backend_cuda_buffer_context(ctx->device, ptr, /*owned =*/ false);
    buf_ctx->moe_cache_session = ctx->session;
    buf_ctx->moe_cache_backend = ctx->backend;
    return ggml_backend_buffer_init(ggml_backend_cuda_buffer_type(ctx->device),
            ggml_backend_cuda_buffer_interface, buf_ctx, size);
}

static bool ggml_backend_cuda_buffer_lent(ggml_backend_buffer_t buf) {
    return buf && ggml_backend_buffer_is_cuda(buf) && ((ggml_backend_cuda_buffer_context *) buf->context)->moe_cache_session;
}

ggml_backend_buffer_type_t ggml_backend_cuda_borrowed_buffer_type(
        int device, void * session, ggml_backend_t backend) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    ggml_moe_cache.lent = ggml_backend_cuda_buffer_lent;

    static std::vector<ggml_backend_buffer_type *> types;
    for (ggml_backend_buffer_type * type : types) {
        const auto * ctx = (const ggml_backend_cuda_borrowed_buffer_type_context *)type->context;
        if (ctx->device == device && ctx->session == session && ctx->backend == backend) {
            return type;
        }
    }

    ggml_backend_buffer_type_i iface = ggml_backend_cuda_buffer_type_interface;
    iface.alloc_buffer = ggml_backend_cuda_borrowed_buffer_type_alloc_buffer;
    iface.get_max_size = ggml_backend_cuda_borrowed_buffer_type_get_max_size;

    ggml_backend_buffer_type * type = new ggml_backend_buffer_type{
        /* .iface   = */ iface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ new ggml_backend_cuda_borrowed_buffer_type_context{
            device, session, backend, GGML_CUDA_NAME + std::to_string(device)},
    };
    types.push_back(type);
    return type;
}

bool ggml_backend_cuda_borrowed_buffer_type_source(
        ggml_backend_buffer_type_t buft, void ** session, ggml_backend_t * backend) {
    if (!buft || buft->iface.alloc_buffer != ggml_backend_cuda_borrowed_buffer_type_alloc_buffer) {
        return false;
    }
    const auto * ctx = (const ggml_backend_cuda_borrowed_buffer_type_context *)buft->context;
    *session = ctx->session;
    *backend = ctx->backend;
    return true;
}

static ggml_backend_buffer_t ggml_backend_cuda_transient_buffer_alloc(
        ggml_backend_t backend, void * session, size_t size) {
    if (!backend || !ggml_backend_is_cuda(backend) || !session || size == 0 || !ggml_moe_cache.borrow_transient) {
        return nullptr;
    }
    const int device = ((ggml_backend_cuda_context *) backend->context)->device;
    void * ptr = ggml_moe_cache.borrow_transient(session, device, size);
    if (!ptr) {
        return nullptr;
    }
    ggml_backend_cuda_buffer_context * buf_ctx =
        new ggml_backend_cuda_buffer_context(device, ptr, /*owned =*/ false);
    buf_ctx->moe_cache_session = session;
    buf_ctx->moe_cache_backend = nullptr;
    return ggml_backend_buffer_init(ggml_backend_cuda_buffer_type(device),
            ggml_backend_cuda_buffer_interface, buf_ctx, size);
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_backends <= 2 && ne < 32768) || (n_backends == 3 && ne < 131072) || (n_backends >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (getenv("GGML_CUDA_NO_PINNED") != nullptr) {
        return nullptr;
    }

    void * ptr = nullptr;
#if defined(GGML_USE_HIP)
    hipError_t err = hipHostMalloc(&ptr, size, hipHostMallocMapped | hipHostMallocPortable);
#else
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
#endif
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

static size_t ggml_backend_cuda_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    // very large pinned allocations can fail (e.g. on Windows) and fall back to pageable memory, smaller ones succeed
    return 4ull*1024*1024*1024;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ ggml_backend_cuda_host_buffer_type_get_max_size,
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

// mapped host buffer type: pinned host memory allocated for in-place GPU reads/writes over PCIe
// (e.g. sparse attention K/V cache, where each decode step gathers only a few thousand rows)
static const char * ggml_backend_cuda_mapped_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return ((const std::string *) buft->context)->c_str();
}

static bool ggml_backend_buft_is_cuda_mapped(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_backend_cuda_mapped_buffer_type_name;
}

static void ggml_backend_cuda_mapped_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    if (buffer->context != nullptr) {
        CUDA_CHECK(cudaFreeHost(buffer->context));
    }
}

static ggml_backend_buffer_t ggml_backend_cuda_mapped_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_UNUSED(buft);
    GGML_UNUSED(size);
    return nullptr;
}

static ggml_backend_buffer_type_t ggml_backend_cuda_mapped_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    static ggml_backend_buffer_type ggml_backend_cuda_mapped_buffer_types[GGML_CUDA_MAX_DEVICES];
    static std::string              names[GGML_CUDA_MAX_DEVICES];
    static bool                     initialized = false;

    if (!initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            names[i] = GGML_CUDA_NAME + std::to_string(i) + "_Mapped";
            ggml_backend_cuda_mapped_buffer_types[i] = {
                /* .iface    = */ {
                    /* .get_name            = */ ggml_backend_cuda_mapped_buffer_type_name,
                    /* .alloc_buffer        = */ ggml_backend_cuda_mapped_buffer_type_alloc_buffer,
                    /* .alloc_buffer_n      = */ NULL,
                    /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
                    /* .get_max_size        = */ NULL,
                    /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
                    /* .get_alloc_size_n    = */ NULL,
                    /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
                },
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ &names[i],
            };
        }
        initialized = true;
    }

    return &ggml_backend_cuda_mapped_buffer_types[device];
}

ggml_backend_buffer_t ggml_backend_cuda_mapped_buffer_alloc(int device, size_t size) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    GGML_UNUSED(size);
    GGML_UNUSED(ggml_backend_cuda_mapped_buffer_type);
    GGML_UNUSED(ggml_backend_cuda_mapped_buffer_free_buffer);
    return nullptr;
#else
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    const char * env_register = getenv("GGML_CUDA_REGISTER_HOST");
    if (getenv("GGML_CUDA_NO_PINNED") != nullptr || (env_register != nullptr && atoi(env_register) == 0)) {
        return nullptr;
    }

    void * ptr = nullptr;
    if (size > 0) {
        ggml_cuda_set_device(device);
#if defined(GGML_USE_HIP)
        hipError_t err = hipHostMalloc(&ptr, size, hipHostMallocMapped | hipHostMallocPortable);
#else
        cudaError_t err = cudaHostAlloc(&ptr, size, cudaHostAllocMapped | cudaHostAllocPortable);
#endif
        if (err != cudaSuccess || ptr == nullptr) {
            (void) cudaGetLastError();
            GGML_LOG_WARN("%s: failed to allocate %.2f MiB of mapped host memory on device %d: %s\n", __func__,
                    size / 1024.0 / 1024.0, device, cudaGetErrorString(err));
            return nullptr;
        }

        // kernels receive tensor->data directly, so the device pointer must equal the host pointer (UVA)
        void * dev_ptr = nullptr;
        if (cudaHostGetDevicePointer(&dev_ptr, ptr, 0) != cudaSuccess || dev_ptr != ptr) {
            (void) cudaGetLastError();
            GGML_LOG_WARN("%s: device %d cannot use host address %p directly (dev=%p); freeing\n", __func__,
                    device, ptr, dev_ptr);
            (void) cudaFreeHost(ptr);
            return nullptr;
        }
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft    = ggml_backend_cuda_mapped_buffer_type(device);
    buffer->context = ptr;
    buffer->iface.free_buffer = ggml_backend_cuda_mapped_buffer_free_buffer;

    return buffer;
#endif
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

// What ggml_cuda_mul_mat_cublas_impl converts, in a scratch (GGML_SCHED_SCRATCH_SRC) when the scheduler
// gave one, else in pool memory: src0 and src1 in the compute type, and the output when it is not F32.
struct cublas_scratch_layout {
    size_t src0 = 0;
    size_t src1 = 0;
    size_t dst  = 0;
    size_t size = 0;
};

static bool ggml_cuda_cublas_prefer_f32_output(ggml_type compute_type, int cc) {
    if (compute_type == GGML_TYPE_F16) {
        // F16 inputs accumulated in F32 by the tensor cores, F32 written directly (as Strata's prefill GEMMs): on NVIDIA by
        // default (GGML_CUDA_CUBLAS_F16_ACC32=0: F16 accumulation and an F16 output converted); not under HIP, where
        // rocBLAS halves the prefill with it on the 7900 XT (=1 to force it)
        static const bool acc32 = getenv("GGML_CUDA_CUBLAS_F16_ACC32") ? atoi(getenv("GGML_CUDA_CUBLAS_F16_ACC32")) != 0 :
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
            false;
#else
            true;
#endif
        return acc32 || cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    }
    if (compute_type == GGML_TYPE_BF16) {
        return !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }
    return false;
}

static cublas_scratch_layout ggml_cuda_cublas_scratch_get_layout(const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * dst, ggml_type compute_type, int cc) {
    const size_t ts = ggml_type_size(compute_type);
    cublas_scratch_layout l;
    // src1 first: the products of a group sharing the scratch (the same activation) find its conversion at offset 0
    if (src1->type != compute_type) {
        l.src1 = l.size; l.size += GGML_PAD(ggml_nelements(src1)*ts, 256);
    }
    if (src0->type != compute_type) {
        l.src0 = l.size; l.size += GGML_PAD(ggml_nelements(src0)*ts, 256);
    }
    if (compute_type != GGML_TYPE_F32 && !ggml_cuda_cublas_prefer_f32_output(compute_type, cc)) {
        l.dst = l.size; l.size += GGML_PAD(ggml_nelements(dst)*ts, 256);
    }
    return l;
}

// the key of the conversion of src1 a cuBLAS product makes (ggml_cuda_add_mmq_scratch groups the products with the
// same one, the first converts); a key no other node has when there is nothing to convert
static void ggml_cuda_cublas_src1_key(const ggml_tensor * src1, const ggml_tensor * dst, ggml_type compute_type,
        int64_t key[GGML_CUDA_MMQ_SCRATCH_KEY]) {
    for (int i = 0; i < GGML_CUDA_MMQ_SCRATCH_KEY; i++) {
        key[i] = 0;
    }
    // GGML_CUDA_CUBLAS_SHARE=0: every product converts src1 itself (to compare)
    static const bool share = !getenv("GGML_CUDA_CUBLAS_SHARE") || atoi(getenv("GGML_CUDA_CUBLAS_SHARE")) != 0;
    if (src1->type == compute_type || !share) {
        key[0] = -(int64_t) (intptr_t) dst;
        return;
    }
    key[0] = (int64_t) (intptr_t) src1->data;
    key[1] = -1 - (int64_t) compute_type;   // never an mmq key's ids pointer
    for (int i = 0; i < 4; i++) {
        key[2 + i] = src1->ne[i];
        key[6 + i] = (int64_t) src1->nb[i];
    }
    key[10] = (int64_t) src1->type;
}

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / sizeof(float);
    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const cublas_scratch_layout scratch_l = ggml_cuda_cublas_scratch_get_layout(src0, src1, dst, compute_type, cc);
    const ggml_tensor * scratch_t = dst->src[GGML_SCHED_SCRATCH_SRC];
    char * scratch = scratch_l.size > 0 && scratch_t && scratch_t->data && ggml_nbytes(scratch_t) >= scratch_l.size ?
        (char *) scratch_t->data : nullptr;
    const auto conv_buf = [&](ggml_cuda_pool_alloc<cuda_t> & pool_alloc, size_t off, int64_t n) -> cuda_t * {
        return scratch ? (cuda_t *) (scratch + off) : pool_alloc.alloc(n);
    };

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    // the F16 (or BF16) image of src1 left in this scratch by the previous product of its group (q / k / v, gate and
    // up of the same activation): converted once
    int64_t src1_key[GGML_CUDA_MMQ_SCRATCH_KEY];
    ggml_cuda_cublas_src1_key(src1, dst, compute_type, src1_key);
    const bool src1_reuse = scratch && src1->type != compute_type && ctx.mmq_scratch_last == scratch_t &&
        memcmp(ctx.mmq_scratch_key, src1_key, sizeof(src1_key)) == 0;
    ctx.mmq_scratch_last = scratch ? scratch_t : nullptr;
    memcpy(ctx.mmq_scratch_key, src1_key, sizeof(src1_key));

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        cuda_t * src0_conv = conv_buf(src0_alloc, scratch_l.src0, ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_conv, ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_conv, ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_conv;
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        cuda_t * src1_conv = conv_buf(src1_alloc, scratch_l.src1, ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            if (!src1_reuse) {
                ggml_cuda_f16_image_lost(dst, src1);
                convert_func(src1->data, src1_conv, ggml_nelements(src1), main_stream);
            }
            // GGML_CUDA_F16_IMAGE_CHECK=1 (diagnostic, synchronizes: with GGML_CUDA_DISABLE_GRAPHS=1): a src1 image found in
            // the scratch (left by the group's previous product or written by the producer, ggml_cuda_f16_image_target)
            // compared with a conversion made now
            static const bool img_check = getenv("GGML_CUDA_F16_IMAGE_CHECK") != nullptr;
            if (img_check && src1_reuse && sizeof(cuda_t) == 2) {
                const int64_t n = ggml_nelements(src1);
                ggml_cuda_pool_alloc<cuda_t> ref(ctx.pool(), n);
                convert_func(src1->data, ref.get(), n, main_stream);
                std::vector<uint16_t> a(n), b(n);
                CUDA_CHECK(cudaMemcpyAsync(a.data(), src1_conv, n*2, cudaMemcpyDeviceToHost, main_stream));
                CUDA_CHECK(cudaMemcpyAsync(b.data(), ref.get(), n*2, cudaMemcpyDeviceToHost, main_stream));
                CUDA_CHECK(cudaStreamSynchronize(main_stream));
                int64_t bad = 0;
                for (int64_t k = 0; k < n; k++) bad += a[k] != b[k];
                static int64_t n_checked = 0, n_bad = 0;
                n_checked++; n_bad += bad != 0;
                fprintf(stderr, "F16_IMAGE_CHECK %s (%s): %lld / %lld differ; products %lld, with differences %lld\n", dst->name,
                        src1->name, (long long) bad, (long long) n, (long long) n_checked, (long long) n_bad);
            }
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            if (!src1_reuse) {
                ggml_cuda_f16_image_lost(dst, src1);
                convert_func(src1->data, src1_conv, ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            }
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_conv;
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const bool prefer_f32_output = ggml_cuda_cublas_prefer_f32_output(compute_type, cc);

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_ptr = (char *) conv_buf(dst_temp, scratch_l.dst, ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda((const cuda_t *) dst_ptr, dst_ddf, ne_dst, main_stream);
    }
}

// the type ggml_cuda_mul_mat_cublas computes in
static ggml_type ggml_cuda_cublas_compute_type(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    const ggml_prec prec = (ggml_prec) ggml_get_op_params_i32(dst, 0);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }
    // src1 that may not be converted below F32
    if ((ggml_prec) ggml_get_op_params_i32(dst, 3) == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    return compute_type;
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_type compute_type = ggml_cuda_cublas_compute_type(src0, src1, dst, cc);
    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
            }
            return;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_scale = nullptr,
                                          const ggml_tensor * ffn_gate_scale = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;
    const bool has_scale = ffn_up_scale != nullptr || ffn_gate_scale != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }
    if (has_scale && (!ffn_up_scale || !ffn_gate_scale)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_bias_src   = has_scale ? ffn_up_scale   : ffn_up;
    const ggml_tensor * ffn_gate_bias_src = has_scale ? ffn_gate_scale : ffn_gate;
    const ggml_tensor * ffn_up_out        = has_bias ? ffn_up_bias     : ffn_up_bias_src;
    const ggml_tensor * ffn_gate_out      = has_bias ? ffn_gate_bias   : ffn_gate_bias_src;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_scale) {
        if (ffn_up_scale->op != GGML_OP_MUL || ffn_gate_scale->op != GGML_OP_MUL) {
            return false;
        }
        const bool up_has_mm   = ffn_up_scale->src[0] == ffn_up || ffn_up_scale->src[1] == ffn_up;
        const bool gate_has_mm = ffn_gate_scale->src[0] == ffn_gate || ffn_gate_scale->src[1] == ffn_gate;
        if (!up_has_mm || !gate_has_mm) {
            return false;
        }
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up_bias_src || ffn_up_bias->src[1] == ffn_up_bias_src;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate_bias_src || ffn_gate_bias->src[1] == ffn_gate_bias_src;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up_bias_src || ffn_gate_bias->src[0] != ffn_gate_bias_src) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (!ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }
    const bool same_w_type = (ffn_up->src[0]->type == ffn_gate->src[0]->type) &&
                             ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0]);
    if (!same_w_type) {
        // Allow heterogeneous dynamic-quant (gate, up) pairs when handled by Planar64 quant-wmma fused SwiGLU.
        const int dev = ggml_cuda_get_device();
        if (has_bias || has_scale || !is_mul_mat ||
                !ggml_cuda_quant_wmma_glu_applies(ggml_cuda_info().devices[dev].cc, dev,
                    ffn_gate->src[0], ffn_up->src[0], ffn_up->src[1], glu)) {
            return false;
        }
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0->type, cc, warp_size, src0->ne, src0->nb, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    bool use_mul_mat_vec_q = ggml_is_quantized(src0->type) && !bad_padding_clear && src1->type == GGML_TYPE_F32 &&
                             dst->type == GGML_TYPE_F32 && src1->ne[1] <= MMVQ_MAX_BATCH_SIZE;

    // fusion is not universally faster on Pascal
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (cc <= GGML_CUDA_CC_PASCAL) {
        return false;
    }
    // GGML_CUDA_HEAD_PRUNE: the head in planes is read by its own kernels only
    if (src0->type == GGML_TYPE_Q8_0 && ggml_cuda_head_prune_planar(src0)) {
        return false;
    }
    // up to MMVQ_MAX_BATCH_SIZE columns (the kernel fuses the gate and the GLU for each), as many as one matrix of
    // a few tokens; not batched products
    if (tensor->op == GGML_OP_MUL_MAT && (!ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) || dst->ne[2] != 1 || dst->ne[3] != 1)) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > ggml_cuda_mmid_mmvq_max(src0->type, cc)) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT && src0->type == GGML_TYPE_Q8_0 &&
            ggml_cuda_q8_planar_lookup(ggml_cuda_get_device(), src0->data, nullptr)) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT && src0->type == GGML_TYPE_Q4_K &&
            ggml_cuda_q4k_planar_lookup(ggml_cuda_get_device(), src0->data, nullptr)) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT &&
            (ggml_cuda_quant_wmma_planar_lookup(ggml_cuda_get_device(), src0->data, nullptr) ||
             ggml_cuda_quant_wmma_decode_applies(cc, ggml_cuda_get_device(), src0, src1, dst))) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    // routed experts in host memory (the MoE expert cache): their block is the hosted MoE block's (gate, up, glu, down
    // in a row), which this fusion would break by moving the shared expert between the glu and the down projection
    if (!ggml_backend_buft_is_cuda(up->src[0]->buffer->buft)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// the kernel ggml_cuda_mul_mat computes dst with: the same answer before the graph is allocated (for the
// scheduler's scratch) and when it runs; a src0 without a buffer yet (an input copied from another backend,
// a result) will be in the compute buffer
enum ggml_cuda_mul_mat_path {
    GGML_CUDA_MM_FWHT,           // a Hadamard src0: the FWHT kernel, or the path without it if it declines
    GGML_CUDA_MM_MMVF,
    GGML_CUDA_MM_MMVF_T,         // a transposed vector: MMVF with src0 and src1 swapped
    GGML_CUDA_MM_MMF,
    GGML_CUDA_MM_MMVQ,
    GGML_CUDA_MM_MMQ,
    GGML_CUDA_MM_CUBLAS,
    GGML_CUDA_MM_Q8_0_F32,       // src1 that may not be converted below F32 (ggml_prec_set_src), small batch
    GGML_CUDA_MM_Q8_0_F16,       // src1 that may not be converted below F16, small batch
};

static ggml_cuda_mul_mat_path ggml_cuda_mul_mat_get_path(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int device,
        bool fwht = true) {
    GGML_TENSOR_BINARY_OP_LOCALS

    if (fwht && ggml_cuda_op_mul_mat_use_fwht(dst)) {
        return GGML_CUDA_MM_FWHT;
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = src0->buffer ?
        ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
            && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src :
        ggml_nbytes(src0) != ggml_backend_buft_get_alloc_size(ggml_backend_cuda_buffer_type(device), src0) && src0->view_src;
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return GGML_CUDA_MM_CUBLAS;
    }

    // src1 may not be converted below F32 or F16 (ggml_prec_set_src): MMVQ and MMQ would quantize it, cuBLAS
    // computes in F32 (asked) or F16. BF16 weights take the same kernels when they can (the hyper-connection
    // products, fused or not, compute the same numbers), MMVF otherwise (src1 in F32)
    const ggml_prec prec_src1 = (ggml_prec) ggml_get_op_params_i32(dst, 3);
    if (ggml_is_quantized(src0->type) && prec_src1 == GGML_PREC_F32) {
        return ggml_cuda_mul_mat_q8_0_f32_supported(src0, src1, dst) ? GGML_CUDA_MM_Q8_0_F32 : GGML_CUDA_MM_CUBLAS;
    }
    if (ggml_is_quantized(src0->type) && prec_src1 == GGML_PREC_F16) {
        return ggml_cuda_mul_mat_q8_0_f16_supported(src0, src1, dst) ? GGML_CUDA_MM_Q8_0_F16 : GGML_CUDA_MM_CUBLAS;
    }
    if (src0->type == GGML_TYPE_BF16 && prec_src1 == GGML_PREC_F32 && ggml_cuda_mul_mat_q8_0_f32_supported(src0, src1, dst)) {
        return GGML_CUDA_MM_Q8_0_F32;
    }
    if (src0->type == GGML_TYPE_BF16 && prec_src1 == GGML_PREC_F16 && ggml_cuda_mul_mat_q8_0_f16_supported(src0, src1, dst)) {
        return GGML_CUDA_MM_Q8_0_F16;
    }

    const int cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    if (ggml_cuda_should_use_mmvf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11)) {
        // The custom F16 vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        return GGML_CUDA_MM_MMVF;
    }
    // A transposed vector can still use MMVQ (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1->type, cc, warp_size, src1->ne, src1->nb, /*ne11 =*/ 1)) {
        return GGML_CUDA_MM_MMVF_T;
    }
    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        return GGML_CUDA_MM_MMF;
    }
    if (ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        return GGML_CUDA_MM_MMVQ;
    }
    // the dense Q8_0 products of at least 512 columns (the prefill's) by cuBLAS on NVIDIA, the weights converted to F16
    // (A4000, 19k prefill: 794 -> 908 t/s with F16 accumulation, perplexity within its error); MMQ under HIP, as fast as
    // the best of rocBLAS on the 7900 XT. GGML_CUDA_DENSE_CUBLAS=N: from N columns, 0: never
    static const int64_t dense_cublas = getenv("GGML_CUDA_DENSE_CUBLAS") ? atoll(getenv("GGML_CUDA_DENSE_CUBLAS")) :
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
        0;
#else
        512;
#endif
    if (dense_cublas > 0 && src0->type == GGML_TYPE_Q8_0 && ne11 >= dense_cublas) {
        return GGML_CUDA_MM_CUBLAS;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        return GGML_CUDA_MM_MMQ;
    }
    return GGML_CUDA_MM_CUBLAS;
}

// The image of an activation written by the kernel that produces it, in the scratch of the products that read it: the
// F16 (or BF16) conversion that cuBLAS reads, or the q8_1 quantization that MMQ reads, both at offset 0 of the scratch
// (ggml_cuda_mul_mat_cublas_impl converts src1 there, ggml_cuda_mul_mat_q quantizes it there). The conversion (a read
// of the F32 activation and a write of its image) is skipped, the producer writes the image along with its result: one
// copy per activation, made once, shared by the products of the group. The prompt's products: the hyper-connection
// norm (10240 values per token, read by the down product; 4090, 131k: 646 us per norm, 0.85 s of conversions), the
// streams' mix (DSV4_HC_PRE, read by q/k/v and the like, or the BF16 router), the gated norm of the GDN output. Here
// the products whose src1 a node can image: the cuBLAS path computing in F16 or BF16, or MMQ with Q8_0 weights (the
// D4 layout), src1 2D, contiguous and of the producer's size. q8_ok: the producer writes whole blocks of 32 by whole
// warps (each caller's condition). GGML_CUDA_F16_IMAGE=0: the products convert it themselves (to compare).
static bool ggml_cuda_f16_image_enabled() {
    static const bool on = !getenv("GGML_CUDA_F16_IMAGE") || atoi(getenv("GGML_CUDA_F16_IMAGE")) != 0;
    return on;
}

// A product about to convert (or quantize) its src1 although a producer of it was given the group's scratch to write
// the image there (ggml_cuda_add_mmq_scratch's image_producer): the kernel that ran in the producer's place did not write
// it. It happened once silently (e917e6e53: a new fused kernel took the place of the hc norm, the image's writer, and
// 0.8 s of conversions came back at 131k on a 4090): now said once per producer (an INFO line), whatever fused it.
// The producer is src1's root or a node at most two sources above it (the RMS_NORM under a MUL by the weights, under
// a MUL by a sigmoid), the node that holds the scratch as its own source.
void ggml_cuda_f16_image_lost(const ggml_tensor * dst, const ggml_tensor * src1) {
    // GGML_CUDA_F16_IMAGE_TRACE=1 (diagnostic): every conversion / quantization of a product's src1, with its size and
    // whether a scratch (a group) was there, to find the activations no producer images
    static const bool trace = getenv("GGML_CUDA_F16_IMAGE_TRACE") != nullptr;
    if (trace) {
        const ggml_tensor * root = src1->view_src ? src1->view_src : src1;
        GGML_LOG_INFO("F16_CONVERT %s <- %s (%s, producer %s) %lld x %lld, scratch %d\n", dst->name, src1->name, root->name,
                ggml_op_desc(root), (long long) src1->ne[0], (long long) ggml_nrows(src1),
                dst->src[GGML_SCHED_SCRATCH_SRC] != nullptr);
    }
    const ggml_tensor * scratch_t = dst->src[GGML_SCHED_SCRATCH_SRC];
    if (!ggml_cuda_f16_image_enabled() || scratch_t == nullptr) {
        return;
    }
    const ggml_tensor * root = src1->view_src ? src1->view_src : src1;
    const ggml_tensor * cand[7] = { root };
    int n = 1;
    for (int a = 0; a < 2; a++) {
        const ggml_tensor * s1 = root->src[a];
        if (s1 == nullptr) {
            continue;
        }
        cand[n++] = s1;
        for (int b = 0; b < 2; b++) {
            if (s1->src[b]) {
                cand[n++] = s1->src[b];
            }
        }
    }
    for (int k = 0; k < n; k++) {
        const ggml_tensor * p = cand[k];
        if (p == dst || p->src[GGML_SCHED_SCRATCH_SRC] != scratch_t) {
            continue;
        }
        static std::mutex mu;
        static std::unordered_set<std::string> said;
        std::string stem = p->name;
        const size_t dash = stem.rfind('-');
        if (dash != std::string::npos && dash + 1 < stem.size() && isdigit((unsigned char) stem[dash + 1])) {
            stem.resize(dash);
        }
        const std::string key = std::string(ggml_op_desc(p)) + " " + stem;
        std::lock_guard<std::mutex> lock(mu);
        if (said.insert(key).second) {
            GGML_LOG_INFO("%s: %s %s should have written the image of %s for %s, which converts it (a fusion took its place?)\n",
                    __func__, ggml_op_desc(p), p->name, src1->name, dst->name);
        }
        return;
    }
}

bool ggml_cuda_dense_f16_applies(int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
size_t ggml_cuda_dense_f16_min_bytes(const ggml_tensor * src0);
void ggml_cuda_dense_f16(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, char * w16, size_t w16_bytes,
        cudaStream_t stream, const void * x16 = nullptr, const ggml_cuda_dense_f16_res * res = nullptr);
bool ggml_cuda_dense_f16_image_applies(int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

// WP 5.2 (GGML_CUDA_ROUTER_F16_PAIR=1): FP16-pair split WMMA router gate for FP32 prefill weights
bool ggml_cuda_router_f16_pair_applies(int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
size_t ggml_cuda_router_f16_pair_min_bytes(const ggml_tensor * src0);
void ggml_cuda_router_f16_pair(int device, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        char * scratch, size_t scratch_bytes, cudaStream_t stream);

// the image a product of out can read (ggml_cuda_img_kind), -1: none
static int ggml_cuda_f16_image_kind(const ggml_tensor * mm, const ggml_tensor * out, int device) {
    if (mm->op != GGML_OP_MUL_MAT || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out)) {
        return -1;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * root = src1->view_src ? src1->view_src : src1;
    if (root != out || src1->view_offs != 0 || src1->type != GGML_TYPE_F32 || !ggml_is_contiguously_allocated(src1) ||
            ggml_nelements(src1) != ggml_nelements(out)) {
        return -1;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    switch (ggml_cuda_mul_mat_get_path(src0, src1, mm, device)) {
        case GGML_CUDA_MM_CUBLAS: {
            // the gate products of the gated delta net read the F32 activation themselves (gdn-ab.cu)
            if (ggml_cuda_dense_f16_applies(cc, src0, src1, mm) || ggml_cuda_gdn_ab_applies(cc, mm)) {
                return -1;
            }
            const ggml_type t = ggml_cuda_cublas_compute_type(src0, src1, mm, cc);
            return t == GGML_TYPE_F16 ? GGML_CUDA_IMG_F16 : t == GGML_TYPE_BF16 ? GGML_CUDA_IMG_BF16 : -1;
        }
        case GGML_CUDA_MM_MMQ: {
            // the FP16 product (dense-f16.cu), planar Q8_0 / Q4_K, universal quant-wmma prefill, or pruned LM head read the F32/q8_1 activation themselves: no image
            if (ggml_cuda_dense_f16_applies(cc, src0, src1, mm) ||
                    (src0->type == GGML_TYPE_Q8_0 &&
                        (ggml_cuda_q8_planar_lookup(device, src0->data, nullptr) || ggml_cuda_head_prune_planar(src0))) ||
                    (src0->type == GGML_TYPE_Q4_K && ggml_cuda_q4k_planar_lookup(device, src0->data, nullptr)) ||
                    ggml_cuda_quant_wmma_planar_lookup(device, src0->data, nullptr) ||
                    ggml_cuda_quant_wmma_prefill_applies(cc, device, src0, src1, mm)) {
                return -1;
            }
            int64_t key[GGML_CUDA_MMQ_SCRATCH_KEY];
            const bool ok = mmq_get_q8_1_ds_layout(src0->type, cc) == MMQ_Q8_1_DS_LAYOUT_D4 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
                src1->ne[0] % MATRIX_ROW_PADDING == 0 && ggml_cuda_mmq_scratch_size(mm, cc, key) > 0;
            return ok ? GGML_CUDA_IMG_Q8_1_D4 : -1;
        }
        default:
            return -1;
    }
}

static bool ggml_cuda_f16_image_product(const ggml_tensor * mm, const ggml_tensor * out, int device) {
    return ggml_cuda_f16_image_kind(mm, out, device) >= 0;
}

// at the producer node i (writing out): where to write the image, none if nowhere. The scratch is the producer's own
// source (ggml_cuda_add_mmq_scratch gave it the products' scratch), live from it to the last product: nothing in between
// writes there. *mm_out: the first product of the group, whose key ggml_cuda_f16_image_written records
static ggml_cuda_img ggml_cuda_f16_image_target(const ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
        const ggml_tensor * out, const ggml_tensor ** mm_out, const bool q8_ok, bool * small = nullptr) {
    const ggml_tensor * scratch_t = cgraph->nodes[i]->src[GGML_SCHED_SCRATCH_SRC];
    if (small) {
        *small = false;
    }
    if (!ggml_cuda_f16_image_enabled() || scratch_t == nullptr || scratch_t->data == nullptr) {
        static int said = 0;
        if (getenv("GGML_CUDA_HC_XN_LOG") && (out->flags & GGML_TENSOR_FLAG_HALF) && said < 12) {
            said++;
            GGML_LOG_INFO("no image for %s: its producer %s has %s\n", out->name, cgraph->nodes[i]->name, scratch_t ? "a scratch without memory" : "no scratch");
        }
        return {};
    }
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 16; j++) {
        const ggml_tensor * mm = cgraph->nodes[j];
        if (mm->op != GGML_OP_MUL_MAT || mm->src[GGML_SCHED_SCRATCH_SRC] != scratch_t) {
            continue;
        }
        const int kind = ggml_cuda_f16_image_kind(mm, out, ctx.device);
        const size_t need = kind == GGML_CUDA_IMG_Q8_1_D4 ? (size_t) ggml_nelements(out) / 128 * 144 :
                                                            (size_t) ggml_nelements(out) * sizeof(half);
        // a scratch reserved for the FP16 weight of the down only (ggml_cuda_hc_down16_planned_scratch): no room for the
        // q8_1 image, which the caller must not write (it takes the streams' FP16 image, or nothing)
        const bool too_small = ggml_nbytes(scratch_t) < need;
        if (kind < 0 || (kind == GGML_CUDA_IMG_Q8_1_D4 && !q8_ok) ||
                (too_small && !(small && kind == GGML_CUDA_IMG_Q8_1_D4 && (out->flags & GGML_TENSOR_FLAG_HALF)))) {
            // DIAGNOSTIC GGML_CUDA_HC_XN_LOG=1: why a prompt batch's producer gets no image
            static int said = 0;
            if (getenv("GGML_CUDA_HC_XN_LOG") && (out->flags & GGML_TENSOR_FLAG_HALF) && said < 12) {
                said++;
                GGML_LOG_INFO("no image for %s: product %s (%s weight [%lld %lld]), kind %d, q8 ok %d, scratch %zu bytes for %zu, half %d\n",
                    out->name, mm->name, ggml_type_name(mm->src[0]->type), (long long) mm->src[0]->ne[0], (long long) mm->src[0]->ne[1], kind,
                    (int) q8_ok, ggml_nbytes(scratch_t), need, (int) ((out->flags & GGML_TENSOR_FLAG_HALF) != 0));
            }
            return {};
        }
        if (small) {
            *small = too_small;
        }
        *mm_out = mm;
        ggml_cuda_img img;
        img.p    = scratch_t->data;
        img.kind = kind;
        img.ne10 = mm->src[1]->ne[0];
        img.ne11 = mm->src[1]->ne[1];
        return img;
    }
    if (getenv("GGML_CUDA_HC_XN_LOG") && (out->flags & GGML_TENSOR_FLAG_HALF)) {
        std::string next;
        for (int j = i + 1; j < cgraph->n_nodes && j <= i + 16; j++) {
            const ggml_tensor * mm = cgraph->nodes[j];
            if (mm->op == GGML_OP_MUL_MAT) {
                const ggml_tensor * sc = mm->src[GGML_SCHED_SCRATCH_SRC];
                next += std::string(" ") + mm->name + ":" + (sc ? std::to_string(ggml_nbytes(sc)) : std::string("none")) + (sc == scratch_t ? "=" : "");
            }
        }
        GGML_LOG_INFO("no image for %s: no product on the producer's scratch (%zu bytes) among the next 16 nodes:%s\n", out->name,
            ggml_nbytes(scratch_t), next.c_str());
    }
    return {};
}

// an image written by a kernel fused from node first to node last, at first's launch, into the scratch of one of the later
// nodes: ggml-alloc makes that scratch live from its own node only, so it may still hold a tensor the fused nodes read or
// write (the block output and the residual, which die at hc_post, given to the RMS_NORM's scratch): no image then, the
// products convert their src1 themselves
// The gate chain the producers start with (SCALE, UNARY, SCALE at first .. first + 2: the gate of hc_post) is computed
// inside the kernel from the chain's raw input, which stays tested: its three outputs are never read nor written. The
// walk's placement frees them at hc_post and may give their memory to the products' scratch, born at the RMS_NORM
// (1 Dec.: node_88 at the scratch's offset in the first batch of 8 348 tokens, -ub 9536, the image refused, the
// normalized streams reserved at half computed whole outside the buffer, 326 MiB, then out of memory)
static ggml_cuda_img ggml_cuda_f16_image_if_free(const ggml_cgraph * cgraph, int first, int last, const ggml_cuda_img & img,
        const ggml_tensor * out, const size_t cap = SIZE_MAX) {
    if (!img.p) {
        return img;
    }
    const size_t n  = std::min(cap, img.kind == GGML_CUDA_IMG_Q8_1_D4 ? (size_t) ggml_nelements(out) / 128 * 144 :
                                                                         (size_t) ggml_nelements(out) * sizeof(half));
    const char * a0 = (const char *) img.p, * a1 = a0 + n;
    const auto overlaps = [&](const ggml_tensor * t) {
        if (t == nullptr || t->data == nullptr) {
            return false;
        }
        const char * b0 = (const char *) t->data, * b1 = b0 + ggml_cuda_nbytes_own(t);
        return a0 < b1 && b0 < a1;
    };
    static const bool trace = getenv("GGML_CUDA_F16_IMAGE_TRACE") != nullptr;
    const bool gate_chain = first + 3 <= last && cgraph->nodes[first]->op == GGML_OP_SCALE && cgraph->nodes[first + 1]->op == GGML_OP_UNARY &&
        cgraph->nodes[first + 2]->op == GGML_OP_SCALE && cgraph->nodes[first + 3]->op == GGML_OP_DSV4_HC_POST;
    for (int j = first; j <= last; j++) {
        const ggml_tensor * t = cgraph->nodes[j];
        for (int s = -1; s < GGML_SCHED_SCRATCH_SRC; s++) {
            const ggml_tensor * u = s < 0 ? t : t->src[s];
            if (gate_chain && u && (u == cgraph->nodes[first] || u == cgraph->nodes[first + 1] || u == cgraph->nodes[first + 2])) {
                continue;
            }
            if (overlaps(u)) {
                if (trace) {
                    fprintf(stderr, "F16_IMAGE_TRACE %s: no image, its scratch holds %s (read or written by the fused nodes)\n",
                            out->name, u->name);
                    fprintf(stderr, "F16_IMAGE_TRACE   image [%p, +%zu) cap %zu kind %d; node %d %s (%s) src %d: %s %s [%p, +%zu) view_src %s flags %d; fused %d..%d:",
                            img.p, n, cap, img.kind, j, t->name, ggml_op_name(t->op), s, u->name, ggml_op_name(u->op), u->data, ggml_cuda_nbytes_own(u),
                            u->view_src ? u->view_src->name : "-", (int) u->flags, first, last);
                    for (int q = first; q <= last; q++) {
                        fprintf(stderr, " %d:%s(%s)", q, cgraph->nodes[q]->name, ggml_op_name(cgraph->nodes[q]->op));
                    }
                    {
                        const auto off = [](const ggml_tensor * x) -> long long {
                            if (!x || !x->buffer) return -1;
                            return (long long) ((const char *) x->data - (const char *) ggml_backend_buffer_get_base(x->buffer));
                        };
                        const ggml_tensor * sc = nullptr;
                        for (int q = first; q <= last && !sc; q++) {
                            if (cgraph->nodes[q]->src[GGML_SCHED_SCRATCH_SRC] && cgraph->nodes[q]->src[GGML_SCHED_SCRATCH_SRC]->data == img.p) sc = cgraph->nodes[q]->src[GGML_SCHED_SCRATCH_SRC];
                        }
                        fprintf(stderr, "\nF16_IMAGE_TRACE   offsets in their buffer: %s %lld (buffer %p), scratch %s %lld (buffer %p, %zu bytes)",
                            u->name, off(u), (void *) u->buffer, sc ? sc->name : "?", off(sc), sc ? (void *) sc->buffer : nullptr, sc ? ggml_nbytes(sc) : 0);
                    }
                    fprintf(stderr, "\n");
                }
                return {};
            }
        }
    }
    return img;
}

// after the producer's launch: the products of mm's group find their src1 converted (their reuse test)
static void ggml_cuda_f16_image_written(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_cuda_img & img) {
    int64_t key[GGML_CUDA_MMQ_SCRATCH_KEY];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (img.kind == GGML_CUDA_IMG_Q8_1_D4) {
        ggml_cuda_mmq_scratch_size(mm, cc, key);
    } else {
        ggml_cuda_cublas_src1_key(mm->src[1], mm, ggml_cuda_cublas_compute_type(mm->src[0], mm->src[1], mm, cc), key);
    }
    ctx.mmq_scratch_last = mm->src[GGML_SCHED_SCRATCH_SRC];
    memcpy(ctx.mmq_scratch_key, key, sizeof(key));
}

static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    if (ctx.x16_mm == dst) {
        // its activation is an FP16 image (ggml_cuda_hc_down16 checked the product and its scratch): the FP16 product,
        // the weight decoded into the scratch
        const ggml_tensor * scratch_t = dst->src[GGML_SCHED_SCRATCH_SRC];
        ctx.mmq_scratch_last = nullptr;
        ggml_cuda_dense_f16(src0, src1, dst, (char *) scratch_t->data, ggml_nbytes(scratch_t), ctx.stream(), ctx.x16_p,
                ctx.x16_res.x ? &ctx.x16_res : nullptr);
        ctx.x16_mm = nullptr;
        ctx.x16_res = ggml_cuda_dense_f16_res();
        return;
    }

    // F2.2: Any non-fused reader of an in-place repacked HC Q8_0 weight (prefill or unfused small batch)
    ggml_cuda_hc_repack_info hc_ri;
    if (src0->type == GGML_TYPE_Q8_0 && ggml_cuda_hc_repack_lookup(ctx.device, src0->data, &hc_ri)) {
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        if (ggml_cuda_dense_f16_applies(cc, src0, src1, dst)) {
            const ggml_tensor * scratch_t = dst->src[GGML_SCHED_SCRATCH_SRC];
            const size_t w16_min = ggml_cuda_dense_f16_min_bytes(src0);
            const bool   in_scratch = scratch_t && scratch_t->data && ggml_nbytes(scratch_t) >= w16_min &&
                (uintptr_t) scratch_t->data % 16 == 0;
            ggml_cuda_pool_alloc<char> w16_pool(ctx.pool());
            const size_t w16_bytes = in_scratch ? ggml_nbytes(scratch_t) : (size_t) ne01*ne00*sizeof(half);
            char * w16 = in_scratch ? (char *) scratch_t->data : w16_pool.alloc(w16_bytes);
            ctx.mmq_scratch_last = nullptr;
            ggml_cuda_dense_f16(src0, src1, dst, w16, w16_bytes, ctx.stream());
            return;
        }
        ggml_cuda_pool_alloc<half> w16_buf(ctx.pool(), (size_t) ne00 * ne01);
        ggml_cuda_hc_dequant_rows_f16(src0->data, hc_ri, 0, ne01, w16_buf.get(), ctx.stream());
        ggml_tensor w16_t = *src0;
        w16_t.type     = GGML_TYPE_F16;
        w16_t.data     = w16_buf.get();
        w16_t.buffer   = nullptr;
        w16_t.view_src = nullptr;
        w16_t.nb[0]    = sizeof(half);
        w16_t.nb[1]    = (size_t) ne00 * sizeof(half);
        w16_t.nb[2]    = (size_t) ne01 * w16_t.nb[1];
        w16_t.nb[3]    = (size_t) ne02 * w16_t.nb[2];
        ctx.mmq_scratch_last = nullptr;
        ggml_cuda_mul_mat(ctx, &w16_t, src1, dst);
        return;
    }

    // GGML_CUDA_HEAD_PRUNE: the LM head in planes, read only by its own kernels
    if (src0->type == GGML_TYPE_Q8_0 && ggml_cuda_head_prune_planar(src0)) {
        ggml_cuda_head_prune_mul_mat(ctx, src0, src1, dst);
        return;
    }

    // Tier 2A (GGML_CUDA_Q8_PLANAR=1): in-place planar Q8_0 decode (direct F32) & on-the-fly LDS WMMA prefill.
    ggml_cuda_q8_planar_info qp_info;
    if (src0->type == GGML_TYPE_Q8_0 && ggml_cuda_q8_planar_lookup(ctx.device, src0->data, &qp_info)) {
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        if (ne11 <= 8 && ggml_cuda_q8_planar_decode_applies(src0, src1, dst, qp_info)) {
            ggml_cuda_q8_planar_decode_f32(ctx.stream(), src0, src1, dst, qp_info);
            return;
        }
        if (ne11 >= 9 && ggml_cuda_q8_planar_prefill_applies(cc, src0, src1, dst, qp_info)) {
            ggml_cuda_q8_planar_prefill_f16(ctx.stream(), src0, src1, dst, qp_info);
            return;
        }
        // Universal safe fallback: decode planar Q8_0 -> F16 temp so no interleaved Q8_0 kernel ever reads it.
        ggml_cuda_pool_alloc<half> w16_buf(ctx.pool(), (size_t) ne00 * ne01);
        ggml_cuda_q8_planar_dequant_f16(ctx.stream(), src0->data, qp_info, w16_buf.get());
        ggml_tensor w16_t = *src0;
        w16_t.type     = GGML_TYPE_F16;
        w16_t.data     = w16_buf.get();
        w16_t.buffer   = nullptr;
        w16_t.view_src = nullptr;
        w16_t.nb[0]    = sizeof(half);
        w16_t.nb[1]    = (size_t) ne00 * sizeof(half);
        w16_t.nb[2]    = (size_t) ne01 * w16_t.nb[1];
        w16_t.nb[3]    = (size_t) ne02 * w16_t.nb[2];
        ctx.mmq_scratch_last = nullptr;
        ggml_cuda_mul_mat(ctx, &w16_t, src1, dst);
        return;
    }

    // In-place 32-row tiled planar Q4_K FP16 WMMA decode (T <= 16) & on-the-fly LDS prefill (T >= 17).
    ggml_cuda_q4k_planar_info q4p_info;
    if (src0->type == GGML_TYPE_Q4_K && ggml_cuda_q4k_planar_lookup(ctx.device, src0->data, &q4p_info)) {
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        if (ne11 <= 16 && ggml_cuda_q4k_planar_decode_applies(cc, src0, src1, dst, q4p_info)) {
            ggml_cuda_q4k_planar_decode_f32(ctx, src0, src1, dst, q4p_info);
            return;
        }
        if (ne11 >= 17 && ggml_cuda_q4k_planar_prefill_applies(cc, src0, src1, dst, q4p_info)) {
            ggml_cuda_q4k_planar_prefill_f16(ctx.stream(), src0, src1, dst, q4p_info);
            return;
        }
        // Universal safe fallback: decode planar Q4_K -> F16 temp so no interleaved Q4_K kernel ever reads it.
        ggml_cuda_pool_alloc<half> w16_buf(ctx.pool(), (size_t) ne00 * ne01);
        ggml_cuda_q4k_planar_dequant_f16(ctx.stream(), src0->data, q4p_info, w16_buf.get());
        ggml_tensor w16_t = *src0;
        w16_t.type     = GGML_TYPE_F16;
        w16_t.data     = w16_buf.get();
        w16_t.buffer   = nullptr;
        w16_t.view_src = nullptr;
        w16_t.nb[0]    = sizeof(half);
        w16_t.nb[1]    = (size_t) ne00 * sizeof(half);
        w16_t.nb[2]    = (size_t) ne01 * w16_t.nb[1];
        w16_t.nb[3]    = (size_t) ne02 * w16_t.nb[2];
        ctx.mmq_scratch_last = nullptr;
        ggml_cuda_mul_mat(ctx, &w16_t, src1, dst);
        return;
    }

    // Universal 28-quant RDNA3/4 FP16 WMMA engine (GGML_CUDA_QUANT_WMMA=1):
    // Tier 1 (25 quants): 64-row 128B-aligned in-place planar decode (T<=16), prefill (T>=17), & safe F16 fallback.
    // Tier 2 (all 28 quants): zero-repack direct-to-WMMA fallback.
    ggml_cuda_quant_wmma_planar_info qwp_info;
    if (ggml_cuda_quant_wmma_planar_lookup(ctx.device, src0->data, &qwp_info)) {
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        if (ne11 <= 16 && ggml_cuda_quant_wmma_decode_applies(cc, ctx.device, src0, src1, dst)) {
            ggml_cuda_quant_wmma_decode_f32(ctx, src0, src1, dst);
            return;
        }
        if (ne11 >= 17 && ggml_cuda_quant_wmma_prefill_applies(cc, ctx.device, src0, src1, dst)) {
            ggml_cuda_quant_wmma_prefill_f16(ctx.stream(), src0, src1, dst);
            return;
        }
        // Universal safe fallback: decode Planar64 -> F16 temp so no interleaved kernel ever reads it.
        ggml_cuda_pool_alloc<half> w16_buf(ctx.pool(), (size_t) ne00 * ne01);
        ggml_cuda_quant_wmma_dequant_f16(ctx.stream(), src0->data, qwp_info, w16_buf.get());
        ggml_tensor w16_t = *src0;
        w16_t.type     = GGML_TYPE_F16;
        w16_t.data     = w16_buf.get();
        w16_t.buffer   = nullptr;
        w16_t.view_src = nullptr;
        w16_t.nb[0]    = sizeof(half);
        w16_t.nb[1]    = (size_t) ne00 * sizeof(half);
        w16_t.nb[2]    = (size_t) ne01 * w16_t.nb[1];
        w16_t.nb[3]    = (size_t) ne02 * w16_t.nb[2];
        ctx.mmq_scratch_last = nullptr;
        ggml_cuda_mul_mat(ctx, &w16_t, src1, dst);
        return;
    }
    if (ggml_cuda_quant_wmma_enabled()) {
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        if (ne11 <= 16 && ggml_cuda_quant_wmma_decode_applies(cc, ctx.device, src0, src1, dst)) {
            ggml_cuda_quant_wmma_decode_f32(ctx, src0, src1, dst);
            return;
        }
        if (ne11 >= 17 && ggml_cuda_quant_wmma_prefill_applies(cc, ctx.device, src0, src1, dst)) {
            ggml_cuda_quant_wmma_prefill_f16(ctx.stream(), src0, src1, dst);
            return;
        }
    }

    // WP 5.2 (GGML_CUDA_ROUTER_F16_PAIR=1): RDNA3/4 FP16-pair WMMA for FP32 MoE router gates during prefill.
    {
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        if (ggml_cuda_router_f16_pair_applies(cc, src0, src1, dst)) {
            const ggml_tensor * scratch_t = dst->src[GGML_SCHED_SCRATCH_SRC];
            const size_t min_bytes = ggml_cuda_router_f16_pair_min_bytes(src0);
            const bool in_scratch = scratch_t && scratch_t->data && ggml_nbytes(scratch_t) >= min_bytes &&
                (uintptr_t) scratch_t->data % 16 == 0;
            ggml_cuda_pool_alloc<char> pair_pool(ctx.pool());
            const size_t pair_bytes = in_scratch ? ggml_nbytes(scratch_t) : (size_t) ne01 * (size_t) ne00 * 2 * sizeof(half);
            char * pair_buf = in_scratch ? (char *) scratch_t->data : pair_pool.alloc(pair_bytes);
            ctx.mmq_scratch_last = nullptr;
            ggml_cuda_router_f16_pair(ctx.device, src0, src1, dst, pair_buf, pair_bytes, ctx.stream());
            return;
        }
    }

    ggml_cuda_mul_mat_path path = ggml_cuda_mul_mat_get_path(src0, src1, dst, ctx.device);
    if (path == GGML_CUDA_MM_FWHT) {
        if (ggml_cuda_op_fwht(ctx, src1, dst)) {
            return;
        }
        path = ggml_cuda_mul_mat_get_path(src0, src1, dst, ctx.device, /*fwht =*/ false);
    }

    switch (path) {
        case GGML_CUDA_MM_FWHT:
            GGML_ABORT("fatal error");
        case GGML_CUDA_MM_MMVF:
            ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
            return;
        case GGML_CUDA_MM_MMVF_T: {
            ggml_tensor dst_vec = *dst;
            dst_vec.ne[0] = ne11;
            dst_vec.ne[1] = 1;
            dst_vec.nb[1] = dst_vec.nb[0]*ne11;
            dst_vec.nb[2] = dst_vec.nb[1];
            dst_vec.nb[3] = dst_vec.nb[1];
            ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
            return;
        }
        case GGML_CUDA_MM_MMF:
            ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
            return;
        case GGML_CUDA_MM_MMVQ:
            ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
            return;
        case GGML_CUDA_MM_MMQ:
            ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
            return;
        case GGML_CUDA_MM_CUBLAS:
            // RDNA3, a prompt batch against BF16 weights: the FP16 product (dense-f16.cu), its FP16 weight in the scratch
            if (ggml_cuda_dense_f16_applies(ggml_cuda_info().devices[ctx.device].cc, src0, src1, dst)) {
                const ggml_tensor * scratch_t = dst->src[GGML_SCHED_SCRATCH_SRC];
                const size_t w16_min = ggml_cuda_dense_f16_min_bytes(src0);
                const bool   in_scratch = scratch_t && scratch_t->data && ggml_nbytes(scratch_t) >= w16_min &&
                    (uintptr_t) scratch_t->data % 16 == 0;
                ggml_cuda_pool_alloc<char> w16_pool(ctx.pool());
                const size_t w16_bytes = in_scratch ? ggml_nbytes(scratch_t) : (size_t) ne01*ne00*sizeof(half);
                char * w16 = in_scratch ? (char *) scratch_t->data : w16_pool.alloc(w16_bytes);
                ctx.mmq_scratch_last = nullptr;
                ggml_cuda_dense_f16(src0, src1, dst, w16, w16_bytes, ctx.stream());
                return;
            }
            ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
            return;
        case GGML_CUDA_MM_Q8_0_F32:
            ggml_cuda_mul_mat_q8_0_f32(ctx, src0, src1, dst);
            return;
        case GGML_CUDA_MM_Q8_0_F16:
            ggml_cuda_mul_mat_q8_0_f16(ctx, src0, src1, dst);
            return;
    }
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return true;
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= ggml_cuda_mmid_mmvq_max(src0->type, cc)) {
                return false;
            }
        } else if (GGML_CUDA_CC_IS_AMD(cc)) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

// the path ggml_cuda_mul_mat_id takes for this node is MMQ (keep in line with it)
bool ggml_cuda_mul_mat_id_uses_mmq(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type) ? dst->ne[2] <= ggml_cuda_mmid_mmvq_max(src0->type, cc) : GGML_CUDA_CC_IS_AMD(cc)) {
            return false;
        }
    }
    return ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2]);
}

static void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    // a prefill reading experts in place: only MMQ reads the table of their addresses (ggml_cuda_moe_prefill_table)
    GGML_ASSERT(!ggml_cuda_moe_prefill_table(src0->data) || ggml_cuda_mul_mat_id_uses_mmq(dst));

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = ggml_cuda_mmid_mmvq_max(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
                    return;
                }
            } else {
                if (GGML_CUDA_CC_IS_AMD(cc)) {
                    ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                    return;
                }
            }
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), ne2 *n_expert_used* ne0*ts_dst_sorted);

    // the stream drained first the way ggml_backend_cuda_synchronize does it: a hosted MoE block or a host rows node (PLE)
    // queued before this node waits for this thread, and a copy to pageable memory blocks inside the runtime without
    // serving them (a deadlock: IQ3_S experts on RDNA2, a prompt's last 5 - 8 tokens after the cached system prompt)
    if (!ggml_cuda_moe_hosted_wait((void *) stream, nullptr, ctx.device)) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= 0 && expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    break;
                }
            }
        }
    }
    GGML_ASSERT(ids_to_sorted_host.size() == size_t(ne_get_rows));

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
        ne10, nb11, nb12, nb13,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
    CUDA_CHECK(cudaGetLastError());

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;
        // MMQ reads its operands from dst (ggml_cuda_mmq_scratch_size): an expert's slice under MMQ's batch limit while
        // the node's tokens are over it (Volta: cuBLAS from 64 tokens, #158) dereferenced a null src[0]
        dst_slice.op     = GGML_OP_MUL_MAT;
        dst_slice.src[0] = &src0_slice;
        dst_slice.src[1] = &src1_slice;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
}

// ggml_mul_mat_id_sum outside the grouped block (mmq.cu): every product into pool memory, then each token's rows
// weighted and summed in the order of its slots by the weighted reduction kernel (the graph's mul and adds)
static void ggml_cuda_mul_mat_id_sum(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids = dst->src[2], * w = dst->src[3];
    const int64_t ne0 = dst->ne[0], nu = ids->ne[0], nt = ids->ne[1];
    ggml_cuda_pool_alloc<float> prod(ctx.pool(), ne0*nu*nt);
    ggml_tensor p = *dst;
    p.ne[1] = nu; p.nb[1] = ne0*sizeof(float); p.nb[2] = p.nb[1]*nu; p.nb[3] = p.nb[2]*nt;
    p.data = prod.get();
    p.src[3] = nullptr;
    p.op_params[GGML_MUL_MAT_ID_SUM_PARAM] = 0;
    ggml_cuda_mul_mat_id(ctx, &p);
    // the graph's weighted reduction kernel (the same arithmetic as the mul and adds it fuses): the same bits
    ggml_cuda_op_moe_weighted_reduction(ctx, &p, nullptr, w, dst, nullptr, nullptr);
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    // rocBLAS loads a Tensile code object on the first gemm of a new shape, via hipModuleLoadData.
    // Two threads doing that at once deadlock: one holds the loader lock inside hsa_executable_freeze
    // while its blit waits, and the other blocks on the same lock. The TP ranks submit together.
    // The exchange waits on the host and must not hold the lock, or the peer could not publish.
    static std::recursive_mutex module_mu;
    std::unique_lock<std::recursive_mutex> module_lock(module_mu, std::defer_lock);
    if (dst->op != GGML_OP_TP_ADD_PEER) {
        module_lock.lock();
    }
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
        case GGML_OP_ADD1: // TODO: more efficient implementation
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
        case GGML_OP_MUL_MAT_ID:
            if (ggml_mul_mat_id_is_sum(dst)) {
                ggml_cuda_mul_mat_id_sum(ctx, dst);
            } else {
                ggml_cuda_mul_mat_id(ctx, dst);
            }
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_DIAG_MASK_INF:
            ggml_cuda_op_diag_mask_inf(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_CONV_DIL:
            ggml_cuda_op_ssm_conv_dil(ctx, dst);
            break;
        case GGML_OP_PLE_MIX:
            ggml_cuda_op_ple_mix(ctx, dst);
            break;
        case GGML_OP_DFLASH_CONV:
            ggml_cuda_op_dflash_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_QSA_SELECT:
            ggml_cuda_op_qsa_select(ctx, dst);
            break;
        case GGML_OP_QSA_DECODE:
            ggml_cuda_op_qsa_decode(ctx, dst);
            break;
        case GGML_OP_TP_ADD_PEER:
            ggml_cuda_op_tp_add_peer(ctx, dst);
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    delete cuda_ctx;
    delete backend;
}

#if defined(GGML_USE_HIP)
// While a graph that waits for a fill of the MoE cache is queued on a compute stream (k_moe_split_wait: the hosted MoE
// dispatcher moves an expert to the GPU and the graph waits for its copy, ggml_backend_cuda_context::split_wait_queued),
// the stream's asynchronous copies to and from pinned host memory are made by a kernel on that stream, not by an SDMA
// engine. ROCr has one command ring per engine for the whole process (amd_gpu_agent.cpp) and a copy that depends on
// earlier work waits in it (a POLL_REGMEM packet, amd_blit_sdma.cpp), holding back every copy behind it. The outputs of
// a graph (logits, MTP hidden states, sampled tokens) are queued right after it, so they wait for its end; the fill it
// waits for could queue behind them in the same ring: a deadlock (seen with the logits, 970 KiB a token, ahead of a fill
// that found no free engine and fell back to engine 0). The kernel runs alone on its stream; reading or writing host
// memory from a kernel slows the kernels of other queues running meanwhile (tests/tlbbench: 3.6 -> 9.3 us), which is
// why the prefill's copies (MTP hidden states, 320 MiB a batch, while the draft computes) keep the engines: made by a
// kernel, the prefill with MTP fell from 1066 to 830 t/s. Up to 16 KiB ROCm uses a kernel already
// (GPU_FORCE_BLIT_COPY_SIZE).
static constexpr size_t ggml_cuda_host_copy_kernel_min = 16 << 10;
static constexpr int    ggml_cuda_host_copy_kernel_blocks = 16;
static inline int ggml_cuda_host_copy_blocks() {
    static const int b = [] {
        const char * e = getenv("GGML_CUDA_HOST_COPY_BLOCKS");
        int v = e ? atoi(e) : 64;
        return v < 16 ? 16 : (v > 128 ? 128 : v);
    }();
    return b;
}
static __global__ void k_ggml_cuda_host_copy(const char * __restrict__ src, char * __restrict__ dst, size_t n) {
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    const size_t t = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t done = 0;
    if ((((uintptr_t) src | (uintptr_t) dst) & 15) == 0) {
        for (size_t i = t; i < n / 16; i += stride) {
            ((int4 *) dst)[i] = ((const int4 *) src)[i];
        }
        done = n / 16 * 16;
    }
    for (size_t i = done + t; i < n; i += stride) {
        dst[i] = src[i];
    }
}
// the device address of pinned host memory, or nullptr (pageable memory: left to cudaMemcpyAsync)
static void * ggml_cuda_pinned_device_ptr(const void * host) {
    hipPointerAttribute_t attr;
    if (hipPointerGetAttributes(&attr, host) != hipSuccess) {
        (void) hipGetLastError();
        return nullptr;
    }
    if (attr.type != hipMemoryTypeHost || !attr.devicePointer) {
        return nullptr;
    }
    return (char *) attr.devicePointer + ((const char *) host - (const char *) attr.hostPointer);
}
// true when the copy was queued; to_host: dst is the host side, else src
// force: bypass the 16 KiB threshold (used when split_wait_queued is true so small copies like 1-token
// t_h_nextn (10 KiB) or GDN conv_state (~12 KiB) never enter ROCr's shared SDMA ring behind k_moe_split_wait).
static bool ggml_cuda_host_copy_by_kernel(void * dst, const void * src, size_t size, bool to_host, cudaStream_t stream, bool force) {
    if (size == 0) {
        return true;
    }
    if (!force && size <= ggml_cuda_host_copy_kernel_min) {
        return false;
    }
    void * dev = ggml_cuda_pinned_device_ptr(to_host ? dst : src);
    if (!dev) {
        return false;
    }
    const int nblocks = size <= ggml_cuda_host_copy_kernel_min ? 1 : ggml_cuda_host_copy_blocks();
    k_ggml_cuda_host_copy<<<nblocks, 256, 0, stream>>>(
        to_host ? (const char *) src : (const char *) dev, to_host ? (char *) dev : (char *) dst, size);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
// rows of width bytes, src's spitch apart, to dst's dpitch apart (src read with its pitch: the experts of a packed
// layer are an entry apart in the file, and an expert copied as if they were contiguous came back as other bytes)
static __global__ void k_ggml_cuda_host_copy_rows(const char * __restrict__ src, char * __restrict__ dst,
                                                  size_t width, size_t spitch, size_t dpitch, size_t rows) {
    const size_t n = rows * width;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const size_t r = i / width;
        const size_t c = i - r * width;
        dst[r * dpitch + c] = src[r * spitch + c];
    }
}

static bool ggml_cuda_host_copy_rows_by_kernel(char * dst, size_t dpitch, const void * src, size_t spitch,
                                               size_t width, size_t height, cudaStream_t stream, bool force = false) {
    const size_t total = width * height;
    if (total == 0) {
        return true;
    }
    if (!force && total <= ggml_cuda_host_copy_kernel_min) {
        return false;
    }
    void * dev = ggml_cuda_pinned_device_ptr(src);
    if (!dev) {
        return false;
    }
    const int nblocks = total <= ggml_cuda_host_copy_kernel_min ? 1 : ggml_cuda_host_copy_blocks();
    const bool flat = height <= 1 || (dpitch == width && spitch == width);
    if (flat) {
        k_ggml_cuda_host_copy<<<nblocks, 256, 0, stream>>>(
            (const char *) dev, dst, total);
    } else {
        k_ggml_cuda_host_copy_rows<<<nblocks, 256, 0, stream>>>(
            (const char *) dev, dst, width, spitch, dpitch, height);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// host memory the runtime does not know, or knows without a device address: pageable
static bool ggml_cuda_host_ptr_pageable(const void * p) {
    hipPointerAttribute_t attr;
    if (hipPointerGetAttributes(&attr, p) != hipSuccess) {
        (void) hipGetLastError();
        return true; // plain host memory (the model file's mapping)
    }
    return attr.type != hipMemoryTypeDevice && !attr.devicePointer;
}

// A pageable host source cannot go to hipMemcpyAsync either: ROCm stages such a copy through
// internal pinned buffers, each chunk waiting for its SDMA completion on the one command ring the
// process shares, and a ring held back by other work never lets it finish (a prefill's experts
// copied from the model file's mapping, multi-card: most experts mapped, not registered, froze
// there for good). The CPU fills a pinned bounce buffer, a kernel moves it: the compute engine,
// never the ring. A slot is free for reuse once its kernel ends, an event on the stream right
// after it; the event is polled through ggml_cuda_moe_hosted_wait, which serves the stream's
// hosted MoE blocks meanwhile (they wait for this thread, and would otherwise hold the kernel,
// and with it every copy after it, back for good)
// WP 6.3: Double-buffered asynchronous pinned bounce ring (2 halves x 4 x 4 MiB = 32 MiB total)
// keeps pinned footprint half as large under Windows WDDM page-lock caps while doubling overlap granularity.
static constexpr size_t ggml_cuda_host_bounce_bytes = 4 << 20;
static constexpr int    ggml_cuda_host_bounce_slots = 8;
struct ggml_cuda_host_bounce {
    char *     host = nullptr; // the slots, pinned
    void *     dev = nullptr;  // the same, as the device sees it
    cudaEvent_t done[ggml_cuda_host_bounce_slots] = {};
    cudaEvent_t entry = nullptr;   // the caller's stream at the call: the kernels start after its earlier work
    cudaStream_t stream = nullptr; // the kernels' own: never a graph, so a slot's event tracks its kernel alone
    std::mutex mu;
    int next = 0; // the slot the next copy takes, round-robin
    int active_slots = ggml_cuda_host_bounce_slots; // steps down to 2 (8 MiB) if Windows page-lock ceiling is tight
};
static ggml_cuda_host_bounce g_host_bounce[GGML_CUDA_MAX_DEVICES];

static void ggml_cuda_host_bounce_wait(cudaEvent_t event) {
    if (!ggml_cuda_moe_hosted_wait(nullptr, event, -1)) {
        CUDA_CHECK(cudaEventSynchronize(event));
    }
}

// copies rows of 'width' bytes (strided in src and dst) from pageable host memory; true when done.
// Small copies stay with cudaMemcpyAsync, whose staged path returns
bool ggml_cuda_host_copy_bounce(char * dst, size_t dpitch, const char * src, size_t spitch,
                                size_t width, size_t height, void * stream_v, bool known_pageable) {
    cudaStream_t stream = (cudaStream_t) stream_v;
    if (width == 0 || height == 0 || width <= ggml_cuda_host_copy_kernel_min / height ||
        (!known_pageable && !ggml_cuda_host_ptr_pageable(src))) {
        return false;
    }
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    ggml_cuda_host_bounce & b = g_host_bounce[device];
    std::lock_guard<std::mutex> lock(b.mu);
    if (!b.host) {
        int want_slots = ggml_cuda_host_bounce_slots;
        size_t bytes = (size_t) want_slots * ggml_cuda_host_bounce_bytes;
        if (hipHostMalloc((void **) &b.host, bytes, hipHostMallocPortable | hipHostMallocCoherent) != hipSuccess ||
            !b.host || !(b.dev = ggml_cuda_pinned_device_ptr(b.host))) {
            (void) hipGetLastError();
            if (b.host) {
                (void) hipHostFree(b.host);
                b.host = nullptr;
            }
            // WP 6.3 graceful step-down: try 2 x 4 MiB = 8 MiB under extreme Windows page-lock pressure.
            want_slots = 2;
            bytes = (size_t) want_slots * ggml_cuda_host_bounce_bytes;
            if (hipHostMalloc((void **) &b.host, bytes, hipHostMallocPortable | hipHostMallocCoherent) != hipSuccess ||
                !b.host || !(b.dev = ggml_cuda_pinned_device_ptr(b.host))) {
                (void) hipGetLastError();
                if (b.host) {
                    (void) hipHostFree(b.host);
                    b.host = nullptr;
                }
                return false;
            }
        }
        b.active_slots = want_slots;
        for (int i = 0; i < b.active_slots; ++i) {
            if (cudaEventCreateWithFlags(&b.done[i], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                for (int j = 0; j < i; ++j) {
                    (void) cudaEventDestroy(b.done[j]);
                    b.done[j] = nullptr;
                }
                b.host = nullptr;
                return false;
            }
        }
        if (ggml_cuda_stream_create(&b.stream, hipStreamDefault) != hipSuccess ||
            cudaEventCreateWithFlags(&b.entry, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            for (int i = 0; i < b.active_slots; ++i) {
                (void) cudaEventDestroy(b.done[i]);
                b.done[i] = nullptr;
            }
            b.entry = nullptr;
            b.host = nullptr;
            return false;
        }
    }
    // The kernels write dst from their own stream, so they must first wait for what the caller's stream queued before
    // this copy: a cudaMemcpyAsync on that stream did. A capturing caller cannot hand an event to another stream: its
    // copy stays with cudaMemcpyAsync.
    {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return false;
        }
        CUDA_CHECK(cudaEventRecord(b.entry, stream));
        CUDA_CHECK(cudaStreamWaitEvent(b.stream, b.entry, 0));
    }
    const bool flat = height <= 1 || (dpitch == width && spitch == width);
    const size_t total = flat ? width * height : 0;
    for (size_t off = 0; flat ? off < total : off < height; ) {
        const int slot = b.next;
        b.next = (b.next + 1) % b.active_slots;
        ggml_cuda_host_bounce_wait(b.done[slot]);
        char * s = (char *) b.dev + (size_t) slot * ggml_cuda_host_bounce_bytes;
        char * d = flat ? dst + off : dst + off * dpitch;
        size_t n = 0, rows = 0;
        if (flat) {
            n = std::min(total - off, ggml_cuda_host_bounce_bytes);
            memcpy(b.host + (size_t) slot * ggml_cuda_host_bounce_bytes, src + off, n);
            k_ggml_cuda_host_copy<<<ggml_cuda_host_copy_kernel_blocks, 256, 0, b.stream>>>((const char *) s, d, n);
        } else {
            rows = std::min(height - off, std::max<size_t>(1, ggml_cuda_host_bounce_bytes / width));
            for (size_t i = 0; i < rows; i++) {
                memcpy(b.host + (size_t) slot * ggml_cuda_host_bounce_bytes + i * width,
                       src + (off + i) * spitch, width);
            }
            k_ggml_cuda_host_copy_rows<<<ggml_cuda_host_copy_kernel_blocks, 256, 0, b.stream>>>(
                (const char *) s, d, width, width, dpitch, rows);   // the slot's rows packed
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(b.done[slot], b.stream));
        // the caller's stream: its consumers (a graph, a prefetch slot's ready event) read the copy
        CUDA_CHECK(cudaStreamWaitEvent(stream, b.done[slot], 0));
        off += flat ? ggml_cuda_host_bounce_bytes : rows;
    }
    return true;
}
#endif

// A private stream for host-to-device copies on graph-capable streams: ROCclr rejects such copies
// on a compute stream that captures or replays graphs (invalid argument) and on the legacy null
// stream (implicit-sync semantics, unsupported next to a graph).
// When the caller's stream is not capturing, copies on this stream must first wait for work and
// events already queued on the caller's stream (e.g. prefetch slot free events), otherwise the
// DMA overwrites the destination while the compute stream is still reading it.
// Contexts that have never captured or launched a graph (such as scheduler prefetch backends) bypass
// the private stream and issue stream-ordered cudaMemcpyAsync directly on their own stream.
struct ggml_cuda_h2d_sync_state {
    static constexpr int EV_SLOTS = 64;
    std::mutex   mu;
    cudaStream_t stream = nullptr;
    cudaEvent_t  order_ev[EV_SLOTS] = {};
    cudaEvent_t  done_ev[EV_SLOTS]  = {};
    bool         used[EV_SLOTS]     = {};
    int          next               = 0;
    bool         ev_ready           = false;
    bool         ev_failed          = false;
};
static ggml_cuda_h2d_sync_state g_h2d_sync[GGML_CUDA_MAX_DEVICES];

static void ggml_cuda_h2d_sync_ensure(int device, ggml_cuda_h2d_sync_state & s) {
    if (!s.stream) {
        if (cudaStreamCreateWithFlags(&s.stream, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            s.stream = ggml_cuda_once_stream(device);   // legacy DMA, better than nothing
        }
    }
    if (!s.ev_ready && !s.ev_failed) {
        bool ok = true;
        for (int k = 0; k < ggml_cuda_h2d_sync_state::EV_SLOTS; k++) {
            if (cudaEventCreateWithFlags(&s.order_ev[k], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&s.done_ev[k],  cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
                break;
            }
        }
        if (ok) {
            s.ev_ready = true;
        } else {
            for (int k = 0; k < ggml_cuda_h2d_sync_state::EV_SLOTS; k++) {
                if (s.order_ev[k]) { (void) cudaEventDestroy(s.order_ev[k]); s.order_ev[k] = nullptr; }
                if (s.done_ev[k])  { (void) cudaEventDestroy(s.done_ev[k]);  s.done_ev[k]  = nullptr; }
            }
            s.ev_failed = true;
        }
    }
}

// a slot of the event ring, its previous use over; s.mu held
static int ggml_cuda_h2d_sync_slot(ggml_cuda_h2d_sync_state & s) {
    const int k = s.next;
    s.next = (k + 1) % ggml_cuda_h2d_sync_state::EV_SLOTS;
    if (s.used[k]) {
        if (!ggml_cuda_moe_hosted_wait(nullptr, s.done_ev[k], -1)) {
            CUDA_CHECK(cudaEventSynchronize(s.done_ev[k]));
        }
        s.used[k] = false;
    }
    return k;
}

// the caller's stream waits for the run's copies: they run in order, one event behind the last covers them all
void ggml_backend_cuda_context::h2d_run_close() {
    if (h2d_run_stream.load(std::memory_order_acquire) == nullptr) {
        return;
    }
    ggml_cuda_h2d_sync_state & s = g_h2d_sync[device];
    std::lock_guard<std::mutex> lock(s.mu);
    cudaStream_t caller_stream = h2d_run_stream.exchange(nullptr, std::memory_order_acq_rel);
    if (caller_stream == nullptr) {
        return;
    }
    ggml_cuda_set_device(device);
    const int k = ggml_cuda_h2d_sync_slot(s);
    CUDA_CHECK(cudaEventRecord(s.done_ev[k], s.stream));
    CUDA_CHECK(cudaStreamWaitEvent(caller_stream, s.done_ev[k], 0));
    s.used[k] = true;
}

static void ggml_cuda_h2d_sync_copy(
        ggml_backend_cuda_context * cuda_ctx,
        char * dst, size_t dst_stride,
        const char * src, size_t src_stride,
        size_t size, size_t n_copies,
        bool host_sync) {
    if (size == 0 || n_copies == 0) {
        return;
    }
    const int device = cuda_ctx->device;
    ggml_cuda_set_device(device);
    cudaStream_t caller_stream = cuda_ctx->stream_no_flush();

    const size_t dp = dst_stride ? dst_stride : size;
    const size_t sp = src_stride ? src_stride : size;

    // Non-graph contexts (such as scheduler MoE prefetch backends) never capture or replay a graph,
    // so stream-ordered cudaMemcpyAsync runs directly on caller_stream with zero cross-stream waits,
    // zero private-stream mutex traffic, and zero event-ring host stalls.
    if (!host_sync && !cuda_ctx->used_for_graph.load(std::memory_order_relaxed)) {
        for (size_t i = 0; i < n_copies; i++) {
            CUDA_CHECK(cudaMemcpyAsync(dst + i*dp, src + i*sp, size, cudaMemcpyHostToDevice, caller_stream));
        }
        return;
    }

    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    (void) cudaStreamIsCapturing(caller_stream, &cs);
    const bool capturing = (cs != cudaStreamCaptureStatusNone);

    // a run open on another stream of this backend ends here
    {
        cudaStream_t open_st = cuda_ctx->h2d_run_stream.load(std::memory_order_acquire);
        if (open_st != nullptr && open_st != caller_stream) {
            cuda_ctx->h2d_run_close();
        }
    }

    ggml_cuda_h2d_sync_state & s = g_h2d_sync[device];
    std::lock_guard<std::mutex> lock(s.mu);
    ggml_cuda_h2d_sync_ensure(device, s);
    cudaStream_t st = s.stream;

    if (!capturing && s.ev_ready) {
        if (cuda_ctx->h2d_run_stream.load(std::memory_order_relaxed) != caller_stream) {
            // a new run: after all that is queued on the caller's stream (e.g. the prefetch slot's free event)
            const int k = ggml_cuda_h2d_sync_slot(s);
            CUDA_CHECK(cudaEventRecord(s.order_ev[k], caller_stream));
            CUDA_CHECK(cudaStreamWaitEvent(st, s.order_ev[k], 0));
            s.used[k] = true;
            CUDA_CHECK(cudaEventRecord(s.done_ev[k], st));   // the slot is free once the wait has passed
        }
        for (size_t i = 0; i < n_copies; i++) {
            CUDA_CHECK(cudaMemcpyAsync(dst + i*dp, src + i*sp, size, cudaMemcpyHostToDevice, st));
        }
        if (host_sync) {
            const int k = ggml_cuda_h2d_sync_slot(s);
            CUDA_CHECK(cudaEventRecord(s.done_ev[k], st));
            if (!ggml_cuda_moe_hosted_wait(nullptr, s.done_ev[k], -1)) {
                CUDA_CHECK(cudaEventSynchronize(s.done_ev[k]));
            }
            // st is now drained on host: clear any open run so stream() does not queue a redundant wait
            cuda_ctx->h2d_run_stream.store(nullptr, std::memory_order_release);
        } else {
            cuda_ctx->h2d_run_stream.store(caller_stream, std::memory_order_release);
        }
        return;
    }

    if (!capturing) {
        if (!ggml_cuda_moe_hosted_wait((void *) caller_stream, nullptr, device)) {
            CUDA_CHECK(cudaStreamSynchronize(caller_stream));
        }
    }
    for (size_t i = 0; i < n_copies; i++) {
        CUDA_CHECK(cudaMemcpyAsync(dst + i*dp, src + i*sp, size, cudaMemcpyHostToDevice, st));
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
    cuda_ctx->h2d_run_stream.store(nullptr, std::memory_order_release);
}

// The scheduler's small inputs from pinned host memory (ggml_backend_cuda_host_buffer_type, mapped at the same address
// on the device), copied by one kernel launch per split instead of one copy each (~30 per MTP step, ~1.9 us of host time
// and a small blit kernel each). ggml_backend_set_tensors_async, through the registry's proc address
#define GGML_CUDA_SET_TENSORS_MAX 32
struct ggml_cuda_set_tensors_args {
    const char * src[GGML_CUDA_SET_TENSORS_MAX];
    char *       dst[GGML_CUDA_SET_TENSORS_MAX];
    uint32_t     size[GGML_CUDA_SET_TENSORS_MAX];
};
static __global__ void k_ggml_cuda_set_tensors(const ggml_cuda_set_tensors_args a) {
    const char * __restrict__ src = a.src[blockIdx.x];
    char * __restrict__       dst = a.dst[blockIdx.x];
    const uint32_t n = a.size[blockIdx.x];
    uint32_t done = 0;
    if ((((uintptr_t) src | (uintptr_t) dst) & 15) == 0) {
        for (uint32_t i = threadIdx.x; i < n / 16; i += blockDim.x) {
            ((int4 *) dst)[i] = ((const int4 *) src)[i];
        }
        done = n / 16 * 16;
    }
    for (uint32_t i = done + threadIdx.x; i < n; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// n contiguous copies src[i] -> dst[i] (same sizes) on the backend's stream; false, nothing queued, when a source is not
// in the CUDA host buffer type, a destination not in this device's buffer, or there are too many
static bool ggml_backend_cuda_set_tensors_async(ggml_backend_t backend, int n, ggml_tensor * const * dst, const ggml_tensor * const * src) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    if (n <= 0 || n > GGML_CUDA_SET_TENSORS_MAX) {
        return false;
    }
    ggml_backend_buffer_type_t host_buft = ggml_backend_cuda_host_buffer_type();
    ggml_backend_buffer_type_t dev_buft  = ggml_backend_cuda_buffer_type(cuda_ctx->device);
    ggml_cuda_set_tensors_args a;
    for (int i = 0; i < n; i++) {
        const ggml_tensor * s = src[i];
        const ggml_tensor * d = dst[i];
        ggml_backend_buffer_t sb = s->view_src ? s->view_src->buffer : s->buffer;
        ggml_backend_buffer_t db = d->view_src ? d->view_src->buffer : d->buffer;
        if (!sb || sb->buft != host_buft || !db || db->buft != dev_buft || ggml_nbytes(s) != ggml_nbytes(d) ||
            ggml_nbytes(s) > UINT32_MAX) {
            return false;
        }
        a.src[i]  = (const char *) s->data;
        a.dst[i]  = (char *) d->data;
        a.size[i] = (uint32_t) ggml_nbytes(s);
    }
    ggml_cuda_set_device(cuda_ctx->device);
    k_ggml_cuda_set_tensors<<<n, 256, 0, cuda_ctx->stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// plan phase 3 step 1: registry of pinned host ranges. The async device-API copies bounce a
// copy whose SOURCE crosses the end of a pinned registration (ROCm 10.x aborts such a DMA with
// "invalid argument" - the IQ4_KS prefetch ring's last expert region at the model file's end);
// copies inside a registration keep the fast path. ggml_cuda_pinned_range_add is called from
// moe-cache.cu where a model-file mapping is pinned.
static std::mutex g_pinned_rng_mu;
static std::map<uintptr_t, size_t> g_pinned_ranges;   // base -> size
static std::atomic<uint64_t> g_pinned_rng_gen{1};

void ggml_cuda_pinned_range_add(const void * ptr, size_t size) {
    if (size == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_pinned_rng_mu);
    auto & cur = g_pinned_ranges[(uintptr_t) ptr];
    if (size > cur) {
        cur = size;
        g_pinned_rng_gen.fetch_add(1, std::memory_order_release);
    }
}

void ggml_cuda_pinned_range_del(const void * ptr) {
    std::lock_guard<std::mutex> lock(g_pinned_rng_mu);
    if (g_pinned_ranges.erase((uintptr_t) ptr) > 0) {
        g_pinned_rng_gen.fetch_add(1, std::memory_order_release);
    }
}

// Lock-free read-mostly classification against registered pinned host spans (avoids global mutex
// contention across TP ranks and skips hipPointerGetAttributes for registered arena/file copies):
// 0 = not in registered ranges, 1 = strictly inside a registered pinned range, 2 = crosses past end
static int ggml_cuda_pinned_classify(const void * src, size_t len) {
    struct tl_cache {
        uint64_t gen = 0;
        std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
    };
    static thread_local tl_cache tc;
    const uint64_t cur = g_pinned_rng_gen.load(std::memory_order_acquire);
    if (tc.gen != cur) {
        std::lock_guard<std::mutex> lock(g_pinned_rng_mu);
        tc.ranges.clear();
        tc.ranges.reserve(g_pinned_ranges.size());
        for (const auto & kv : g_pinned_ranges) {
            tc.ranges.emplace_back(kv.first, kv.first + kv.second);
        }
        tc.gen = g_pinned_rng_gen.load(std::memory_order_acquire);
    }
    if (tc.ranges.empty()) {
        return 0;
    }
    const uintptr_t p = (uintptr_t) src;
    auto it = std::upper_bound(tc.ranges.begin(), tc.ranges.end(), p,
        [](uintptr_t val, const std::pair<uintptr_t, uintptr_t> & r) { return val < r.first; });
    if (it != tc.ranges.begin()) {
        --it;
        // a source that starts inside the registration and runs past its end; one past the end of the registration
        // below it (another pinned buffer, the indexer's cell positions) does not cross it (it took the synchronous
        // bounce copy: ~85 us before every decode graph)
        if (p < it->second) {
            return (len > it->second - p) ? 2 : 1;
        }
    }
    return 0;
}

static void ggml_cuda_bounce_pinned_copy(ggml_backend_cuda_context * cuda_ctx, char * dst, size_t dst_stride,
        const char * src, size_t src_stride, size_t size, size_t n_copies, size_t total) {
    // Persistent pinned bounce slab: never calls hipHostFree during inference
    // (on ROCm, hipHostFree synchronizes all streams on all devices, which deadlocks
    // when a TP peer GPU is mid-graph waiting on a host mailbox or spin barrier).
    static std::mutex bounce_mu;
    static void * bounce_buf = nullptr;
    static size_t bounce_cap = 0;
    constexpr size_t slab_bytes = 4u * 1024u * 1024u;
    std::lock_guard<std::mutex> lk(bounce_mu);
    if (!bounce_buf) {
        void * p = nullptr;
#if defined(GGML_USE_HIP)
        if (hipHostAlloc(&p, slab_bytes, hipHostAllocDefault) == hipSuccess) {
#else
        if (cudaHostAlloc(&p, slab_bytes, cudaHostAllocDefault) == cudaSuccess) {
#endif
            bounce_buf = p;
            bounce_cap = slab_bytes;
        } else {
            (void) cudaGetLastError();
        }
    }
    if (!bounce_buf) {
        ggml_cuda_set_device(cuda_ctx->device);
        cudaStream_t caller_stream = cuda_ctx->stream();
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        (void) cudaStreamIsCapturing(caller_stream, &cs);
        if (cs == cudaStreamCaptureStatusNone) {
            if (!ggml_cuda_moe_hosted_wait((void *) caller_stream, nullptr, cuda_ctx->device)) {
                CUDA_CHECK(cudaStreamSynchronize(caller_stream));
            }
        }
        for (size_t i = 0; i < n_copies; i++) {
            CUDA_CHECK(cudaMemcpy(dst + i*dst_stride, (const char *) src + i*src_stride, size, cudaMemcpyHostToDevice));
        }
        return;
    }
    if (total <= bounce_cap) {
        memcpy(bounce_buf, src, total);
        ggml_cuda_h2d_sync_copy(cuda_ctx, dst, dst_stride, (const char *) bounce_buf, src_stride, size, n_copies, /*host_sync =*/ true);
        return;
    }
    for (size_t i = 0; i < n_copies; i++) {
        size_t off = 0;
        while (off < size) {
            const size_t chunk = std::min(bounce_cap, size - off);
            memcpy(bounce_buf, src + i*src_stride + off, chunk);
            ggml_cuda_h2d_sync_copy(cuda_ctx, dst + i*dst_stride + off, 0, (const char *) bounce_buf, 0, chunk, 1, /*host_sync =*/ true);
            off += chunk;
        }
    }
}

// GGML_CUDA_SET_SMALL (Tier 3.3a, default on; 0 disables): an asynchronous set of a few bytes (the indexer's changed cell positions before a
// decode graph: 4 - 20 bytes) as a kernel with the bytes in its arguments, on the compute stream: stream-ordered, no
// wait, and no host buffer that must outlive the call. The synchronous DMA below costs ~35 us a graph (MTP draft pass).
#define GGML_CUDA_SET_SMALL_MAX 256
struct ggml_cuda_set_small_payload {
    uint8_t b[GGML_CUDA_SET_SMALL_MAX];
};
static __global__ void k_ggml_cuda_set_small(uint8_t * __restrict__ dst, const ggml_cuda_set_small_payload p, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        dst[i] = p.b[i];
    }
}
static bool ggml_cuda_set_small_on() {
    static const bool on = !getenv("GGML_CUDA_SET_SMALL") || atoi(getenv("GGML_CUDA_SET_SMALL")) != 0;
    return on;
}
// up to GGML_CUDA_SET_RING_MAX bytes: through a ring of pinned, mapped slots read by a copy kernel on the compute stream
// (the slot's event, recorded after the kernel, guards its reuse: eight copies ago, done as a rule)
#define GGML_CUDA_SET_RING_MAX   (64u << 10)
#define GGML_CUDA_SET_RING_SLOTS 8
struct ggml_cuda_set_ring {
    void *      h[GGML_CUDA_SET_RING_SLOTS] = {};
    void *      d[GGML_CUDA_SET_RING_SLOTS] = {};
    cudaEvent_t ev[GGML_CUDA_SET_RING_SLOTS] = {};
    bool        used[GGML_CUDA_SET_RING_SLOTS] = {};
    int         next = 0;
    bool        ready = false, failed = false;
};
static ggml_cuda_set_ring g_set_ring[GGML_CUDA_MAX_DEVICES];
static std::mutex g_set_ring_mu;
static __global__ void k_ggml_cuda_set_ring_copy(const uint4 * __restrict__ src, uint4 * __restrict__ dst, int n16,
                                                 const uint8_t * __restrict__ src_b, uint8_t * __restrict__ dst_b, int n) {
    const int stride = gridDim.x * blockDim.x;
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    if (n16 > 0) {
        for (int i = i0; i < n16; i += stride) {
            dst[i] = src[i];
        }
        for (int i = n16 * 16 + i0; i < n; i += stride) {
            dst_b[i] = src_b[i];
        }
    } else {
        for (int i = i0; i < n; i += stride) {
            dst_b[i] = src_b[i];
        }
    }
}
// false: not taken (the caller copies another way)
static bool ggml_cuda_set_by_ring(int device, cudaStream_t stream, void * dst, const void * data, size_t size) {
    std::lock_guard<std::mutex> lock(g_set_ring_mu);
    ggml_cuda_set_ring & r = g_set_ring[device];
    if (r.failed) {
        return false;
    }
    if (!r.ready) {
        for (int k = 0; k < GGML_CUDA_SET_RING_SLOTS; k++) {
            if (cudaHostAlloc(&r.h[k], GGML_CUDA_SET_RING_MAX, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer(&r.d[k], r.h[k], 0) != cudaSuccess ||
                cudaEventCreateWithFlags(&r.ev[k], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                r.failed = true;
                return false;
            }
        }
        r.ready = true;
    }
    const int k = r.next;
    r.next = (k + 1) % GGML_CUDA_SET_RING_SLOTS;
    if (r.used[k]) {
        CUDA_CHECK(cudaEventSynchronize(r.ev[k]));
    }
    memcpy(r.h[k], data, size);
    const bool al = ((uintptr_t) dst & 15) == 0;
    const int n16 = al ? (int) (size / 16) : 0;
    const int blocks = (int) std::min<size_t>(32, (size + 4095) / 4096);
    k_ggml_cuda_set_ring_copy<<<blocks, 256, 0, stream>>>((const uint4 *) r.d[k], (uint4 *) dst, n16,
                                                          (const uint8_t *) r.d[k], (uint8_t *) dst, (int) size);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(r.ev[k], stream));
    r.used[k] = true;
    return true;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (ggml_backend_buft_is_cuda_mapped(buf->buft)) {
        ggml_cuda_set_device(cuda_ctx->device);
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        memcpy((char *) tensor->data + offset, data, size);
        return;
    }

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    // DIAGNOSTIC (GGML_CUDA_SET_TIMING=1): the host time of the small-set path's stages, every 2000 sets of <= 256 bytes
    static const bool st_on = getenv("GGML_CUDA_SET_TIMING") && atoi(getenv("GGML_CUDA_SET_TIMING")) != 0;
    const bool st_t = st_on && size <= GGML_CUDA_SET_SMALL_MAX;
    static double st_acc[4] = {};
    static long long st_n = 0;
    const int64_t st0 = st_t ? ggml_time_us() : 0;
    // plan phase 3 step 1: narrow bounce guard (see the registry above)
    const int pin_cls = ggml_cuda_pinned_classify(data, size);
    if (pin_cls == 2) {
        ggml_cuda_bounce_pinned_copy(cuda_ctx, (char *) tensor->data + offset, 0, (const char *) data, 0, size, 1, size);
        return;
    }
    const int64_t st1 = st_t ? ggml_time_us() : 0;

    if (size > 0 && size <= GGML_CUDA_SET_RING_MAX && ggml_cuda_set_small_on()) {
        ggml_cuda_set_device(cuda_ctx->device);
        const int64_t st2 = st_t ? ggml_time_us() : 0;
        bool capturing = false;
        if (cuda_ctx->used_for_graph.load(std::memory_order_relaxed)) {
            cudaStreamCaptureStatus cs0 = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(cuda_ctx->stream_no_flush(), &cs0) != cudaSuccess ||
                cs0 != cudaStreamCaptureStatusNone) {
                (void) cudaGetLastError();
                capturing = true;
            }
        }
        if (!capturing) {
            if (size <= GGML_CUDA_SET_SMALL_MAX) {
                const int64_t st3 = st_t ? ggml_time_us() : 0;
                ggml_cuda_set_small_payload p;
                memcpy(p.b, data, size);
                k_ggml_cuda_set_small<<<1, 64, 0, cuda_ctx->stream()>>>((uint8_t *) tensor->data + offset, p, (int) size);
                CUDA_CHECK(cudaGetLastError());
                if (st_t) {
                    const int64_t st4 = ggml_time_us();
                    st_acc[0] += st1 - st0; st_acc[1] += st2 - st1; st_acc[2] += st3 - st2; st_acc[3] += st4 - st3;
                    if (++st_n % 2000 == 0) {
                        fprintf(stderr, "set_small timing (mean of 2000, us): overrun check %.1f, set device %.1f, capture check %.1f, launch %.1f\n",
                                st_acc[0] / 2000, st_acc[1] / 2000, st_acc[2] / 2000, st_acc[3] / 2000);
                        st_acc[0] = st_acc[1] = st_acc[2] = st_acc[3] = 0;
                    }
                }
                return;
            }
            if (ggml_cuda_set_by_ring(cuda_ctx->device, cuda_ctx->stream(), (char *) tensor->data + offset, data, size)) {
                return;
            }
        }
    }

#if defined(GGML_USE_HIP)
    // a pinned source by a kernel only while a hosted MoE block is queued (a DMA would wait behind its kernels on the
    // SDMA ring), else the DMA engine, faster; a pageable source by the bounce buffer (ROCclr would stage it on the ring)
    ggml_cuda_set_device(cuda_ctx->device);   // the kernel paths launch on this device's stream
    if (cuda_ctx->split_wait_queued &&
        ggml_cuda_host_copy_by_kernel((char *) tensor->data + offset, data, size, false, cuda_ctx->stream(), true)) {
        return;
    }
    if (size > ggml_cuda_host_copy_kernel_min && pin_cls == 0 && ggml_cuda_host_ptr_pageable(data) &&
        ggml_cuda_host_copy_bounce((char *) tensor->data + offset, 0, (const char *) data, 0, size, 1,
                                   cuda_ctx->stream(), /*known_pageable =*/ true)) {
        return;
    }
#endif
    // ROCclr rejects a host-to-device DMA queued on the compute stream (graph-adjacent, pinned sources
    // included, invalid argument) and during graph capture; order the private sync stream after
    // cuda_ctx->stream() when not capturing so prior stream work/events (e.g. pf.free[slot]) complete first.
    ggml_cuda_h2d_sync_copy(cuda_ctx, (char *) tensor->data + offset, 0, (const char *) data, 0, size, 1, /*host_sync =*/ false);
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (ggml_backend_buft_is_cuda_mapped(buf->buft)) {
        ggml_cuda_set_device(cuda_ctx->device);
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        memcpy(data, (const char *) tensor->data + offset, size);
        return;
    }

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_set_device(cuda_ctx->device);
    ggml_cuda_h2d_wait_pending(cuda_ctx);
#if defined(GGML_USE_HIP)
    if (cuda_ctx->split_wait_queued &&
        ggml_cuda_host_copy_by_kernel(data, (const char *) tensor->data + offset, size, true, cuda_ctx->stream(), true)) {
        return;
    }
#endif
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (ggml_backend_buft_is_cuda_mapped(buf->buft)) {
        ggml_cuda_set_device(cuda_ctx->device);
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        const size_t dp = stride_tensor ? stride_tensor : size;
        const size_t sp = stride_data   ? stride_data   : size;
        for (size_t i = 0; i < n_copies; i++) {
            memcpy((char *) tensor->data + offset + i*dp, (const char *) data + i*sp, size);
        }
        return;
    }

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    // plan phase 3 step 1: narrow bounce guard (see the registry above)
    int pin_cls = 0;
    {
        const size_t sp = stride_data ? stride_data : size;
        const size_t total = (n_copies > 1 ? (n_copies - 1) * sp : 0) + size;
        pin_cls = ggml_cuda_pinned_classify(data, total);
        if (pin_cls == 2) {
            ggml_cuda_bounce_pinned_copy(cuda_ctx, (char *) tensor->data + offset,
                stride_tensor ? stride_tensor : size, (const char *) data, sp, size, n_copies, total);
            return;
        }
    }

#if defined(GGML_USE_HIP)
    // as ggml_backend_cuda_set_tensor_async: a pinned source by a kernel only while a hosted MoE block is queued (the
    // experts of a packed layer, an entry apart: by kernel 1723 t/s against 2652 by DMA, a 19k prompt without the
    // prefill ring on an RX 7900 XT), a pageable one by the bounce buffer
    ggml_cuda_set_device(cuda_ctx->device);   // the kernel paths launch on this device's stream
    if (cuda_ctx->split_wait_queued &&
        ggml_cuda_host_copy_rows_by_kernel((char *) tensor->data + offset, stride_tensor, data, stride_data,
                                           size, n_copies, cuda_ctx->stream(), true)) {
        return;
    }
    if (n_copies > 0 && size > ggml_cuda_host_copy_kernel_min / n_copies &&
        pin_cls == 0 && ggml_cuda_host_ptr_pageable(data) &&
        ggml_cuda_host_copy_bounce((char *) tensor->data + offset, stride_tensor, (const char *) data, stride_data,
                                   size, n_copies, cuda_ctx->stream(), /*known_pageable =*/ true)) {
        return;
    }
#endif
    ggml_cuda_h2d_sync_copy(cuda_ctx, (char *) tensor->data + offset, stride_tensor, (const char *) data, stride_data, size, n_copies, /*host_sync =*/ false);
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (ggml_backend_buft_is_cuda_mapped(buf->buft)) {
        ggml_cuda_set_device(cuda_ctx->device);
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        const size_t sp = stride_tensor ? stride_tensor : size;
        const size_t dp = stride_data   ? stride_data   : size;
        for (size_t i = 0; i < n_copies; i++) {
            memcpy((char *) data + i*dp, (const char *) tensor->data + offset + i*sp, size);
        }
        return;
    }

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (ggml_backend_is_cuda(backend_src)) {
        ggml_cuda_h2d_wait_pending((ggml_backend_cuda_context *) backend_src->context);
    }
    if (ggml_backend_is_cuda(backend_dst)) {
        ggml_cuda_h2d_wait_pending((ggml_backend_cuda_context *) backend_dst->context);
    }

    // pinned host -> device: queue the DMA on the destination stream instead of a synchronous
    // set_tensor. The scheduler only lets a host backend write into its buffer again after it
    // has synchronized with this device (a split fed by the device waits for its outputs, and a
    // split without inputs waits for the previous split), so the DMA has completed by then.
    if (!ggml_backend_is_cuda(backend_src) && ggml_backend_is_cuda(backend_dst) &&
        buf_src && ggml_backend_buft_is_cuda_host(buf_src->buft) && ggml_backend_buffer_is_cuda(buf_dst) &&
        ggml_is_contiguous(src) && ggml_is_contiguous(dst) && ggml_nbytes(src) == ggml_nbytes(dst)) {
        ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;
        ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;
        if (cuda_ctx_dst->device != buf_ctx_dst->device) {
            return false;
        }
        ggml_cuda_set_device(cuda_ctx_dst->device);
#if defined(GGML_USE_HIP)
        if (!cuda_ctx_dst->split_wait_queued ||
            !ggml_cuda_host_copy_by_kernel(dst->data, src->data, ggml_nbytes(dst), false, cuda_ctx_dst->stream(), true))
#endif
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyHostToDevice, cuda_ctx_dst->stream()));
        return true;
    }

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            // the runtime may block the host in a peer copy until the source stream is done (seen with and without
            // GGML_CUDA_P2P, Avalon issue #1), while that stream's hosted MoE blocks wait for the host's plan: the
            // scheduler then synchronizes the source (ggml_cuda_moe_hosted_wait answers the blocks) and copies
            if (ggml_cuda_moe_hosted_active()) {
                return false;
            }
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    // a stream never created has nothing queued: creating it to wait on it would cost a hardware queue, which ROCm 10.1
    // keeps after the stream is gone (from 8 compute queues in a process, MES oversubscribes and the GPU stays busy idle)
    if (cuda_ctx->streams[cuda_ctx->device][cuda_ctx->curr_stream_no] == nullptr) {
        cuda_ctx->split_wait_queued = false;
        return;
    }

    // a hosted MoE block may be waiting for this thread to compute its missed experts
    if (!ggml_cuda_moe_hosted_wait((void *) cuda_ctx->stream(), nullptr, cuda_ctx->device)) {
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
    }
    cuda_ctx->split_wait_queued = false;

    GGML_UNUSED(backend);
}

#if defined(GGML_USE_HIP)
// The float products of an activation (qwen4exp's alpha / beta, BF16) launched without the barrier behind the
// quantized products of the same activation (qkv / z, 63 us): they read nothing of each other. On by default
// (GGML_CUDA_MM_AO=0 turns it off): RX 7900 XT, ROCm 10.2, Qwen4 IQ4K + MTP, short decode step 11.98 / 12.00 ->
// 11.87 / 11.88 ms; RX 6800 XT -0.85 / -1.05 % (#145).
// Sound because the quantized launch keeps its barrier: it starts once all before it has ended, and the float launch
// is behind it in the queue (tests/gapbench4). Only inside a graph capture, whose last node says that nothing was
// put on the stream between the two launches.
struct ggml_cuda_mm_ao_mark {
    const ggml_cgraph * cgraph = nullptr;
    int                 last   = -1;        // the last node of the quantized products
    const void *        act    = nullptr;   // their activation
    unsigned long long  id     = 0;         // the capture
    hipGraphNode_t      tail   = nullptr;   // its last node, their kernel
    cudaStream_t        stream = nullptr;
    int                 n      = 0;
    const char *        lo[GGML_CUDA_MMVQ_MULTI_MAX];
    const char *        hi[GGML_CUDA_MMVQ_MULTI_MAX];
};
static thread_local ggml_cuda_mm_ao_mark g_ggml_cuda_mm_ao;

static bool ggml_cuda_mm_ao_on() {
    static const bool on = getenv("GGML_CUDA_MM_AO") == nullptr || atoi(getenv("GGML_CUDA_MM_AO")) != 0;
    return on;
}

#endif // defined(GGML_USE_HIP)

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_check_compability(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;   // once: cudaGetDevice per MUL_MAT_ID was ~1 us

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        if (node->op == GGML_OP_TP_ADD_PEER) {
            // Capture small decode/verification graphs (<= GGML_CUDA_TP_P2P_DEC_MAX_TOK rows) using the fused GPU-spin kernel;
            // eager warmup pass 1 pre-loads all Tensile code objects safely via host wait.
            static const bool tp_graphs = !getenv("GGML_TP_GRAPHS") || atoi(getenv("GGML_TP_GRAPHS")) != 0;
            if (!tp_graphs || ggml_nrows(node->src[0]) > GGML_CUDA_TP_P2P_DEC_MAX_TOK) {
                return false;
            }
            // GGML_CUDA_TP_DUMP_NODES=N (diagnostic): the graph's nodes around the first N exchanges of the first small
            // graph, once per process (the fusions that follow an exchange are matched on this order)
            static int tp_dump_left = getenv("GGML_CUDA_TP_DUMP_NODES") ? atoi(getenv("GGML_CUDA_TP_DUMP_NODES")) : 0;
            if (tp_dump_left > 0 && ggml_nrows(node->src[0]) >= 2) {
                tp_dump_left--;
                for (int k = std::max(0, i - 14); k < std::min(cgraph->n_nodes, i + 16); k++) {
                    const ggml_tensor * t = cgraph->nodes[k];
                    fprintf(stderr, "tp dump [%d]%s %-16s %-28s src0=%s src1=%s ne=%lld,%lld,%lld\n", k, k == i ? "*" : " ",
                        ggml_op_desc(t), t->name, t->src[0] ? t->src[0]->name : "-", t->src[1] ? t->src[1]->name : "-",
                        (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2]);
                }
            }
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            // a prompt's MoE block by groups reads its experts' rows back to the host (GGML_CUDA_MOE_GROUPED, and
            // the blocks the prefill ring takes: GGML_CUDA_MOE_RING_PREFILL)
            static const bool moe_grouped = getenv("GGML_CUDA_MOE_GROUPED") && atoi(getenv("GGML_CUDA_MOE_GROUPED")) > 0;
            if ((moe_grouped && node->src[2] && node->src[2]->ne[1] >= 128) || ggml_cuda_moe_ring_takes(ctx, node) ||
                    ggml_cuda_moe_ungated_f16_host_match(cgraph, i, cc)) {
                use_cuda_graph = false;
            }
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
#endif
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

// one graph per shape: the first node alone gave the verification batches of a speculative decoder (2, 3 or 4
// tokens, built in the same memory by llama.cpp) one shared entry, each change of draft length reset it (a step
// run kernel by kernel, then a new capture); the node count and the first node's shape tell them apart, and a
// collision only costs a capture (the properties of every node are compared before a replay)
static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph, bool variant = false) {
    const ggml_tensor * n0 = cgraph->nodes[0];
    uintptr_t key = (uintptr_t) n0;
    key ^= (uintptr_t) cgraph->n_nodes * 0x9E3779B97F4A7C15ull;
    key ^= (uintptr_t) (n0->ne[1] * 0xC2B2AE3D27D4EB4Full + n0->ne[2] * 0x165667B19E3779F9ull);
    // the token count, which the first node may not carry (the MTP draft's passes of 1 and of 2 to 4 tokens have
    // the same node count and first node: one shared graph, its properties changed at every call, never captured)
    for (int i = 1; i < std::min(cgraph->n_nodes, 16); i++) {
        key = key*0x100000001B3ull ^ (uintptr_t) cgraph->nodes[i]->ne[1];
    }
    // Mix in output shape (distinguishes differing n_outputs for same n_tokens) and first FA n_kv bucket
    if (cgraph->n_nodes > 1) {
        const ggml_tensor * nlast = cgraph->nodes[cgraph->n_nodes - 1];
        key = key*0x100000001B3ull ^ (uintptr_t) nlast->ne[0];
        key = key*0x100000001B3ull ^ (uintptr_t) nlast->ne[1];
        for (int i = 0; i < std::min(cgraph->n_nodes, 256); i++) {
            const ggml_tensor * nd = cgraph->nodes[i];
            if (nd->op == GGML_OP_FLASH_ATTN_EXT && nd->src[1]) {
                key = key*0x100000001B3ull ^ (uintptr_t) nd->src[1]->ne[1];
                break;
            }
        }
    }
    // adaptive MoE variant (GGML_CUDA_MOE_SPLIT_ADAPT): the no-split capture has its own graph
    if (variant) {
        key ^= (uintptr_t) 0xD6E8FEB86659FD93ull;
    }
    return (const void *) key;
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph, cuda_ctx->moe_nosplit);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

static void ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

#if defined(GGML_USE_HIP)
    // the launches without the barrier (hipExtAnyOrderLaunch) are not the same as in the capture the exec was built from
    if (graph->ao_sig != g_ggml_cuda_ao_sig) {
        graph->ao_sig = g_ggml_cuda_ao_sig;
        CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
        graph->instance = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
        return;
    }
#endif // defined(GGML_USE_HIP)

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
#endif

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
        graph->instance = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}
#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    // the fused kernel handles the norm, neox and M-RoPE (text: not vision, no channel offset) modes
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX && mode != GGML_ROPE_TYPE_MROPE &&
        mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }
    if (((const int32_t *) rope->op_params)[15] != 0) {
        return false;
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.

// Whether a node writes into [lo0, hi0) or [lo1, hi1): its result, or the temporary memory the scheduler gave it
// (src[GGML_SCHED_SCRATCH_SRC]), which ggml-alloc may also place over a tensor whose last reader in the graph has run.
static bool ggml_cuda_node_writes_into(const ggml_tensor * n, const char * lo0, const char * hi0, const char * lo1, const char * hi1) {
    const ggml_tensor * written[2] = { n, n->src[GGML_SCHED_SCRATCH_SRC] };
    for (const ggml_tensor * t : written) {
        if (t == nullptr || t->data == nullptr || ggml_nbytes(t) == 0) {
            continue;
        }
        const char * lo = (const char *) t->data;
        const char * hi = lo + ggml_cuda_nbytes_own(t);
        if ((lo < hi0 && lo0 < hi) || (lo < hi1 && lo1 < hi)) {
            return true;
        }
    }
    return false;
}

// A recurrent state gathered by GET_ROWS (one cache row per sequence) that only a gated delta net
// reads, through reshapes: the kernel can read the cache rows itself (one copy of the state, 3 MiB
// per layer in qwen4exp, and a kernel less). Each block reads its columns of the state before it
// writes them, so the kernel may write the new state over the row it reads; no node in between may
// write the cache.
// plan: by the graph alone, before the tensors have an address (what graph_optimize leaves unallocated)
static bool ggml_cuda_gdn_absorbs_gather(const ggml_cgraph * cgraph, int idx, bool plan = false) {
    const ggml_tensor * gr = cgraph->nodes[idx];
    const ggml_tensor * src = gr->src[0];
    const ggml_tensor * ids = gr->src[1];
    if (gr->op != GGML_OP_GET_ROWS || gr->ne[1] != 1 || gr->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
            !ggml_is_contiguous(gr) || src->nb[0] != sizeof(float) || !ggml_is_contiguous(ids) ||
            gr->ne[2] != 1 || gr->ne[3] != 1 || src->ne[2] != 1 || src->ne[3] != 1 || ids->ne[0] != gr->ne[1] ||
            (gr->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    // the cache and the row indices must still hold their values when the GDN runs: ggml-alloc
    // takes the GET_ROWS for the last reader of the indices and may give their memory to a node in
    // between (seen in a prefill graph: the kernel then read past the cache and hung the queue)
    const char * src_lo = (const char *) src->data;
    const char * src_hi = src_lo + ggml_nbytes(src);
    const char * ids_lo = (const char *) ids->data;
    const char * ids_hi = ids_lo + ggml_nbytes(ids);
    const auto root = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->view_offs == 0) {
            t = t->src[0];
        }
        return t;
    };
    int gdn_idx = -1;
    for (int k = idx + 1; k < cgraph->n_nodes; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (n->op == GGML_OP_GATED_DELTA_NET && root(n->src[5]) == gr) {
            const ggml_tensor * q  = n->src[0];
            const ggml_tensor * v  = n->src[2];
            const ggml_tensor * st = n->src[5];
            if (gdn_idx >= 0 || gr->ne[0] != q->ne[0] * v->ne[0] * st->ne[2] || gr->ne[1] != v->ne[3] ||
                    !ggml_is_contiguous(st)) {
                return false;
            }
            // ggml-alloc frees the indices after the GET_ROWS: the GDN's own result may be placed over them, and
            // its blocks that finish first would overwrite indices others have not read yet (seen in a prefill:
            // a block then read its state far past the cache and hung the queue)
            if (!plan && ggml_cuda_node_writes_into(n, ids_lo, ids_hi, ids_lo, ids_hi)) {
                return false;
            }
            gdn_idx = k;
            continue;
        }
        // any other reader of the gathered rows (a view of them is fine only on the way to the GDN)
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const ggml_tensor * s = n->src[j];
            if (s && (s == gr || s->view_src == gr) && !(ggml_cuda_is_view_or_noop(n) && root(n) == gr)) {
                return false;
            }
        }
        // nothing may write the cache or the indices before the GDN has read them
        if (!plan && gdn_idx < 0 && !ggml_cuda_is_view_or_noop(n) && ggml_cuda_node_writes_into(n, src_lo, src_hi, ids_lo, ids_hi)) {
            return false;
        }
    }
    return gdn_idx >= 0;
}


// The pooled keys of a lightning indexer gathered by GET_ROWS from the cache rows (qwen4exp's QSA: one key every
// kpool cells, all of them gathered at every step) that only the indexer of a small batch reads, through reshapes:
// the kernel reads each key in its cache row through the row indices (ggml_cuda_gathered_rows_of), with the
// dequantization it already does for a quantized K. The gathered f32 copy is never made. No node in between may
// write the cache or the indices.
static bool ggml_cuda_indexer_absorbs_gather(const ggml_cgraph * cgraph, int idx) {
    const ggml_tensor * gr = cgraph->nodes[idx];
    const ggml_tensor * src = gr->src[0];
    const ggml_tensor * ids = gr->src[1];
    switch (src->type) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16: case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
            break;
        default:
            return false;
    }
    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
            !ggml_is_contiguous(gr) || src->nb[0] != ggml_type_size(src->type) || !ggml_is_contiguous(ids) ||
            gr->ne[2] != 1 || gr->ne[3] != 1 || src->ne[2] != 1 || src->ne[3] != 1 || ids->ne[0] != gr->ne[1] ||
            (gr->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const char * src_lo = (const char *) src->data;
    const char * src_hi = src_lo + ggml_nbytes(src);
    const char * ids_lo = (const char *) ids->data;
    const char * ids_hi = ids_lo + ggml_nbytes(ids);
    const auto root = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->view_offs == 0) {
            t = t->src[0];
        }
        return t;
    };
    // several indexers may read them (a batch cut in query slices, one indexer each): each reads in place, so nothing
    // may write the cache or the indices before the last of them
    int li_idx = -1;
    bool written_since = false;
    for (int k = idx + 1; k < cgraph->n_nodes; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (n->op == GGML_OP_LIGHTNING_INDEXER && root(n->src[1]) == gr) {
            const ggml_tensor * kt = n->src[1];
            if (written_since || !ggml_is_contiguous(kt) || kt->ne[0] != gr->ne[0] || kt->ne[0]*kt->ne[1] != gr->ne[0] ||
                    kt->ne[2] != gr->ne[1] || kt->ne[3] != 1) {
                return false;
            }
            // small batches only (decoding, MTP verification): a prefill reads every key once per token, so its
            // gather is amortized, and reading in place dequantizes each key again for every token (-0.5 % at 19 k)
            if (n->src[0]->ne[2] > 8) {
                return false;
            }
            // ggml-alloc frees the indices after the GET_ROWS: the scores may be placed over them (seen in a prefill)
            if (ggml_cuda_node_writes_into(n, src_lo, src_hi, ids_lo, ids_hi)) {
                return false;
            }
            li_idx = k;
            continue;
        }
        // any other reader of the gathered rows (a view of them is fine only on the way to the indexer)
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const ggml_tensor * s = n->src[j];
            if (s && (s == gr || s->view_src == gr) && !(ggml_cuda_is_view_or_noop(n) && root(n) == gr)) {
                return false;
            }
        }
        // nothing may write the cache or the indices before an indexer has read them
        if (!ggml_cuda_is_view_or_noop(n) && ggml_cuda_node_writes_into(n, src_lo, src_hi, ids_lo, ids_hi)) {
            if (li_idx < 0) {
                return false;
            }
            written_since = true;
        }
    }
    return li_idx >= 0;
}

// concat(conv state, x) -> rollback-slot copies of its tail -> ssm_conv (-> silu), as qwen4exp's linear
// attention builds it (build_conv_state_at): one kernel, ggml_cuda_op_ssm_conv_cached
struct ggml_cuda_conv_cached_match {
    const ggml_tensor *       root   = nullptr;   // the state's source (a GET_ROWS of the cache, or any contiguous tensor)
    const ggml_tensor *       x      = nullptr;
    const ggml_tensor *       x0     = nullptr;   // optional 3-source zero-concat split (q_proj, k_proj, v_proj)
    const ggml_tensor *       x1     = nullptr;
    const ggml_tensor *       x2     = nullptr;
    int                       cc1_idx = -1;       // index of concat(q, k, 0) when matched
    int                       cc2_idx = -1;       // index of concat(cc1, v, 0) when matched
    const ggml_tensor *       w      = nullptr;
    const ggml_tensor *       bias   = nullptr;   // optional per-channel bias (Mamba-2 ssm_conv1d_b)
    ggml_tensor *             out    = nullptr;   // ssm_conv, or the bias add / silu after it
    bool                      silu   = false;
    int                       last   = 0;
    ggml_cuda_ssm_conv_slots  slots;
    float *                   row_tail = nullptr; // a prompt batch: the output's rows as ggml_cuda_ssm_conv_out_row, those
                                                  // past the batch's in this block (the window's scratch)
    bool                      has_row_tail = false;
};

static const ggml_tensor * ggml_cuda_view_root(const ggml_tensor * t) {
    while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->view_offs == 0) {
        t = t->src[0];
    }
    return t;
}

// The gated delta net's l2 norm of q and k (rms_norm over heads of 128 of a view of the conv output's first
// channels, then scale) right after the cached conv that produces them (views in between): the conv computes
// it (ggml_cuda_op_ssm_conv_cached, qk_out). Returns the scale node's index, -1 if not.
// true when no node after `from` reads the first n_ch_lo channels of conv_out ([n_ch, n_t, n_s], a row per token): every
// later reader of it is a view whose bytes in a row start at or past them (the gated delta net's v view); a reader
// of conv_out itself, or a view across rows in another way, says no
// whether the product mm reading the F16 / BF16 image of out (ggml_cuda_f16_image_target) is out's only reader in the rest of
// the graph and finds the image still there: every later node that reads out or a view of it is mm or a view, and only
// views and no-ops run between them (no other product could take the scratch's reuse key first). Graphs of other splits
// cannot read it: same rule as ggml_cuda_conv_low_channels_unread
static bool ggml_cuda_only_image_reader(const ggml_cgraph * cgraph, int from, const ggml_tensor * out, const ggml_tensor * mm) {
    if (out->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    bool seen_mm = false;
    for (int j = from + 1; j < cgraph->n_nodes; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        const bool view = ggml_cuda_is_view_or_noop(n);
        if (n == mm) {
            seen_mm = true;
            continue;
        }
        if (!seen_mm && !view) {
            return false;   // a computing node between the producer and its product
        }
        if (view) {
            continue;
        }
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            const ggml_tensor * t = n->src[k];
            if (t == nullptr) {
                continue;
            }
            while (t->view_src) {
                t = t->view_src;
            }
            if (t == out) {
                return false;
            }
        }
    }
    return seen_mm;
}

static bool ggml_cuda_conv_low_channels_unread(const ggml_cgraph * cgraph, int from, const ggml_tensor * conv_out,
        int64_t n_ch_lo) {
    const int64_t rowb = conv_out->nb[1];
    const char * base = (const char *) conv_out->data;
    for (int j = from + 1; j < cgraph->n_nodes; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            const ggml_tensor * t = n->src[k];
            if (!t) {
                continue;
            }
            const ggml_tensor * r = t;
            while (r->view_src) {
                r = r->view_src;
            }
            if (r != conv_out && t != conv_out) {
                continue;
            }
            if (t == conv_out || !t->view_src) {
                return false;
            }
            // (a direct view: its offset, known before the memory is placed)
            const int64_t off = t->view_src == conv_out ? (int64_t) t->view_offs : (const char *) t->data - base;
            if (off < 0) {
                return false;
            }
            // the bytes of a row this view covers: its dimensions below the row stride; those at multiples of it
            // step over rows
            int64_t in_row = ggml_element_size(t);
            for (int d = 0; d < GGML_MAX_DIMS; d++) {
                if (t->ne[d] <= 1) {
                    continue;
                }
                if (t->nb[d] < rowb) {
                    in_row += (t->ne[d] - 1) * t->nb[d];
                } else if (t->nb[d] % rowb != 0) {
                    return false;
                }
            }
            const int64_t c0 = off % rowb;
            if (c0 < n_ch_lo * (int64_t) sizeof(float) || c0 + in_row > rowb) {
                return false;
            }
        }
    }
    return true;
}

static int ggml_cuda_match_conv_l2_norm(const ggml_cgraph * cgraph, int last, const ggml_tensor * conv_out) {
    int j = last + 1;
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        j++;
    }
    if (j + 1 >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * rms = cgraph->nodes[j];
    const ggml_tensor * sc  = cgraph->nodes[j + 1];
    if (rms->op != GGML_OP_RMS_NORM || sc->op != GGML_OP_SCALE || sc->src[0] != rms || ggml_get_op_params_f32(sc, 1) != 0.0f) {
        return -1;
    }
    const ggml_tensor * v = rms->src[0];
    if (v->view_src != conv_out || v->view_offs != 0 || v->type != GGML_TYPE_F32 || v->ne[0] != 128 ||
            v->nb[0] != sizeof(float) || v->nb[1] != 128 * sizeof(float) || v->nb[2] != conv_out->nb[1] ||
            v->ne[2] != conv_out->ne[1] || v->ne[3] != conv_out->ne[2] || (int64_t) v->ne[1] * 128 > conv_out->ne[0] ||
            !ggml_is_contiguous(rms) || !ggml_is_contiguous(sc) || ggml_nelements(sc) != ggml_nelements(v)) {
        return -1;
    }
    return j + 1;
}


// root_absorbed: the state's GET_ROWS is left to the kernel (ggml_cuda_conv_absorbs_gather), which then reads the
// cache rows and never the gathered copy: that copy's memory, dead once the window is built, may hold the output
// layout_only (graph_optimize: no memory placed yet): the nodes and their shapes, not the memory checks
static bool ggml_cuda_match_conv_cached(const ggml_cgraph * cgraph, int ci, ggml_cuda_conv_cached_match & m,
        bool root_absorbed, bool layout_only = false) {
    const ggml_tensor * cc = cgraph->nodes[ci];
    if (cc->op != GGML_OP_CONCAT || cc->type != GGML_TYPE_F32 || ggml_get_op_params_i32(cc, 0) != 0) {
        return false;
    }
    const ggml_tensor * state = cc->src[0];
    const ggml_tensor * x     = cc->src[1];
    const int64_t n_cols = state->ne[0];
    const int64_t n_ch   = state->ne[1];
    const int64_t n_s    = state->ne[2];
    const int64_t n_t    = x->ne[0];
    const ggml_tensor * root = ggml_cuda_view_root(state);
    if (n_cols != 3 || state->type != GGML_TYPE_F32 || !ggml_is_contiguous(state) || state->ne[3] != 1 ||
            x->type != GGML_TYPE_F32 || x->ne[1] != n_ch || x->ne[2] != n_s || x->ne[3] != 1 ||
            n_t < 1 || (n_t > GGML_CUDA_SSM_CONV_CACHED_MAX_T && n_s != 1) || !root || !ggml_is_contiguous(root) ||
            ggml_nelements(root) != ggml_nelements(state)) {
        return false;
    }
    int nodes[64] = { ci };
    int n_nodes = 1;
    int outs[GGML_CUDA_SSM_CONV_CACHED_MAX_SLOTS + 1];   // a copy per slot, and the conv (or its SiLU)
    int n_outs = 0;
    m = {};
    for (int k = ci + 1; k < cgraph->n_nodes && n_nodes < 60; k++) {
        ggml_tensor * n = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(n)) {
            if (n->view_src == cc) {
                nodes[n_nodes++] = k;
            }
            continue;
        }
        if (n->op == GGML_OP_CPY && !m.w) {
            const ggml_tensor * tail = n->src[0];
            const ggml_tensor * dst  = n->src[1];
            if (tail->view_src != cc || tail->ne[0] != 3 || tail->ne[1] != n_ch || tail->ne[2] != n_s ||
                    tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || tail->view_offs % sizeof(float) != 0 ||
                    (int64_t) (tail->view_offs / sizeof(float)) + 3 > 3 + n_t ||
                    dst->type != GGML_TYPE_F32 || dst->ne[0] != 3 * n_ch || dst->ne[1] != n_s || dst->nb[0] != sizeof(float) ||
                    m.slots.n >= GGML_CUDA_SSM_CONV_CACHED_MAX_SLOTS) {
                return false;
            }
            m.slots.dst[m.slots.n]      = (char *) dst->data;
            m.slots.nb1[m.slots.n]      = dst->nb[1];
            m.slots.tail_col[m.slots.n] = (int) (tail->view_offs / sizeof(float));
            m.slots.n++;
            nodes[n_nodes++] = k;
            outs[n_outs++]   = k;
            continue;
        }
        if (n->op == GGML_OP_SSM_CONV && !m.w && n->src[0] == cc) {
            const ggml_tensor * w = n->src[1];
            if (w->type != GGML_TYPE_F32 || w->ne[0] != 4 || w->ne[1] != n_ch || w->nb[0] != sizeof(float) ||
                    n->type != GGML_TYPE_F32 || !ggml_is_contiguous(n)) {
                return false;
            }
            m.w   = w;
            m.out = n;
            m.last = k;
            nodes[n_nodes++] = k;
            continue;
        }
        if (m.w && !m.bias && !m.silu && n->op == GGML_OP_ADD &&
                (n->src[0] == m.out || n->src[1] == m.out) && ggml_is_contiguous(n)) {
            GGML_DEV_ENV_BOOL(conv_bias_fuse, "GGML_CUDA_SSM_CONV_BIAS_FUSE", true);
            const ggml_tensor * b = (n->src[0] == m.out) ? n->src[1] : n->src[0];
            if (conv_bias_fuse && b && b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) &&
                    ggml_nelements(b) == n_ch && b->ne[0] == n_ch) {
                m.bias = b;
                m.out  = n;
                m.last = k;
                nodes[n_nodes++] = k;
                continue;
            }
        }
        if (m.w && n->op == GGML_OP_UNARY && ggml_get_unary_op(n) == GGML_UNARY_OP_SILU && n->src[0] == m.out &&
                ggml_is_contiguous(n)) {
            m.out  = n;
            m.silu = true;
            m.last = k;
            nodes[n_nodes++] = k;
        }
        break;
    }
    if (!m.w || m.slots.n == 0) {
        return false;
    }
    outs[n_outs++] = m.last;
    enum ggml_op ops[64];
    for (int j = 0; j < n_nodes; j++) {
        ops[j] = cgraph->nodes[nodes[j]]->op;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, nodes, n_nodes, ops, outs, n_outs)) {
        return false;
    }
    // Check optional 3-source zero-concat upstream chain: cc1 = concat(q, k, 0) -> cc2 = concat(cc1, v, 0) -> reshape -> transpose -> conv_input.
    static const bool zero_concat_on = !getenv("GGML_CUDA_CONV_ZERO_CONCAT") || atoi(getenv("GGML_CUDA_CONV_ZERO_CONCAT")) != 0;
    if (zero_concat_on && x->nb[1] == sizeof(float) && x->nb[0] == (size_t) n_ch * sizeof(float) &&
            x->nb[2] == (size_t) (n_ch * n_t) * sizeof(float) && x->view_offs == 0) {
        const ggml_tensor * x_base = (x->op == GGML_OP_TRANSPOSE && x->view_offs == 0) ? x->src[0] : x;
        const ggml_tensor * cc2 = ggml_cuda_view_root(x_base);
        if (cc2 && cc2 != x && cc2->op == GGML_OP_CONCAT && cc2->type == GGML_TYPE_F32 &&
                ggml_get_op_params_i32(cc2, 0) == 0 && !(cc2->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                ggml_is_contiguous(cc2) && cc2->ne[0] == n_ch && cc2->ne[1] == n_t * n_s &&
                cc2->ne[2] == 1 && cc2->ne[3] == 1) {
            const ggml_tensor * cc1 = cc2->src[0];
            const ggml_tensor * vx2 = cc2->src[1];
            if (cc1 && vx2 && cc1->op == GGML_OP_CONCAT && cc1->type == GGML_TYPE_F32 &&
                    ggml_get_op_params_i32(cc1, 0) == 0 && !(cc1->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    ggml_is_contiguous(cc1) && cc1->ne[1] == n_t * n_s && cc1->ne[2] == 1 && cc1->ne[3] == 1 &&
                    vx2->type == GGML_TYPE_F32 && ggml_is_contiguous(vx2) && vx2->ne[1] == n_t * n_s &&
                    vx2->ne[2] == 1 && vx2->ne[3] == 1) {
                const ggml_tensor * vx0 = cc1->src[0];
                const ggml_tensor * vx1 = cc1->src[1];
                if (vx0 && vx1 && vx0->type == GGML_TYPE_F32 && vx1->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(vx0) && ggml_is_contiguous(vx1) &&
                        vx0->ne[1] == n_t * n_s && vx1->ne[1] == n_t * n_s &&
                        vx0->ne[2] == 1 && vx0->ne[3] == 1 && vx1->ne[2] == 1 && vx1->ne[3] == 1 &&
                        (vx0->ne[0] % 128) == 0 && (vx1->ne[0] % 128) == 0 &&
                        vx0->ne[0] + vx1->ne[0] + vx2->ne[0] == n_ch) {
                    int k = ci - 1;
                    while (k >= 0 && (ggml_cuda_is_view_or_noop(cgraph->nodes[k]) ||
                            (root_absorbed && cgraph->nodes[k] == root && root->op == GGML_OP_GET_ROWS))) {
                        k--;
                    }
                    if (k >= 1 && cgraph->nodes[k] == cc2 && cgraph->nodes[k - 1] == cc1) {
                        const int c1_idx = k - 1;
                        const int c2_idx = k;
                        // Verify neither cc1 nor cc2 is read outside [c1_idx .. ci]
                        bool external_use = false;
                        for (int j = 0; j < cgraph->n_nodes && !external_use; j++) {
                            if (j >= c1_idx && j <= ci) {
                                continue;
                            }
                            const ggml_tensor * nj = cgraph->nodes[j];
                            for (int q = 0; q < GGML_MAX_SRC; q++) {
                                const ggml_tensor * sq = nj->src[q];
                                if (sq && (sq == cc1 || sq == cc2 || sq->view_src == cc1 || sq->view_src == cc2)) {
                                    external_use = true;
                                    break;
                                }
                            }
                        }
                        if (!external_use) {
                            m.x0 = vx0;
                            m.x1 = vx1;
                            m.x2 = vx2;
                            m.cc1_idx = c1_idx;
                            m.cc2_idx = c2_idx;
                        }
                    }
                }
            }
        }
    }
    if (layout_only) {
        m.root = root;
        m.x    = x;
        return true;
    }
    // the output overlaps nothing the kernel reads
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (!a || !b || !a->data || !b->data) {
            return false;
        }
        const char * al = (const char *) a->data, * ah = al + ggml_nbytes(a);
        const char * bl = (const char *) b->data, * bh = bl + ggml_nbytes(b);
        return al < bh && bl < ah;
    };
    const ggml_tensor * reads[7] = {
        root, root->op == GGML_OP_GET_ROWS ? root->src[0] : root,
        m.x1 ? m.x0 : x, m.w, m.x1, m.x2, m.bias
    };
    // ggml-alloc may give the output the memory of x (dead once the window is built): a thread loads its
    // channel of x for every token before writing, and element (t, c) of the output sits where element
    // (t, c) of x does when x is the transposed [n_ch, n_t] tensor, so that exact alias is safe
    // (a prompt's batch: its chunks read the inputs before them, which the previous chunk's outputs would overwrite:
    // the outputs of those tokens go to rows after the batch's, GGML_TENSOR_FLAG_ROW_TAIL, ggml_cuda_conv_alias_root)
    {
        const ggml_tensor * tail = cgraph->nodes[ci]->src[GGML_SCHED_SCRATCH_SRC];
        const bool has = n_t > GGML_CUDA_SSM_CONV_CACHED_MAX_T && n_s == 1 && (m.out->flags & GGML_TENSOR_FLAG_ROW_TAIL) != 0;
        GGML_ASSERT(!has || (tail != nullptr && ggml_nbytes(tail) >=
            (size_t) ggml_cuda_ssm_conv_tail_rows(n_t, ggml_cuda_ssm_conv_long_t()) * (size_t) n_ch * sizeof(float)));
        m.row_tail = has ? (float *) tail->data : nullptr;
        m.has_row_tail = has;
    }
    const bool x_alias_ok = !m.x1 && (n_t <= GGML_CUDA_SSM_CONV_CACHED_MAX_T || m.has_row_tail) && m.out->data == x->data && x->nb[1] == sizeof(float) &&
                            x->nb[0] == (size_t) n_ch * sizeof(float) && x->nb[2] == (size_t) (n_ch * n_t) * sizeof(float);
    for (const ggml_tensor * r : reads) {
        if (!r) {
            continue;
        }
        if (r == root && root_absorbed && root->op == GGML_OP_GET_ROWS) {
            continue;
        }
        if (overlap(m.out, r) && !(r == x && x_alias_ok)) {
            return false;
        }
    }
    m.root = root;
    m.x    = x;
    return true;
}

// The conv state's GET_ROWS (one cache row per sequence) left to the cached ssm_conv that reads it: one
// sequence only (a thread may then write the row it read), nothing in between writes the cache or the
// row indices (see ggml_cuda_gdn_absorbs_gather), the gathered rows read by nothing else.
static bool ggml_cuda_conv_absorbs_gather(const ggml_cgraph * cgraph, int idx) {
    const ggml_tensor * gr = cgraph->nodes[idx];
    if (gr->op != GGML_OP_GET_ROWS || gr->ne[1] != 1 || gr->src[0]->type != GGML_TYPE_F32 ||
            gr->src[1]->type != GGML_TYPE_I32 || gr->src[0]->nb[0] != sizeof(float) || (gr->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const ggml_tensor * src = gr->src[0];
    const ggml_tensor * ids = gr->src[1];
    const char * slo = (const char *) src->data, * shi = slo + ggml_nbytes(src);
    const char * ilo = (const char *) ids->data, * ihi = ilo + ggml_nbytes(ids);
    for (int k = idx + 1; k < cgraph->n_nodes; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (n->op == GGML_OP_CONCAT && ggml_cuda_view_root(n->src[0]) == gr) {
            static const bool force_conv_rescue_on = getenv("GGML_CUDA_CONV_FORCE_RESCUE") && atoi(getenv("GGML_CUDA_CONV_FORCE_RESCUE")) > 0;
            if (force_conv_rescue_on && (n->flags & GGML_TENSOR_FLAG_ELIDED) != 0) {
                return false;
            }
            ggml_cuda_conv_cached_match m;
            if (!ggml_cuda_match_conv_cached(cgraph, k, m, true)) {
                return false;
            }
            // nothing after reads the gathered rows (the concat's views are inside the fused group)
            for (int j = m.last + 1; j < cgraph->n_nodes; j++) {
                for (int q = 0; q < GGML_MAX_SRC; q++) {
                    const ggml_tensor * sq = cgraph->nodes[j]->src[q];
                    if (sq && ggml_cuda_view_root(sq) == gr) {
                        return false;
                    }
                }
            }
            return true;
        }
        if (!ggml_cuda_is_view_or_noop(n)) {
            for (int q = 0; q < GGML_MAX_SRC; q++) {
                const ggml_tensor * sq = n->src[q];
                if (sq && ggml_cuda_view_root(sq) == gr) {
                    return false;   // another reader before the concat
                }
            }
            if (n->data && ggml_nbytes(n) > 0) {
                const char * lo = (const char *) n->data, * hi = lo + ggml_nbytes(n);
                if ((lo < shi && slo < hi) || (lo < ihi && ilo < hi)) {
                    return false;
                }
            }
        }
    }
    return false;
}

static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_q     = gdn->src[0];
    const ggml_tensor * src_v     = gdn->src[2];
    const ggml_tensor * src_state = gdn->src[5];
    const int64_t       S_k       = src_q->ne[0];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_state->ne[2];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_k * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    // a token of several recurrence steps snapshots every snap_stride steps (ggml_gated_delta_net_set_snap_stride)
    const int64_t       snap_stride = std::max<int32_t>(1, ggml_get_op_params_i32(gdn, 1));
    const int64_t       n_written = std::min<int64_t>(n_tokens / snap_stride, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}
static bool ggml_cuda_fusion_disabled();

// the deferred commits of the gated delta nets (ggml_gated_delta_net_set_replay) of a verification pass made at the
// start of the graph, one kernel per layer, instead of inside each layer's kernel: the 2 MiB state a layer writes
// otherwise sits dirty in the L2 right before its FFN, whose reads write it back (gate 37.4 -> 43.7 us after a GDN
// layer, 16 Dec.). As Citron's qwen4_delta_commit. Only when every replayed node takes its state through an absorbed
// gather of the cache rows and writes it there (the fused cache), outside the chunked kernels.
// GGML_CUDA_GDN_PRECOMMIT=1 (off by default: 16 Dec., verification of width 5, +235 us per graph, the commits
// 30 x 6.5 us against a gate gain of 0 - 1.3 us after a GDN layer)
static void ggml_cuda_gdn_precommit(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph) {
    static const bool on = getenv("GGML_CUDA_GDN_PRECOMMIT") && atoi(getenv("GGML_CUDA_GDN_PRECOMMIT")) != 0;
    if (!on || ggml_cuda_fusion_disabled()) {
        return;
    }
    std::vector<const ggml_tensor *> gathers;
    std::vector<std::pair<int, ggml_cuda_gated_delta_net_fused_cache>> todo;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * n = cgraph->nodes[i];
        if (n->op == GGML_OP_GET_ROWS && ggml_cuda_gdn_absorbs_gather(cgraph, i)) {
            gathers.push_back(n);
            continue;
        }
        if (n->op != GGML_OP_GATED_DELTA_NET || n->src[6] == nullptr) {
            continue;
        }
        ggml_cuda_gated_delta_net_fused_cache fc;
        if (ggml_get_op_params_i32(n, 0) != 1 || n->src[3]->ne[0] != 1 || n->src[2]->ne[3] != 1 ||
                ggml_cuda_gdn_wmma_usable(n) || n->src[0]->ne[0] != n->src[2]->ne[0] ||
                ggml_cuda_try_gdn_cache_fusion(cgraph, i, fc) <= 0) {
            return;
        }
        const ggml_tensor * t = n->src[5];
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->view_offs == 0) {
            t = t->src[0];
        }
        if (std::find(gathers.begin(), gathers.end(), t) == gathers.end()) {
            return;
        }
        todo.push_back({ i, fc });
    }
    if (todo.empty()) {
        return;
    }
    for (const ggml_tensor * g : gathers) {
        ctx.gdn_gathers.insert(g);
    }
    for (auto & [i, fc] : todo) {
        ggml_cuda_op_gated_delta_net_commit(ctx, cgraph->nodes[i], fc);
    }
    ctx.gdn_precommit = true;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]) {
            args.prob_bias = true;
            node_idx++;
        }
        // RESHAPE/ADD -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT) {
            return false;
        }

        if (args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        } else if (!args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 2]) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // one block reads all logits before it writes, so logits may alias the out nodes
    const ggml_tensor * logits_may_alias = nullptr;
    if (is_topk_moe && ggml_nrows(cgraph->nodes[node_idx]) <= TOPK_MOE_ROWS_PER_BLOCK) {
        logits_may_alias = cgraph->nodes[node_idx]->src[0];
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == logits_may_alias) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    // DIAGNOSTIC (GGML_CUDA_FUSION_REFUSALS=1): the fusions the placement refuses, each node name once
    if (!is_ok && getenv("GGML_CUDA_FUSION_REFUSALS")) {
        static std::mutex mu;
        static std::set<std::string> seen;
        std::lock_guard<std::mutex> lock(mu);
        const std::string name = std::string(ggml_op_desc(cgraph->nodes[node_idx])) + " " + cgraph->nodes[node_idx]->name +
            " x" + std::to_string(node_count) + " ne1=" + std::to_string(cgraph->nodes[node_idx]->ne[1]);
        if (seen.insert(name).second) {
            GGML_LOG_INFO("fusion refused by overlap: %s\n", name.c_str());
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       weighted     = nullptr;   // the last MUL (experts x weights), whose views the adds sum
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS || n_tokens <= 0) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.weighted     = const_cast<ggml_tensor *>(weighted);
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        //rms norm only supports F32
        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        if (add && (add->src[0]->type != GGML_TYPE_F32 ||
            add->src[1]->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32) ) {
            return false;
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        // Allow disjoint buffers or exact in-place (src0->data == dst->data); reject partial overlap
        // because ggml-alloc frees scale->src[0] after scale while scale2 is allocated two nodes later.
        const ggml_tensor * src0 = scale->src[0];
        if (src0->data && scale2->data && src0->data != scale2->data) {
            const uintptr_t a0 = (uintptr_t) src0->data;
            const uintptr_t a1 = a0 + (src0->buffer ? ggml_backend_buft_get_alloc_size(src0->buffer->buft, src0) : ggml_nbytes(src0));
            const uintptr_t b0 = (uintptr_t) scale2->data;
            const uintptr_t b1 = b0 + (scale2->buffer ? ggml_backend_buft_get_alloc_size(scale2->buffer->buft, scale2) : ggml_nbytes(scale2));
            if (a0 < b1 && b0 < a1) {
                return false;
            }
        }

        return true;
    }

    return false;
}

static bool ggml_cuda_match_softcap_relu_sqr(const ggml_cgraph * cgraph, int i) {
    GGML_DEV_ENV_BOOL(on, "GGML_CUDA_SOFTCAP_RELU_SQR", true);
    if (!on || i + 4 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * s1   = cgraph->nodes[i];
    const ggml_tensor * tanh = cgraph->nodes[i + 1];
    const ggml_tensor * s2   = cgraph->nodes[i + 2];
    const ggml_tensor * relu = cgraph->nodes[i + 3];
    const ggml_tensor * sqr  = cgraph->nodes[i + 4];
    if (s1->op != GGML_OP_SCALE || tanh->op != GGML_OP_UNARY || s2->op != GGML_OP_SCALE ||
            relu->op != GGML_OP_UNARY || sqr->op != GGML_OP_SQR) {
        return false;
    }
    if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH || ggml_get_unary_op(relu) != GGML_UNARY_OP_RELU) {
        return false;
    }
    if (tanh->src[0] != s1 || s2->src[0] != tanh || relu->src[0] != s2 || sqr->src[0] != relu) {
        return false;
    }
    if (s1->src[0]->type != GGML_TYPE_F32 || sqr->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(s1->src[0]) || !ggml_is_contiguous(sqr)) {
        return false;
    }
    if (ggml_get_op_params_f32(s1, 1) != 0.0f || ggml_get_op_params_f32(s2, 1) != 0.0f) {
        return false;
    }
    const int nodes[5] = { i, i + 1, i + 2, i + 3, i + 4 };
    const enum ggml_op ops[5] = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR };
    const int out = i + 4;
    if (!ggml_can_fuse_subgraph_ext(cgraph, nodes, 5, ops, &out, 1)) {
        return false;
    }
    // Allow disjoint buffers or exact in-place (src0->data == sqr->data); reject partial overlap
    // because ggml-alloc frees s1->src[0] after s1 while sqr is allocated four nodes later.
    const ggml_tensor * src0 = s1->src[0];
    if (src0->data && sqr->data && src0->data != sqr->data) {
        const uintptr_t a0 = (uintptr_t) src0->data;
        const uintptr_t a1 = a0 + (src0->buffer ? ggml_backend_buft_get_alloc_size(src0->buffer->buft, src0) : ggml_nbytes(src0));
        const uintptr_t b0 = (uintptr_t) sqr->data;
        const uintptr_t b1 = b0 + (sqr->buffer ? ggml_backend_buft_get_alloc_size(sqr->buffer->buft, sqr) : ggml_nbytes(sqr));
        if (a0 < b1 && b0 < a1) {
            return false;
        }
    }
    return true;
}

static bool ggml_cuda_match_wres_read_rms_norm(const ggml_cgraph * cgraph, int i, bool check_data) {
    GGML_DEV_ENV_BOOL(on, "GGML_CUDA_WRES_FUSE", true);
    if (!on || i + 3 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * mm  = cgraph->nodes[i];
    const ggml_tensor * rs  = cgraph->nodes[i + 1];
    const ggml_tensor * rms = cgraph->nodes[i + 2];
    const ggml_tensor * mul = cgraph->nodes[i + 3];
    if (mm->op != GGML_OP_MUL_MAT || rs->op != GGML_OP_RESHAPE ||
            rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL) {
        return false;
    }
    if (rs->src[0] != mm || rms->src[0] != rs || (mul->src[0] != rms && mul->src[1] != rms)) {
        return false;
    }
    const ggml_tensor * w       = mm->src[0];
    const ggml_tensor * streams = mm->src[1];
    const ggml_tensor * norm_w  = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const int64_t S = w->ne[0];
    if (S < 2 || S > 8 || w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 ||
            streams->ne[0] != S || streams->ne[2] != 1 || streams->ne[3] != 1 ||
            rs->ne[2] != 1 || rs->ne[3] != 1 || rs->ne[0] * rs->ne[1] != streams->ne[1] ||
            norm_w->ne[0] != rs->ne[0] || norm_w->ne[1] != 1 || norm_w->ne[2] != 1 || norm_w->ne[3] != 1) {
        return false;
    }
    if (w->type != GGML_TYPE_F32 || streams->type != GGML_TYPE_F32 ||
            norm_w->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(w) || !ggml_is_contiguous(streams) ||
            !ggml_is_contiguous(norm_w) || !ggml_is_contiguous(mul)) {
        return false;
    }
    const int nodes[4] = { i, i + 1, i + 2, i + 3 };
    const enum ggml_op ops[4] = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_MUL };
    const int out = i + 3;
    if (!ggml_can_fuse_subgraph_ext(cgraph, nodes, 4, ops, &out, 1)) {
        return false;
    }
    if (check_data) {
        const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
            const char * a0 = (const char *) a->data, * a1 = a0 + ggml_nbytes(a);
            const char * b0 = (const char *) b->data, * b1 = b0 + ggml_nbytes(b);
            return a0 < b1 && b0 < a1;
        };
        if (overlaps(mul, streams) || overlaps(mul, w) || overlaps(mul, norm_w)) {
            return false;
        }
    }
    return true;
}

static bool ggml_cuda_match_wres_write(const ggml_cgraph * cgraph, int i, bool check_data) {
    GGML_DEV_ENV_BOOL(on, "GGML_CUDA_WRES_FUSE", true);
    if (!on || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * mm_wu  = cgraph->nodes[i];
    const ggml_tensor * mm_mix = cgraph->nodes[i + 1];
    const ggml_tensor * add    = cgraph->nodes[i + 2];
    if (mm_wu->op != GGML_OP_MUL_MAT || mm_mix->op != GGML_OP_MUL_MAT || add->op != GGML_OP_ADD) {
        return false;
    }
    if (!((add->src[0] == mm_wu && add->src[1] == mm_mix) || (add->src[0] == mm_mix && add->src[1] == mm_wu))) {
        return false;
    }
    const ggml_tensor * w       = mm_wu->src[0];
    const ggml_tensor * u       = mm_wu->src[1];
    const ggml_tensor * mix     = mm_mix->src[0];
    const ggml_tensor * streams = mm_mix->src[1];
    const int64_t S = mix->ne[0];
    if (S < 2 || S > 8 || mix->ne[1] != S || mix->ne[2] != 1 || mix->ne[3] != 1 ||
            w->ne[0] != 1 || w->ne[1] != S || w->ne[2] != 1 || w->ne[3] != 1 ||
            u->ne[0] != 1 || u->ne[1] != streams->ne[1] || u->ne[2] != 1 || u->ne[3] != 1 ||
            streams->ne[0] != S || streams->ne[2] != 1 || streams->ne[3] != 1) {
        return false;
    }
    if (w->type != GGML_TYPE_F32 || u->type != GGML_TYPE_F32 ||
            (mix->type != GGML_TYPE_F32 && mix->type != GGML_TYPE_F16 && mix->type != GGML_TYPE_BF16) ||
            streams->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(w) || !ggml_is_contiguous(u) || !ggml_is_contiguous(mix) ||
            !ggml_is_contiguous(streams) || !ggml_is_contiguous(add)) {
        return false;
    }
    const int nodes[3] = { i, i + 1, i + 2 };
    const enum ggml_op ops[3] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_ADD };
    const int out = i + 2;
    if (!ggml_can_fuse_subgraph_ext(cgraph, nodes, 3, ops, &out, 1)) {
        return false;
    }
    if (check_data) {
        const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
            const char * a0 = (const char *) a->data, * a1 = a0 + ggml_nbytes(a);
            const char * b0 = (const char *) b->data, * b1 = b0 + ggml_nbytes(b);
            return a0 < b1 && b0 < a1;
        };
        if (overlaps(add, u) || overlaps(add, w) || overlaps(add, mix)) {
            return false;
        }
        if (overlaps(add, streams) && add->data != streams->data) {
            return false;
        }
    }
    return true;
}

// WP 5.1 (GGML_CUDA_WRES_FUSE_WRITE_READ=1): matches
//   [optional add(u1, u2) -> 0..2 reshapes ->] wres_write -> wres_read_rms_norm [-> wres_read_rms_norm]
struct ggml_cuda_wres_write_read_match {
    int w_idx    = -1;
    int r0_idx   = -1;
    int r1_idx   = -1;
    int last_idx = -1;
    const ggml_tensor * u1 = nullptr;
    const ggml_tensor * u2 = nullptr;
};

static bool ggml_cuda_match_wres_write_read(const ggml_cgraph * cgraph, int i, bool check_data,
        ggml_cuda_wres_write_read_match * out) {
    GGML_DEV_ENV_BOOL(on, "GGML_CUDA_WRES_FUSE_WRITE_READ", false);
    if (!on || i < 0 || i + 6 >= cgraph->n_nodes) {
        return false;
    }

    int w_idx = i;
    const ggml_tensor * u1 = nullptr;
    const ggml_tensor * u2 = nullptr;

    const ggml_tensor * first = cgraph->nodes[i];
    if (first->op == GGML_OP_ADD) {
        const ggml_tensor * s0 = first->src[0];
        const ggml_tensor * s1 = first->src[1];
        if (!s0 || !s1 || first->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(first) || !ggml_is_contiguous(s0) || !ggml_is_contiguous(s1) ||
                !ggml_are_same_shape(first, s0) || !ggml_are_same_shape(first, s1)) {
            return false;
        }
        int k = i + 1;
        while (k < cgraph->n_nodes && k <= i + 2 && cgraph->nodes[k]->op == GGML_OP_RESHAPE) {
            ++k;
        }
        w_idx = k;
        if (!ggml_cuda_match_wres_write(cgraph, w_idx, false)) {
            return false;
        }
        const ggml_tensor * mm_wu = cgraph->nodes[w_idx];
        const ggml_tensor * u_src = mm_wu->src[1];
        const bool u_from_add = (u_src == first) ||
                (u_src->view_src == first && u_src->view_offs == 0 && ggml_nelements(u_src) == ggml_nelements(first));
        if (!u_from_add) {
            return false;
        }
        // Verify `first` (add(u1, u2)) has no consumer outside the reshape -> mm_wu chain.
        for (int j = w_idx + 1; j < cgraph->n_nodes; ++j) {
            const ggml_tensor * nj = cgraph->nodes[j];
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = nj->src[s];
                if (!src) continue;
                const ggml_tensor * root = src->view_src ? src->view_src : src;
                if (src == first || root == first || src == u_src) {
                    return false;
                }
            }
        }
        u1 = s0;
        u2 = s1;
    } else {
        if (!ggml_cuda_match_wres_write(cgraph, w_idx, false)) {
            return false;
        }
        u1 = cgraph->nodes[w_idx]->src[1];
    }

    const int r0_idx = w_idx + 3;
    if (!ggml_cuda_match_wres_read_rms_norm(cgraph, r0_idx, false)) {
        return false;
    }

    const ggml_tensor * mm_wu       = cgraph->nodes[w_idx];
    const ggml_tensor * mm_mix      = cgraph->nodes[w_idx + 1];
    const ggml_tensor * add_streams = cgraph->nodes[w_idx + 2];
    const ggml_tensor * mm0         = cgraph->nodes[r0_idx];
    const ggml_tensor * mul0        = cgraph->nodes[r0_idx + 3];
    static const int64_t wres_fuse_max_t = getenv("GGML_CUDA_WRES_FUSE_MAX_T") ? atoll(getenv("GGML_CUDA_WRES_FUSE_MAX_T")) : 64;
    if (wres_fuse_max_t > 0 && mul0->ne[1] > wres_fuse_max_t) {
        return false;
    }
    if (mm0->src[1] != add_streams || add_streams->ne[0] != mm_mix->src[0]->ne[0] ||
            add_streams->ne[1] != mul0->ne[0] * mul0->ne[1]) {
        return false;
    }

    static const bool read2_on = !getenv("GGML_CUDA_WRES_READ2") || atoi(getenv("GGML_CUDA_WRES_READ2")) != 0;
    int r1_idx = -1;
    if (read2_on && ggml_cuda_match_wres_read_rms_norm(cgraph, r0_idx + 4, false)) {
        const ggml_tensor * mm1  = cgraph->nodes[r0_idx + 4];
        const ggml_tensor * mul1 = cgraph->nodes[r0_idx + 7];
        if (mm1->src[1] == add_streams && mul1->ne[0] == mul0->ne[0] && mul1->ne[1] == mul0->ne[1]) {
            r1_idx = r0_idx + 4;
        }
    }

    if (check_data) {
        const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
            if (!a || !b || !a->data || !b->data) return false;
            const char * a0 = (const char *) a->data, * a1 = a0 + ggml_nbytes(a);
            const char * b0 = (const char *) b->data, * b1 = b0 + ggml_nbytes(b);
            return a0 < b1 && b0 < a1;
        };
        const ggml_tensor * st_in   = mm_mix->src[1];
        const ggml_tensor * w_write = mm_wu->src[0];
        const ggml_tensor * mix     = mm_mix->src[0];
        const ggml_tensor * rw0     = mm0->src[0];
        const ggml_tensor * nw0     = mul0->src[0] == cgraph->nodes[r0_idx + 2] ? mul0->src[1] : mul0->src[0];

        if (overlaps(add_streams, st_in) && add_streams->data != st_in->data) {
            return false;
        }
        if (overlaps(add_streams, u1) || overlaps(add_streams, u2) ||
                overlaps(add_streams, w_write) || overlaps(add_streams, mix) ||
                overlaps(add_streams, rw0) || overlaps(add_streams, nw0)) {
            return false;
        }
        if (overlaps(mul0, st_in) || overlaps(mul0, add_streams) ||
                overlaps(mul0, u1) || overlaps(mul0, u2) ||
                overlaps(mul0, w_write) || overlaps(mul0, mix) ||
                overlaps(mul0, rw0) || overlaps(mul0, nw0)) {
            return false;
        }
        if (r1_idx >= 0) {
            const ggml_tensor * mm1  = cgraph->nodes[r1_idx];
            const ggml_tensor * mul1 = cgraph->nodes[r1_idx + 3];
            const ggml_tensor * rw1  = mm1->src[0];
            const ggml_tensor * nw1  = mul1->src[0] == cgraph->nodes[r1_idx + 2] ? mul1->src[1] : mul1->src[0];
            if (overlaps(add_streams, rw1) || overlaps(add_streams, nw1) ||
                    overlaps(mul0, rw1) || overlaps(mul0, nw1) || overlaps(mul0, mul1) ||
                    overlaps(mul1, st_in) || overlaps(mul1, add_streams) ||
                    overlaps(mul1, u1) || overlaps(mul1, u2) ||
                    overlaps(mul1, w_write) || overlaps(mul1, mix) ||
                    overlaps(mul1, rw0) || overlaps(mul1, nw0) ||
                    overlaps(mul1, rw1) || overlaps(mul1, nw1)) {
                r1_idx = -1; // still safe to fuse write + read0
            }
        }
    }

    if (out) {
        out->w_idx    = w_idx;
        out->r0_idx   = r0_idx;
        out->r1_idx   = r1_idx;
        out->last_idx = r1_idx >= 0 ? (r1_idx + 3) : (r0_idx + 3);
        out->u1       = u1;
        out->u2       = u2;
    }
    return true;
}

// try and fuse nodes and return the number of nodes to skip
static bool ggml_cuda_fusion_disabled() {
    GGML_DEV_ENV_BOOL(disable_fusion, "GGML_CUDA_DISABLE_FUSION", false);
    return disable_fusion;
}

// the nodes of the fused mean of gathered rows starting at GET_ROWS node i (ggml_cuda_try_fuse), 0 if it does not apply
// plan: by the graph alone, before the tensors have an address
static int ggml_cuda_get_rows_mean_match(const ggml_cgraph * cgraph, int i, int * n_group_out, bool plan = false) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op == GGML_OP_GET_ROWS && node->type == GGML_TYPE_F32 && i + 4 < cgraph->n_nodes &&
            (node->src[0]->type == GGML_TYPE_Q8_0 || node->src[0]->type == GGML_TYPE_Q4_0) &&
            node->src[1]->type == GGML_TYPE_I32 && ggml_is_contiguous(node->src[1]) && ggml_is_contiguous(node) &&
            node->ne[2] == 1 && node->ne[3] == 1 && node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1) {
        const ggml_tensor * rs = cgraph->nodes[i + 1];
        const int n_group = rs->op == GGML_OP_RESHAPE && rs->src[0] == node && rs->ne[3] == 1 ? (int) rs->ne[1] : 0;
        const int count = 2 + 2*n_group + 1;   // GET_ROWS, RESHAPE, (VIEW, CONT|ADD) per member, SCALE
        if (n_group >= 2 && n_group <= 8 && i + count <= cgraph->n_nodes && node->ne[0] % 2 == 0) {
            bool ok = true;
            const ggml_tensor * prev = nullptr;
            for (int k = 0; k < n_group && ok; ++k) {
                const ggml_tensor * view = cgraph->nodes[i + 2 + 2*k];
                const ggml_tensor * op   = cgraph->nodes[i + 3 + 2*k];
                ok = view->op == GGML_OP_VIEW && view->src[0] == rs && view->view_offs == (size_t) k*rs->nb[1] &&
                     view->ne[0] == rs->ne[0] && view->ne[1] == rs->ne[2] && view->ne[2] == 1 && view->ne[3] == 1 &&
                     view->nb[1] == rs->nb[2] && op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
                     ggml_are_same_shape(op, view) &&
                     (k == 0 ? op->op == GGML_OP_CONT && op->src[0] == view
                             : op->op == GGML_OP_ADD && op->src[0] == prev && op->src[1] == view);
                prev = op;
            }
            const ggml_tensor * scale = cgraph->nodes[i + count - 1];
            if (ok && scale->op == GGML_OP_SCALE && scale->src[0] == prev && ggml_is_contiguous(scale) &&
                    scale->type == GGML_TYPE_F32) {
                enum ggml_op ops[2 + 2*8 + 1];
                for (int k = 0; k < count; ++k) {
                    ops[k] = cgraph->nodes[i + k]->op;
                }
                const int out_idx = i + count - 1;
                // the output must not cover the rows or the indices the kernel reads
                const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
                    const char * a0 = (const char *) a->data; const char * b0 = (const char *) b->data;
                    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
                };
                if (ggml_can_fuse_subgraph(cgraph, i, count, ops, &out_idx, 1) &&
                        (plan || (!overlaps(scale, node->src[0]) && !overlaps(scale, node->src[1])))) {
                    *n_group_out = n_group;
                    return count;
                }
            }
        }
    }
    return 0;
}

// the SET_ROWS (its index) of a Q8_0 row padded with zeros starting at FILL node i (ggml_cuda_try_fuse), -1 if none
static int ggml_cuda_set_rows_padded_match(const ggml_cgraph * cgraph, int i) {
    GGML_DEV_ENV_SET(disabled, "GGML_CUDA_DISABLE_SET_ROWS_PADDED");
    const ggml_tensor * node = cgraph->nodes[i];
    if (disabled || node->op != GGML_OP_FILL || node->type != GGML_TYPE_F32 || ggml_get_op_params_f32(node, 0) != 0.0f ||
            i + 2 >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * cat = cgraph->nodes[i + 1];
    int nodes[8] = { i, i + 1 };
    ggml_op ops[8] = { GGML_OP_FILL, GGML_OP_CONCAT };
    int n = 2;
    int k = i + 2;
    const ggml_tensor * src = nullptr;
    while (k < cgraph->n_nodes && n < 7 && ggml_cuda_is_view_or_noop(cgraph->nodes[k]) && cgraph->nodes[k]->view_src == cat &&
           cgraph->nodes[k]->view_offs == 0) {
        nodes[n] = k;
        ops[n++] = cgraph->nodes[k]->op;
        k++;
    }
    const ggml_tensor * sr = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
    if (sr && sr->op == GGML_OP_SET_ROWS) {
        src = sr->src[0];
    }
    const ggml_tensor * values = cat->src[0];
    if (src && (src == cat || (src->view_src == cat && src->view_offs == 0)) && cat->op == GGML_OP_CONCAT &&
            cat->src[1] == node && ggml_get_op_params_i32(cat, 0) == 0 && ggml_is_contiguous(cat) &&
            sr->type == GGML_TYPE_Q8_0 && values->type == GGML_TYPE_F32 && ggml_is_contiguous(values) &&
            values->ne[0] % QK8_0 == 0 && ggml_nrows(values) == ggml_nrows(src) && ggml_is_contiguous(src)) {
        nodes[n] = k;
        ops[n++] = GGML_OP_SET_ROWS;
        if (ggml_can_fuse_subgraph_ext(cgraph, nodes, n, ops, &k, 1)) {
            return k;
        }
    }
    return -1;
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst);

// a MoE router left to the hosted MoE block's entry kernel (k_moe_hosted_enter computes it with mul_mat_vec_f's
// arithmetic, its top-k waiting for it): BF16 weights of TOPK_MOE_HOSTED_N_EXPERT rows in device memory, a few
// contiguous F32 columns, the layout mul_mat_vec_f reads 4 values at a time with 256 threads, the next node reading the
// logits and a hosted block after it. GGML_CUDA_MOE_ROUTER=0: launched by its node
static bool ggml_cuda_router_defer_ok(const ggml_cgraph * cgraph, int i) {
    GGML_DEV_ENV_BOOL(on, "GGML_CUDA_MOE_ROUTER", true);
    const ggml_tensor * node = cgraph->nodes[i];
    if (!on || node->op != GGML_OP_MUL_MAT || i + 1 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * y = node->src[1];
    const int64_t k = w->ne[0];
    // DIAGNOSTIC (GGML_CUDA_MOE_ROUTER_DIAG=1): which router weights the defer check sees (BF16 = fusable)
    {
        static const bool diag = getenv("GGML_CUDA_MOE_ROUTER_DIAG") && atoi(getenv("GGML_CUDA_MOE_ROUTER_DIAG")) != 0;
        static int n_bf16 = 0, n_other = 0;
        if (diag && w->ne[1] == TOPK_MOE_HOSTED_N_EXPERT && w->ne[2] == 1) {
            (w->type == GGML_TYPE_BF16 ? n_bf16 : n_other)++;
            if ((n_bf16 + n_other) % 96 == 1) {
                fprintf(stderr, "router diag: bf16=%d other=%d (this: %s ne0=%lld y_ne1=%lld contiguous=%d cuda=%d)\n", n_bf16, n_other,
                        ggml_type_name(w->type), (long long) k, (long long) y->ne[1], (int) ggml_is_contiguous(w),
                        (int) (w->buffer && ggml_backend_buft_is_cuda(w->buffer->buft)));
            }
        }
    }
    GGML_DEV_ENV_BOOL(router_f32, "GGML_CUDA_MOE_ROUTER_F32", true);
    const bool is_f32 = w->type == GGML_TYPE_F32;
    const bool n_exp_ok = (w->ne[1] == TOPK_MOE_HOSTED_N_EXPERT) || (is_f32 && router_f32 && w->ne[1] == 128);
    if (((w->type != GGML_TYPE_BF16 && !(is_f32 && router_f32))) || !n_exp_ok || w->ne[2] != 1 || w->ne[3] != 1 ||
            !ggml_is_contiguous(w) || !w->buffer || !ggml_backend_buft_is_cuda(w->buffer->buft) ||
            y->type != GGML_TYPE_F32 || y->ne[0] != k || y->ne[1] < 1 || y->ne[1] > 8 || y->ne[2] != 1 || y->ne[3] != 1 ||
            y->nb[0] != sizeof(float) || node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) ||
            k % 4 != 0 || (y->nb[1] / sizeof(float)) % 4 != 0 ||
            (uintptr_t) w->data % (is_f32 ? 16 : 8) != 0 || (uintptr_t) y->data % 16 != 0) {
        return false;
    }
    // mul_mat_vec_f's block size for this width: 256 only
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    int64_t bs_best = warp_size, niter_best = (k + 2*warp_size - 1) / (2*warp_size);
    for (int64_t bs = 2*warp_size; bs <= 256; bs += warp_size) {
        const int64_t niter = (k + 2*bs - 1) / (2*bs);
        if (niter < niter_best) {
            niter_best = niter;
            bs_best = bs;
        }
    }
    if (bs_best != 256) {
        return false;
    }
    const ggml_tensor * next = cgraph->nodes[i + 1];
    const bool next_ok = (next->op == GGML_OP_SOFT_MAX ||
                          (next->op == GGML_OP_UNARY && ggml_get_unary_op(next) == GGML_UNARY_OP_SIGMOID)) &&
                         next->src[0] == node;
    if (!next_ok) {
        return false;
    }
    for (int j = i + 2; j < std::min(i + 24, cgraph->n_nodes); j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_MUL_MAT_ID) {
            return n->src[0]->buffer && !ggml_backend_buft_is_cuda(n->src[0]->buffer->buft);
        }
    }
    return false;
}

void ggml_cuda_router_flush(ggml_backend_cuda_context & ctx) {
    ggml_tensor * node = (ggml_tensor *) ctx.router_pending;
    if (!node) {
        return;
    }
    ctx.router_pending = nullptr;
    ctx.router_next = -1;
    GGML_ASSERT(ggml_cuda_compute_forward(ctx, node));
}

static bool ggml_cuda_router_read(const ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    if (!ctx.router_pending) {
        return false;
    }
    for (int j = 0; j < GGML_MAX_SRC; j++) {
        const ggml_tensor * src = node->src[j];
        if (src && (src == ctx.router_pending || src->view_src == ctx.router_pending)) {
            return true;
        }
    }
    return false;
}

// SCALE, SIGMOID, SCALE, DSV4_HC_POST (the gated hc_combine), RMS_NORM of its result, MUL by the [n_embd, hc] norm
// weights: the outputs are the combined streams (the next residual) and the normalized ones. xn may take the residual's
// own memory (ggml-alloc gives the norm the buffer hc_post freed; each thread reads its residual values before it writes
// them), nothing else it reads. GGML_CUDA_HC_POST_NORM=0 keeps the two kernels (comparisons)
static bool ggml_cuda_hc_post_norm_fusable(const ggml_cgraph * cgraph, int i) {
    GGML_DEV_ENV_BOOL(enabled, "GGML_CUDA_HC_POST_NORM", true);
    if (!enabled) {
        return false;
    }
    const ggml_tensor * post = cgraph->nodes[i + 3];
    const ggml_tensor * rms  = cgraph->nodes[i + 4];
    const ggml_tensor * mul  = cgraph->nodes[i + 5];
    if (post->op != GGML_OP_DSV4_HC_POST || rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL ||
            rms->src[0] != post || mul->src[0] != rms || mul->src[1] == rms) {
        return false;
    }
    const ggml_op ops[6] = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL };
    const int outputs[2] = { i + 3, i + 5 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 6, ops, outputs, 2)) {
        return false;
    }
    if (!ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        return false;
    }
    if (!ggml_cuda_dsv4_hc_post_norm_supported(post, mul)) {
        return false;
    }
    const auto range = [](const ggml_tensor * t) {
        const int64_t a = (int64_t) t->data;
        return std::make_pair(a, a + (int64_t) ggml_cuda_nbytes_own(t));
    };
    const auto overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const auto ra = range(a), rb = range(b);
        return ra.first < rb.second && rb.first < ra.second;
    };
    const ggml_tensor * residual = post->src[1];
    const ggml_tensor * raw_gate = cgraph->nodes[i]->src[0];
    if (overlap(mul, post->src[0]) || overlap(mul, raw_gate) || overlap(mul, mul->src[1]) || overlap(mul, post)) {
        return false;
    }
    if (overlap(mul, residual) && (mul->data != residual->data || !ggml_is_contiguous(residual))) {
        return false;
    }
    return true;
}

// hc-mix.cu
bool ggml_cuda_hc_upmix_supported(int cc, const ggml_tensor * mm, const ggml_tensor * pre);
size_t ggml_cuda_hc_upmix_scratch_size(const ggml_tensor * mm, const ggml_tensor * pre);
void ggml_cuda_hc_upmix(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre, const ggml_tensor * res,
        const ggml_tensor * w_norm, bool res16);

// the gate of a hyper-connection read and its mix (qwen4exp, build_hc_mix): MUL_MAT (W_up, Q8_0 or BF16) of a prompt batch at i,
// the view of its result, DSV4_HC_PRE (gated) -> one kernel (hc-mix.cu). The mix's node, or -1: the nodes are not those,
// or the mix lies over the streams it reads
static int ggml_cuda_hc_upmix_match(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_MUL_MAT || i + 2 >= cgraph->n_nodes) {
        return -1;
    }
    int k = i + 1;
    while (k < cgraph->n_nodes && k < i + 4 && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
        k++;
    }
    const ggml_tensor * pre = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
    if (!pre || pre->op != GGML_OP_DSV4_HC_PRE || k == i + 1 || !pre->src[1] || pre->src[1]->view_src != node ||
            !ggml_cuda_hc_upmix_supported(ggml_cuda_info().devices[cuda_ctx->device].cc, node, pre)) {
        return -1;
    }
    int nodes[4];
    enum ggml_op ops[4];
    int n = 0;
    for (int j = i; j <= k; j++) {
        nodes[n] = j;
        ops[n++] = cgraph->nodes[j]->op;
    }
    const ggml_tensor * xn = pre->src[0];
    const ggml_tensor * lo = node->src[1];
    const char * a0 = (const char *) pre->data, * a1 = a0 + ggml_nbytes(pre);
    const char * b0 = (const char *) xn->data,  * b1 = b0 + ggml_cuda_nbytes_own(xn);
    const char * c0 = (const char *) lo->data,  * c1 = c0 + ggml_nbytes(lo);
    // the weight too: a copy of a weight left on the host (-ngl 0, the product offloaded) is a split input, dead for
    // ggml-alloc after the product, and the mix may take its memory (ggml_cuda_add_mmq_scratch keeps it alive)
    const char * d0 = (const char *) node->src[0]->data, * d1 = d0 + ggml_nbytes(node->src[0]);
    return ggml_can_fuse_subgraph_ext(cgraph, nodes, n, ops, &k, 1) && !(a0 < b1 && b0 < a1) && !(a0 < c1 && c0 < a1) &&
           !(a0 < d1 && d0 < a1) ? k : -1;
}

// the normalized streams of a hyper-connection read (mul, [n_embd, hc, T]) not written at all (GGML_CUDA_HC_XN_LAZY=0:
// written, F32): their producer leaves the norm's scale of each (token, stream) in their memory and the gate + mix
// kernel computes them again from the streams the norm read and its weights (1.34 GB less written at 32768 tokens; the
// write of half of it as FP16 took 2.1 ms of the producer's 7). Only when nothing reads them: their readers from
// `first` on are the inject (k_inject, computed by the producer), the batched Q8_0 products that read their q8_1 image
// (the down), and the mix, which the one kernel takes with its gate (ggml_cuda_hc_upmix_match, the same test as when it
// gets there). GGML_CUDA_HC_XN_LOG=1 says a refusal
static thread_local struct { const void * xn = nullptr; const ggml_tensor * res = nullptr, * w = nullptr; } g_hc_lazy;   // the streams last left so, until their mix
// GGML_CUDA_HC_XN_COUNT=1 (diagnostic): per prompt graph, the normalized streams left unwritten among the hc norms
static thread_local struct { long sites = 0, lazy = 0; } g_hc_xn_count;
static void ggml_cuda_hc_xn_count(const ggml_tensor * mul, bool lazy) {
    if (mul->ne[2] > 256) {
        g_hc_xn_count.sites++;
        g_hc_xn_count.lazy += lazy;
    }
}
// The one product of the normalized streams `mul` from `first` on other than the inject (k_inject) when it is BF16
// (Qwen4-35B-A3B's hc_ffn_down) and the FP16 kernel can read their FP16 image (ggml_cuda_hc_down16): no q8_1 image then,
// the producer writes the FP16 one in the streams' memory. nullptr: none, another type, or two products
static const ggml_tensor * ggml_cuda_hc_bf16_down(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph,
        const int first, const ggml_tensor * mul, const int k_inject) {
    const ggml_tensor * down = nullptr;
    for (int k = first; k < cgraph->n_nodes; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (n == mul || k == k_inject || ggml_cuda_is_view_or_noop(n) || n->op != GGML_OP_MUL_MAT || !n->src[1] || n->src[1]->view_src != mul) {
            continue;
        }
        if (down) {
            return nullptr;
        }
        down = n;
    }
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (!down || down->src[0]->type != GGML_TYPE_BF16 || down->ne[1] <= 8 || ggml_get_op_params_i32(down, 3) != GGML_PREC_DEFAULT ||
            down->src[1]->view_offs != 0 || ggml_nelements(down->src[1]) != ggml_nelements(mul) ||
            !ggml_cuda_dense_f16_image_applies(cc, down->src[0], down->src[1], down)) {
        return nullptr;
    }
    return down;
}

static bool ggml_cuda_hc_xn_lazy_ok(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int first,
        const ggml_tensor * mul, const int k_inject, const ggml_cuda_img & img, const ggml_tensor * img_mm) {
    static const bool on = !getenv("GGML_CUDA_HC_XN_LAZY") || atoi(getenv("GGML_CUDA_HC_XN_LAZY")) != 0;
    static const bool why = getenv("GGML_CUDA_HC_XN_LOG") != nullptr;
    static int said = 0;
    const auto no = [&](const char * reason, const ggml_tensor * t) {
        if (why && mul->ne[2] >= 256 && said < 12) {
            said++;
            GGML_LOG_INFO("hc lazy streams refused: %s (%s %s)\n", reason, t ? ggml_op_name(t->op) : "-", t ? t->name : "-");
        }
        return false;
    };
    // no q8_1 image: a BF16 down reads the FP16 image instead
    const ggml_tensor * down_bf16 = on && !img.p ? ggml_cuda_hc_bf16_down(cuda_ctx, cgraph, first, mul, k_inject) : nullptr;
    if (!on || (!down_bf16 && (!img.p || img.kind != GGML_CUDA_IMG_Q8_1_D4 || !img_mm))) {
        return no("no q8_1 image", nullptr);
    }
    const auto reads = [&](const ggml_tensor * n) {
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (n->src[j] && (n->src[j] == mul || n->src[j]->view_src == mul)) {
                return true;
            }
        }
        return false;
    };
    int k_pre = -1;
    for (int k = first; k < cgraph->n_nodes; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (n == mul || ggml_cuda_is_view_or_noop(n) || !reads(n) || k == k_inject || (img_mm && n == img_mm) || n == down_bf16) {
            continue;
        }
        // a product of the image's group: the same activation, a Q8_0 matrix, batched (MMQ reads the q8_1 image)
        if (k_pre < 0 && img_mm && n->op == GGML_OP_MUL_MAT && n->src[0]->type == GGML_TYPE_Q8_0 && n->src[1] && n->src[1]->view_src == mul &&
                img_mm->src[1] && n->src[1]->data == img_mm->src[1]->data && ggml_are_same_shape(n->src[1], img_mm->src[1]) &&
                ggml_get_op_params_i32(n, 3) == GGML_PREC_DEFAULT && n->ne[1] > 8) {
            continue;
        }
        if (n->op != GGML_OP_DSV4_HC_PRE || k_pre >= 0) {
            return no("another reader", n);
        }
        k_pre = k;
    }
    if (k_pre < 0) {
        return no("no mix", nullptr);
    }
    const ggml_tensor * gate = cgraph->nodes[k_pre]->src[1] ? cgraph->nodes[k_pre]->src[1]->view_src : nullptr;
    for (int j = k_pre - 1; j >= std::max(first, k_pre - 4); j--) {
        if (cgraph->nodes[j] == gate) {
            return ggml_cuda_hc_upmix_match(cuda_ctx, cgraph, j) == k_pre ? true : no("the gate + mix kernel would not take it", gate);
        }
    }
    return no("gate not found before the mix", gate);
}

// the combined streams of a hyper-connection write (DSV4_HC_POST, [n_embd, hc, T]) as FP16 in the first half of their
// memory (GGML_CUDA_HC_RES16=0: F32): half the bytes the producer writes, the next producer and the gate + mix kernel
// read. The streams a producer wrote so, until the next producer has read them
static thread_local std::unordered_set<const void *> g_hc_res16;

// whether the kernel of the gated hc_post, its norm and the next half's inject (ggml_cuda_op_rms_norm_mul_inject) takes
// the nodes from the SCALE at i; *k_mm: the inject product's node
static bool ggml_cuda_hc_producer_match(const ggml_cgraph * cgraph, const int i, int * k_mm) {
    if (i < 0 || i + 5 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_SCALE || !ggml_cuda_hc_post_norm_fusable(cgraph, i)) {
        return false;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    const ggml_tensor * post = cgraph->nodes[i + 3];
    const ggml_tensor * rms  = cgraph->nodes[i + 4];
    const ggml_tensor * mul  = cgraph->nodes[i + 5];
    int k = i + 6;
    while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
        k++;
    }
    const ggml_tensor * mm = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
    static const bool norm_inject = !getenv("GGML_CUDA_NORM_INJECT") || atoi(getenv("GGML_CUDA_NORM_INJECT")) != 0;
    if (!(norm_inject && mm && mm->op == GGML_OP_MUL_MAT && mm->ne[1] > 8 && mm->src[0]->ne[1] == 4 &&
            ggml_get_op_params_i32(mm, 3) == GGML_PREC_DEFAULT && ggml_cuda_rms_norm_mul_inject_supported(rms, mul, mm))) {
        return false;
    }
    const ggml_tensor * residual = post->src[1];
    const ggml_tensor * bo       = post->src[0];
    const ggml_tensor * raw      = node->src[0];
    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data, * a1 = a0 + ggml_cuda_nbytes_own(a);
        const char * b0 = (const char *) b->data, * b1 = b0 + ggml_cuda_nbytes_own(b);
        return a0 < b1 && b0 < a1;
    };
    const int nodes[7] = { i, i + 1, i + 2, i + 3, i + 4, i + 5, k };
    const enum ggml_op ops[7] = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM,
                                  GGML_OP_MUL, GGML_OP_MUL_MAT };
    const int outputs[3] = { i + 3, i + 5, k };
    if (k_mm) {
        *k_mm = k;
    }
    return residual->type == GGML_TYPE_F32 && residual->nb[0] == sizeof(float) && ggml_cuda_is_aligned(residual, 16) &&
        residual->nb[1] % 16 == 0 && residual->nb[2] % 16 == 0 && ggml_are_same_shape(residual, post) &&
        ggml_can_fuse_subgraph_ext(cgraph, nodes, 7, ops, outputs, 3) &&
        !overlaps(mm, residual) && !overlaps(mm, bo) && !overlaps(mm, raw) && !overlaps(mm, mul) && !overlaps(mm, post);
}

// whether the combined streams `post` that the producer at i writes (its inject product at k_mm) may be FP16: the gate +
// mix kernel reads them (lazy), and their only other reader after k_mm is the next hyper-connection write, as its
// residual, which the same producer kernel takes
static bool ggml_cuda_hc_res16_ok(const ggml_cgraph * cgraph, const ggml_tensor * post, const int k_mm) {
    static const bool on = !getenv("GGML_CUDA_HC_RES16") || atoi(getenv("GGML_CUDA_HC_RES16")) != 0;
    if (!on || !ggml_is_contiguous(post) || post->ne[1] != 4) {
        return false;
    }
    bool next = false;
    for (int k = k_mm + 1; k < cgraph->n_nodes; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        bool reads = false;
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            reads = reads || (n->src[j] && (n->src[j] == post || n->src[j]->view_src == post));
        }
        if (!reads) {
            continue;
        }
        if (next || n->op != GGML_OP_DSV4_HC_POST || n->src[1] != post || n->src[0] == post ||
                !ggml_are_same_stride(n->src[1], post) || !ggml_cuda_hc_producer_match(cgraph, k - 3, nullptr)) {
            return false;
        }
        next = true;
    }
    return next;
}

// The normalized streams of a hyper-connection read left unwritten (lazy): their one batched Q8_0 product from `first`
// on (the down, 320 rows x 10240) on the FP16 kernel (dense-f16.cu), reading an FP16 image of the streams that the
// producer writes in the streams' own memory, after the norm's scales, in the place of the q8_1 image in the products'
// scratch: that memory is reserved for the F32 streams and holds 4 floats a token. The image then given to the
// producer, and the product noted for ggml_cuda_mul_mat; else img as it is. GGML_CUDA_HC_DOWN16=0: the q8_1 image
static bool ggml_cuda_hc_down16(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int first, const ggml_tensor * mul,
        const int k_inject, ggml_cuda_img * img) {
    static const bool on = !getenv("GGML_CUDA_HC_DOWN16") || atoi(getenv("GGML_CUDA_HC_DOWN16")) != 0;
    cuda_ctx->x16_mm = nullptr;
    cuda_ctx->x16_res = ggml_cuda_dense_f16_res();
    // the q8_1 image of Q8_0 products, or none for a BF16 down (ggml_cuda_hc_bf16_down)
    if (!on || (img->p && img->kind != GGML_CUDA_IMG_Q8_1_D4)) {
        return false;
    }
    const ggml_tensor * down = nullptr;
    for (int k = first; k < cgraph->n_nodes; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (n == mul || k == k_inject || ggml_cuda_is_view_or_noop(n) || n->op != GGML_OP_MUL_MAT || !n->src[1] || n->src[1]->view_src != mul) {
            continue;
        }
        if (down) {
            return false;   // two products read the image
        }
        down = n;
    }
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (!down || !ggml_cuda_dense_f16_image_applies(cc, down->src[0], down->src[1], down) ||
            down->src[1]->view_offs != 0 || ggml_nelements(down->src[1]) != ggml_nelements(mul) ||
            (!img->p && down->src[0]->type != GGML_TYPE_BF16)) {
        return false;
    }
    const ggml_tensor * scratch_t = down->src[GGML_SCHED_SCRATCH_SRC];
    const size_t scales = GGML_PAD((size_t) mul->ne[1]*mul->ne[2]*sizeof(float), 64);
    // the weight decoded to FP16: all of a Q8_0 one, at least 256 rows of a BF16 one (ggml_cuda_dense_f16 goes by slices)
    const size_t w16 = down->src[0]->type == GGML_TYPE_BF16 ? ggml_cuda_dense_f16_min_bytes(down->src[0]) : ggml_nbytes(down->src[0])/34*64;
    if (!scratch_t || !scratch_t->data || (uintptr_t) scratch_t->data % 16 != 0 || ggml_nbytes(scratch_t) < w16 ||
            (uintptr_t) mul->data % 64 != 0 || scales + ggml_nelements(mul)*sizeof(half) > ggml_cuda_nbytes_own(mul)) {
        return false;
    }
    img->p    = (char *) mul->data + scales;
    img->kind = GGML_CUDA_IMG_F16;
    cuda_ctx->x16_mm = down;
    cuda_ctx->x16_p  = img->p;
    return true;
}

// Whether a product of the streams `mul` from `first` on, other than the inject, has a repacked weight
// (GGML_CUDA_QWEN4_HC_REPACK). ggml_cuda_mul_mat decodes such a weight and reads the activation from memory, not from
// the q8_1 image: unless the FP16 down takes the product (ggml_cuda_hc_down16), the streams must be written.
// Left unwritten, prompt batches of 256 to about 560 tokens multiplied whatever their memory held
static bool ggml_cuda_hc_down_repacked(const ggml_cgraph * cgraph, const int first, const ggml_tensor * mul, const int k_inject) {
    for (int k = first; k < cgraph->n_nodes; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (k != k_inject && n->op == GGML_OP_MUL_MAT && n->src[1] && n->src[1]->view_src == mul &&
                ggml_cuda_qwen4_hc_may_repack(n->src[0])) {
            return true;
        }
    }
    return false;
}

// The down of unwritten normalized streams (ggml_cuda_hc_down16 said yes) without their FP16 image either
// (GGML_CUDA_HC_DOWN_RES=0: the image): the product reads the streams the norm read (res: F32, or FP16 when res16; ns
// streams contiguous in a token, tokens tok_bytes apart), times the norm's scale as it stages them, the norm's weights w
// folded into its FP16 weight. The producer then writes 2 bytes a value less (312 MB at 19k tokens of Qwen4-35B-A3B,
// 0.5 ms of its 1.8) and the down reads as many bytes as before. Not where that product spills
// (ggml_cuda_dense_f16_res_ok: ROCm 7.2.4's compiler), unless GGML_CUDA_HC_DOWN_RES=1
bool ggml_cuda_dense_f16_res_ok();
static bool ggml_cuda_hc_down_res(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_img * img, const ggml_tensor * mul, const void * res,
        const bool res16, const bool contiguous, const size_t tok_bytes, const ggml_tensor * w) {
    static const bool on = getenv("GGML_CUDA_HC_DOWN_RES") ? atoi(getenv("GGML_CUDA_HC_DOWN_RES")) != 0 : ggml_cuda_dense_f16_res_ok();
    if (!on || !contiguous || !res || (uintptr_t) res % 16 != 0 || tok_bytes % 16 != 0 || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
            ggml_nelements(w) != mul->ne[0]*mul->ne[1] || (uintptr_t) w->data % 8 != 0 || mul->ne[0] % 64 != 0) {
        return false;
    }
    *img = ggml_cuda_img();
    cuda_ctx->x16_p            = nullptr;
    cuda_ctx->x16_res.x         = res;
    cuda_ctx->x16_res.x16       = res16;
    cuda_ctx->x16_res.tok_bytes = tok_bytes;
    cuda_ctx->x16_res.scales    = (const float *) mul->data;
    cuda_ctx->x16_res.wn        = (const float *) w->data;
    cuda_ctx->x16_res.ns        = (int) mul->ne[1];
    return true;
}

void ggml_cuda_elided_rescue(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// rms_norm * w + rope (nodes i .. i + 2), the rotation of the rope's rows that follows (MUL_MAT by a 256-wide Hadamard
// matrix, its reshapes in between) and the SET_ROWS of these rows into a Q8_0 tensor: the nodes one kernel computes, by
// the graph alone (no address: the run-time site adds its overlap checks, the plan decides what is never written)
struct ggml_cuda_norm_rope_nodes {
    int           nodes[12];
    ggml_op       ops[12];
    int           n    = 3;         // with the rope's views and the rotation (fwht), when there is one
    ggml_tensor * fwht = nullptr;
    int           nq   = 0;         // with the views and the SET_ROWS (sr, node kq) next, when there is one
    int           kq   = -1;
    ggml_tensor * sr   = nullptr;
};
static void ggml_cuda_norm_rope_match(const ggml_cgraph * cgraph, const int i, ggml_cuda_norm_rope_nodes & m) {
    static const bool no_rope_fwht = getenv("GGML_CUDA_DISABLE_ROPE_FWHT") != nullptr;
    static const bool no_rope_q8   = getenv("GGML_CUDA_DISABLE_ROPE_SET_ROWS_Q8") != nullptr;
    ggml_tensor * rope = cgraph->nodes[i + 2];
    m.nodes[0] = i; m.nodes[1] = i + 1; m.nodes[2] = i + 2;
    m.ops[0] = GGML_OP_RMS_NORM; m.ops[1] = GGML_OP_MUL; m.ops[2] = GGML_OP_ROPE;
    int k = i + 3;
    while (k < cgraph->n_nodes && m.n < 7 && ggml_cuda_is_view_or_noop(cgraph->nodes[k]) &&
           cgraph->nodes[k]->view_src == rope && cgraph->nodes[k]->view_offs == 0) {
        m.nodes[m.n] = k;
        m.ops[m.n++] = cgraph->nodes[k]->op;
        k++;
    }
    ggml_tensor * mm = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
    if (!no_rope_fwht && mm && ggml_cuda_op_mul_mat_use_fwht(mm) && mm->ne[0] == 256 && rope->ne[0] == 256 &&
            (mm->src[1] == rope || (mm->src[1]->view_src == rope && mm->src[1]->view_offs == 0)) &&
            rope->type == GGML_TYPE_F32 && ggml_is_contiguous(rope) && ggml_is_contiguous(mm) &&
            ggml_nelements(mm) == ggml_nelements(rope)) {
        m.fwht = mm;
        m.nodes[m.n] = k;
        m.ops[m.n++] = GGML_OP_MUL_MAT;
        k++;
    }
    // then the SET_ROWS of these rows (the rope's or their rotation's) into a Q8_0 tensor, views in between (a view of
    // the destination is an input): quantized by the same kernel (qwen4exp's K into its cache, the indexer's pooled key)
    const ggml_tensor * out = m.fwht ? m.fwht : rope;
    int nq = m.n;
    int kq = k;
    while (kq < cgraph->n_nodes && nq < 11 && ggml_cuda_is_view_or_noop(cgraph->nodes[kq])) {
        if (cgraph->nodes[kq]->view_src == out && cgraph->nodes[kq]->view_offs == 0) {
            m.nodes[nq] = kq;
            m.ops[nq++] = cgraph->nodes[kq]->op;
        }
        kq++;
    }
    ggml_tensor * sr = kq < cgraph->n_nodes ? cgraph->nodes[kq] : nullptr;
    const ggml_tensor * rows = sr && sr->op == GGML_OP_SET_ROWS ? sr->src[0] : nullptr;
    const ggml_tensor * ids  = rows ? sr->src[1] : nullptr;
    if (!no_rope_q8 && rows && (rows == out || (rows->view_src == out && rows->view_offs == 0)) &&
            sr->type == GGML_TYPE_Q8_0 && rows->type == GGML_TYPE_F32 && ggml_is_contiguous(rows) &&
            ggml_is_contiguous(rope) && rope->ne[3] == 1 && rope->ne[0] % QK8_0 == 0 && rope->ne[0] <= 256 &&
            rows->ne[0] == rope->ne[0]*rope->ne[1] && ggml_nrows(rows) == rope->ne[2] &&
            ids->type == GGML_TYPE_I64 && ggml_is_contiguous(ids) && ggml_nelements(ids) == rope->ne[2] &&
            sr->ne[0] == rows->ne[0] && sr->nb[1] % sizeof(block_q8_0) == 0) {
        m.nodes[nq] = kq;
        m.ops[nq++] = GGML_OP_SET_ROWS;
        m.nq = nq;
        m.kq = kq;
        m.sr = sr;
    }
}

// the gated norm rms_norm(x) * w * sigmoid(gate), w one vector, that one kernel computes from the RMS_NORM at i (the GDN's
// output norm of qwen4exp): idx, its three other computing nodes (the MUL by w, the sigmoid, the MUL by it), views in
// between (the gate's reshape). The placement is not looked at (the caller's aliasing test)
static bool ggml_cuda_norm_gate_match(const ggml_cgraph * cgraph, const int i, int idx[3]) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_RMS_NORM || i + 3 >= cgraph->n_nodes) {
        return false;
    }
    int k = i;
    for (int j = 0; j < 3; j++) {
        k++;
        while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
            k++;
        }
        idx[j] = k < cgraph->n_nodes ? k : cgraph->n_nodes - 1;
    }
    const ggml_tensor * mul_w = cgraph->nodes[idx[0]];
    const ggml_tensor * sig   = cgraph->nodes[idx[1]];
    const ggml_tensor * out   = cgraph->nodes[idx[2]];
    const ggml_tensor * x     = node->src[0];
    const ggml_tensor * w     = mul_w->op == GGML_OP_MUL ? (mul_w->src[0] == node ? mul_w->src[1] : mul_w->src[0]) : nullptr;
    const ggml_tensor * gate  = sig->src[0];
    if (!(w && (mul_w->src[0] == node || mul_w->src[1] == node) &&
            sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
            out->op == GGML_OP_MUL && ((out->src[0] == mul_w && out->src[1] == sig) || (out->src[0] == sig && out->src[1] == mul_w)) &&
            x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && ggml_is_contiguous(out) && out->type == GGML_TYPE_F32 &&
            w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && ggml_nelements(w) == x->ne[0] &&
            gate->type == GGML_TYPE_F32 && gate->nb[0] == sizeof(float) && ggml_are_same_shape(gate, x) && ggml_are_same_shape(out, x))) {
        return false;
    }
    const int nodes[4] = { i, idx[0], idx[1], idx[2] };
    const enum ggml_op ops[4] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
    const int out_idx = idx[2];
    return ggml_can_fuse_subgraph_ext(cgraph, nodes, 4, ops, &out_idx, 1);
}

// the out of a gated norm (rms_norm(x) * w * sigmoid(gate)) may take the memory of x or of gate exactly, not of w
static bool ggml_cuda_norm_gate_alias_ok(const ggml_tensor * out, const ggml_tensor * x, const ggml_tensor * gate, const ggml_tensor * w) {
    const char * lo = (const char *) out->data, * hi = lo + ggml_nbytes(out);
    const ggml_tensor * ins[3] = { x, gate, w };
    for (int j = 0; j < 3; j++) {
        const char * il = (const char *) ins[j]->data, * ih = il + ggml_nbytes(ins[j]);
        const bool exact = j < 2 && il == lo && ih == hi && ggml_is_contiguous(ins[j]);
        if (!exact && il < hi && lo < ih) {
            return false;
        }
    }
    return true;
}

// GGML_CUDA_GDN_O16=1 (with GGML_CUDA_GDN_F16): a prompt batch's GDN (node i) writes its output in FP16 when its one reader is
// a gated norm whose out is read only by an FP16 product right after it: the norm then reads FP16 and writes FP16, and the
// product reads it (compact FP16, row r at r * 128 halves, in the GDN's and the norm's own memory: none added).
// The GDN does it only when it takes the chunks of 64 on the conv's FP16 (ggml_cuda_gdn_f16)
static bool ggml_cuda_gdn_out16_plan(const ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool on = getenv("GGML_CUDA_GDN_O16") && atoi(getenv("GGML_CUDA_GDN_O16")) != 0;
    const ggml_tensor * gdn = cgraph->nodes[i];
    if (!on || !ggml_cuda_gdn_f16() || ggml_cuda_fusion_disabled() || !ggml_cuda_gdn_wmma_usable(gdn)) {
        return false;
    }
    const ggml_tensor * v = gdn->src[2];
    if (v->ne[0] != 128 || v->ne[3] != 1) {
        return false;
    }
    const size_t att = (size_t) ggml_nelements(v) * sizeof(float);
    int jn = -1;
    for (int j = i + 1; j < cgraph->n_nodes; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            const ggml_tensor * t = n->src[s];
            if (t == nullptr || ggml_cuda_view_root(t) != gdn || (t->view_src == gdn && t->view_offs >= att)) {
                continue;   // not the GDN's, or its states
            }
            if (jn < 0 && n->op == GGML_OP_RMS_NORM && s == 0 && t->view_src == gdn && t->view_offs == 0 && t->type == GGML_TYPE_F32 &&
                    t->ne[0] == 128 && ggml_is_contiguous(t) && (size_t) ggml_nelements(t) * sizeof(float) == att) {
                jn = j;
                continue;
            }
            return false;
        }
    }
    int idx[3];
    if (jn < 0 || !ggml_cuda_norm_gate_match(cgraph, jn, idx)) {
        return false;
    }
    const ggml_tensor * rms = cgraph->nodes[jn], * mul_w = cgraph->nodes[idx[0]], * sig = cgraph->nodes[idx[1]];
    const ggml_tensor * out = cgraph->nodes[idx[2]];
    const ggml_tensor * w = mul_w->src[0] == rms ? mul_w->src[1] : mul_w->src[0];
    if (((rms->flags | mul_w->flags | sig->flags | out->flags) & GGML_TENSOR_FLAG_OUTPUT) ||
            !ggml_cuda_norm_gate_alias_ok(out, rms->src[0], sig->src[0], w) || (uintptr_t) out->data % 16 != 0 ||
            !ggml_is_contiguous(rms->src[0])) {
        return false;
    }
    {   // FP16 out compact: row r over FP32 rows r / 2 of gate, read by other waves: out apart from gate
        const ggml_tensor * gate = sig->src[0];
        const char * lo = (const char *) out->data, * hi = lo + ggml_nbytes(out);
        const char * gl = (const char *) gate->data, * gh = gl + ggml_nbytes(gate);
        if (gl < hi && lo < gh) {
            return false;
        }
    }
    const ggml_tensor * mm = nullptr;
    for (int j = idx[2] + 1; j < cgraph->n_nodes && !mm; j++) {
        if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            mm = cgraph->nodes[j];
        }
    }
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    if (!mm || mm->op != GGML_OP_MUL_MAT || ggml_cuda_view_root(mm->src[1]) != out || mm->src[1]->view_offs != 0 ||
            ggml_nelements(mm->src[1]) != ggml_nelements(out) || mm->src[0]->type != GGML_TYPE_Q8_0 ||
            !ggml_cuda_only_image_reader(cgraph, idx[2], out, mm) || !ggml_cuda_dense_f16_image_applies(cc, mm->src[0], mm->src[1], mm)) {
        return false;
    }
    const ggml_tensor * scratch_t = mm->src[GGML_SCHED_SCRATCH_SRC];
    return scratch_t && scratch_t->data && (uintptr_t) scratch_t->data % 16 == 0 &&
           ggml_nbytes(scratch_t) >= ggml_cuda_dense_f16_min_bytes(mm->src[0]);
}

static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {

    if (ggml_cuda_fusion_disabled()) {
        return 0;
    }

    ggml_tensor * node = cgraph->nodes[i];

    // the gated delta net's gate products of a prompt batch or decode step, beta then alpha of the same activation
    // (views in between): one kernel that reads the activation once (gdn-ab.cu).
    // On decode (T < 512), supports nrows_b != nrows_a (e.g. NemoChonk beta=36, alpha=12) and fuses the full 5-op
    // gate epilogue (sigmoid(beta) + clamp(softplus(alpha + dt_b) * ssm_a)) directly into the same Wave32 launch!
    if (node->op == GGML_OP_MUL_MAT && ggml_cuda_gdn_ab_applies(ggml_cuda_info().devices[cuda_ctx->device].cc, node)) {
        int j = i + 1;
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            j++;
        }
        ggml_tensor * other = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
        const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
            const char * pa = (const char *) a->data, * pb = (const char *) b->data;
            return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
        };
        const int64_t T = node->src[1]->ne[1];
        const bool same_rows = other && other->op == GGML_OP_MUL_MAT && other->src[0]->ne[1] == node->src[0]->ne[1];
        if (other && other->op == GGML_OP_MUL_MAT && other->src[1] == node->src[1] &&
                (T < 512 || same_rows) &&
                (other->flags & GGML_TENSOR_FLAG_COMPUTE) && (node->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                ggml_cuda_gdn_ab_applies(ggml_cuda_info().devices[cuda_ctx->device].cc, other)) {
            // Try 7-op fused decode epilogue: beta_proj -> alpha_proj -> sigmoid(beta) -> add(alpha, dt) -> softplus -> mul(a) [-> clamp]
            if (T < 512) {
                const auto next_real = [&](int from) {
                    while (from < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[from])) {
                        from++;
                    }
                    return from;
                };
                const int i_sig = next_real(j + 1);
                const int i_add = i_sig < cgraph->n_nodes ? next_real(i_sig + 1) : cgraph->n_nodes;
                const int i_sp  = i_add < cgraph->n_nodes ? next_real(i_add + 1) : cgraph->n_nodes;
                const int i_mul = i_sp  < cgraph->n_nodes ? next_real(i_sp  + 1) : cgraph->n_nodes;
                if (i_mul < cgraph->n_nodes) {
                    ggml_tensor * sig = cgraph->nodes[i_sig];
                    ggml_tensor * add = cgraph->nodes[i_add];
                    ggml_tensor * sp  = cgraph->nodes[i_sp];
                    ggml_tensor * mul = cgraph->nodes[i_mul];
                    const int i_cl_cand = next_real(i_mul + 1);
                    ggml_tensor * cl = (i_cl_cand < cgraph->n_nodes && cgraph->nodes[i_cl_cand]->op == GGML_OP_CLAMP &&
                                        cgraph->nodes[i_cl_cand]->src[0] == mul) ? cgraph->nodes[i_cl_cand] : nullptr;
                    const int i_gout = cl ? i_cl_cand : i_mul;
                    ggml_tensor * g_out = cl ? cl : mul;
                    const int64_t ha = other->src[0]->ne[1];
                    const ggml_tensor * dt = (add->op == GGML_OP_ADD && add->src[0] == other) ? add->src[1]
                                           : (add->op == GGML_OP_ADD && add->src[1] == other) ? add->src[0] : nullptr;
                    const ggml_tensor * sa = (mul->op == GGML_OP_MUL && mul->src[0] == sp) ? mul->src[1]
                                           : (mul->op == GGML_OP_MUL && mul->src[1] == sp) ? mul->src[0] : nullptr;
                    const int count = i_gout - i + 1;
                    if (count <= 16 && sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
                            sig->src[0] == node && dt && sp->op == GGML_OP_UNARY &&
                            ggml_get_unary_op(sp) == GGML_UNARY_OP_SOFTPLUS && sp->src[0] == add && sa &&
                            dt->type == GGML_TYPE_F32 && ggml_is_contiguous(dt) && ggml_nelements(dt) == ha &&
                            sa->type == GGML_TYPE_F32 && ggml_is_contiguous(sa) && ggml_nelements(sa) == ha &&
                            sig->type == GGML_TYPE_F32 && ggml_is_contiguous(sig) &&
                            g_out->type == GGML_TYPE_F32 && ggml_is_contiguous(g_out)) {
                        enum ggml_op ops[16];
                        int outs[16];
                        int n_outs = 0;
                        for (int k = 0; k < count; k++) {
                            ops[k] = cgraph->nodes[i + k]->op;
                            if (i + k == i_sig || i + k == i_gout || ggml_cuda_is_view_or_noop(cgraph->nodes[i + k])) {
                                outs[n_outs++] = i + k;
                            }
                        }
                        const ggml_tensor * x = node->src[1];
                        const bool mem_ok = !overlaps(sig, x) && !overlaps(g_out, x) && !overlaps(sig, g_out) &&
                                            !overlaps(sig, dt) && !overlaps(sig, sa) && !overlaps(g_out, dt) && !overlaps(g_out, sa) &&
                                            !overlaps(sig, node->src[0]) && !overlaps(sig, other->src[0]) &&
                                            !overlaps(g_out, node->src[0]) && !overlaps(g_out, other->src[0]);
                        if (mem_ok && ggml_can_fuse_subgraph(cgraph, i, count, ops, outs, n_outs)) {
                            float cmin = 0.0f, cmax = 0.0f;
                            if (cl) {
                                memcpy(&cmin, (const float *) cl->op_params + 0, sizeof(float));
                                memcpy(&cmax, (const float *) cl->op_params + 1, sizeof(float));
                            }
                            ggml_cuda_gdn_ab_gated(*cuda_ctx, node, other, sig, g_out, dt, sa, cmin, cmax, cl != nullptr);
                            return i_gout - i;
                        }
                    }
                }
            }
            if (!overlaps(node, node->src[1]) && !overlaps(other, node->src[1]) && !overlaps(node, other)) {
                static bool said = false;
                if (!said) {
                    said = true;
                    GGML_LOG_INFO("%s: the gated delta net's gate products in one kernel (%s, %s)\n", __func__, node->src[0]->name, other->src[0]->name);
                }
                ggml_cuda_gdn_ab(*cuda_ctx, node, other);
                return j - i;
            }
        }
    }

    // the mean of groups of gathered rows, as qwen4exp's indexer pools a block's raw keys (build_qsa_sel): GET_ROWS,
    // RESHAPE [n, n_group, n_out], CONT of the first VIEW [n, n_out], an ADD per following VIEW, SCALE; one kernel
    // (the same order of additions) instead of six
    {
        int n_group = 0;
        const int count = ggml_cuda_get_rows_mean_match(cgraph, i, &n_group);
        if (count > 0) {
            const ggml_tensor * scale = cgraph->nodes[i + count - 1];
            float sc, bias;
            memcpy(&sc,   (const float *) scale->op_params + 0, sizeof(float));
            memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));
            if (ggml_cuda_get_rows_mean(*cuda_ctx, node, (float *) scale->data, n_group, sc, bias)) {
                return count - 1;
            }
        }
    }

    // rows gathered to f32, then converted to f16 (the K/V cells a small batch attends, qwen4exp's QSA gather): the
    // rows are written to f16 at once (get_rows dequantizes to half as well), the f32 copy is never made
    if (node->op == GGML_OP_GET_ROWS && node->type == GGML_TYPE_F32 && i + 1 < cgraph->n_nodes &&
            ggml_can_fuse(cgraph, i, { GGML_OP_GET_ROWS, GGML_OP_CPY })) {
        ggml_tensor * cpy = cgraph->nodes[i + 1];
        // ggml_cast makes the copy its own src[1]: the generic overlap check would always refuse, so check what the
        // fused kernel reads (rows and indices) against what it writes
        auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
            const char * a0 = (const char *) a->data; const char * b0 = (const char *) b->data;
            return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
        };
        if (cpy->src[0] == node && cpy->type == GGML_TYPE_F16 && ggml_are_same_shape(node, cpy) &&
                ggml_is_contiguous(node) && ggml_is_contiguous(cpy) &&
                !overlaps(cpy, node->src[0]) && !overlaps(cpy, node->src[1])) {
            ggml_tensor rows_f16 = *node;
            rows_f16.type  = GGML_TYPE_F16;
            rows_f16.data  = cpy->data;
            rows_f16.nb[0] = ggml_type_size(GGML_TYPE_F16);
            for (int d = 1; d < GGML_MAX_DIMS; d++) {
                rows_f16.nb[d] = rows_f16.nb[d - 1] * rows_f16.ne[d - 1];
            }
            // the multi-task kernel takes a quantized one (mk.cuh)
            const ggml_tensor * src0 = node->src[0], * src1 = node->src[1];
            if (cuda_ctx->mk && (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_0) && node->ne[0] % 2 == 0 &&
                    src0->nb[0] == ggml_type_size(src0->type) && src1->ne[3] == 1 &&
                    src1->ne[0] * src1->ne[1] * src1->ne[2] < INT_MAX) {
                get_rows_q_args a;
                a.src0 = src0->data; a.ids = (const int32_t *) src1->data; a.dst = (half *) cpy->data;
                a.ne00 = src0->ne[0]; a.nb01 = src0->nb[1]; a.nb02 = src0->nb[2]; a.nb03 = src0->nb[3];
                a.ne10 = src1->ne[0]; a.ne11 = src1->ne[1]; a.ne12 = src1->ne[2];
                a.s10 = src1->nb[0] / sizeof(int32_t); a.s11 = src1->nb[1] / sizeof(int32_t); a.s12 = src1->nb[2] / sizeof(int32_t);
                a.s1 = rows_f16.nb[1] / sizeof(half); a.s2 = rows_f16.nb[2] / sizeof(half); a.s3 = rows_f16.nb[3] / sizeof(half);
                a.type = src0->type; a.n_rows = (int) (src1->ne[0] * src1->ne[1] * src1->ne[2]);
                if (ggml_cuda_mk_add_gather(cuda_ctx->mk, a)) {
                    return 1;
                }
            }
            ggml_cuda_mk_direct(cuda_ctx->mk, cuda_ctx->stream());
            ggml_cuda_op_get_rows(*cuda_ctx, &rows_f16);
            return 1;
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    // a row padded with zeros (FILL 0, CONCAT on dim 0) written into a Q8_0 tensor (qwen4exp's indexer keys): one
    // set_rows that reads the values and quantizes zeros past them. Only views lie between the concat and the set_rows:
    // nothing is allocated over the values before it reads them.
    {
        const int k = ggml_cuda_set_rows_padded_match(cgraph, i);
        if (k > 0) {
            ggml_tensor * sr = cgraph->nodes[k];
            ggml_cuda_op_set_rows_padded(*cuda_ctx, sr, cgraph->nodes[i + 1]->src[0]);
            return k - i;
        }
    }

    if (node->op == GGML_OP_GET_ROWS) {
        const int skip = ggml_cuda_try_fuse_qsa_select_pooled(*cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
    }

    // the attention output rotated back and gated: by the flash attention's combination when it has one
    if (node->op == GGML_OP_FLASH_ATTN_EXT || node->op == GGML_OP_QSA_DECODE) {
        fwht_gate_args ga;
        int64_t n_rows = 0;
        const int last = ggml_cuda_fwht_gate_after_fattn(*cuda_ctx, cgraph, i, &ga, &n_rows);
        if (last > 0) {
            cuda_ctx->fattn_gate      = &ga;
            cuda_ctx->fattn_gate_done = false;
            if (node->op == GGML_OP_QSA_DECODE) {
                ggml_cuda_op_qsa_decode(*cuda_ctx, node);   // its flash attention combines with the gate
            } else {
                ggml_cuda_flash_attn_ext(*cuda_ctx, node);
            }
            cuda_ctx->fattn_gate = nullptr;
            if (!cuda_ctx->fattn_gate_done) {
                ggml_cuda_fwht_gate_launch((const float *) node->data, n_rows, ga, cuda_ctx->stream());
            }
            return last - i;
        }
    }

    if (node->op == GGML_OP_TOP_K) {
        const int skip = ggml_cuda_try_fuse_qsa_select_rows(*cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
    }

    if (node->op == GGML_OP_MUL_MAT) {
        int skip = ggml_cuda_try_fuse_fwht_gate(*cuda_ctx, cgraph, i);
        if (skip == 0) {
            skip = ggml_cuda_try_fuse_fwht_set_rows(*cuda_ctx, cgraph, i);
        }
        if (skip > 0) {
            return skip;
        }
    }

    // Tier 3.1: the decode exchange inside the K1 + K2 kernel of the combine that reads it (GGML_TP_FUSE_K1)
    if (node->op == GGML_OP_TP_ADD_PEER) {
        const int skip = ggml_cuda_qwen4_hc_fuse_tp_k1(*cuda_ctx, cgraph, i,
            [](const ggml_cgraph * g, int idx, int count, const int * outs, int n_outs) {
                return ggml_cuda_check_fusion_memory_ranges(g, idx, count, outs, n_outs);
            });
        if (skip > 0) {
            return skip;
        }
        const auto next_real_tp = [&](int from) {
            while (from < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[from])) {
                from++;
            }
            return from;
        };
        const auto ov_tp = [](const ggml_tensor * a, const ggml_tensor * b) {
            if (!a || !b || !a->data || !b->data) return false;
            const char * pa = (const char *) a->data, * pb = (const char *) b->data;
            return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
        };
        // Pass 3F: fuse P2P decode AllReduce + Post-RMSNorm*w1 + Residual Add + Pre-RMSNorm*w2 (+ q8_1_out)
        // Must run BEFORE Pass 3C (which would greedily consume just TP + Post-RMSNorm*w1).
        if (ggml_cuda_tp_p2p_post_add_pre_norm_can_run(*cuda_ctx, node) && !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            const int i_rms1 = next_real_tp(i + 1);
            const int i_mul1 = i_rms1 < cgraph->n_nodes ? next_real_tp(i_rms1 + 1) : cgraph->n_nodes;
            const int i_add  = i_mul1 < cgraph->n_nodes ? next_real_tp(i_mul1 + 1) : cgraph->n_nodes;
            const int i_rms2 = i_add  < cgraph->n_nodes ? next_real_tp(i_add  + 1) : cgraph->n_nodes;
            const int i_mul2 = i_rms2 < cgraph->n_nodes ? next_real_tp(i_rms2 + 1) : cgraph->n_nodes;
            const int count  = i_mul2 - i + 1;
            if (i_mul2 < cgraph->n_nodes && count <= 16) {
                const ggml_tensor * rms1 = cgraph->nodes[i_rms1];
                const ggml_tensor * mul1 = cgraph->nodes[i_mul1];
                ggml_tensor *       add  = cgraph->nodes[i_add];
                const ggml_tensor * rms2 = cgraph->nodes[i_rms2];
                ggml_tensor *       mul2 = cgraph->nodes[i_mul2];
                const ggml_tensor * post_w = (mul1->op == GGML_OP_MUL)
                    ? ((ggml_cuda_view_root(mul1->src[0]) == rms1) ? mul1->src[1]
                       : (ggml_cuda_view_root(mul1->src[1]) == rms1) ? mul1->src[0] : nullptr)
                    : nullptr;
                const ggml_tensor * res_in = (add->op == GGML_OP_ADD)
                    ? ((ggml_cuda_view_root(add->src[0]) == mul1) ? add->src[1]
                       : (ggml_cuda_view_root(add->src[1]) == mul1) ? add->src[0] : nullptr)
                    : nullptr;
                const ggml_tensor * pre_w = (mul2->op == GGML_OP_MUL)
                    ? ((ggml_cuda_view_root(mul2->src[0]) == rms2) ? mul2->src[1]
                       : (ggml_cuda_view_root(mul2->src[1]) == rms2) ? mul2->src[0] : nullptr)
                    : nullptr;
                const int64_t n_embd   = node->ne[0];
                const int64_t n_tokens = ggml_nrows(node);
                if (rms1->op == GGML_OP_RMS_NORM && ggml_cuda_view_root(rms1->src[0]) == node &&
                        post_w != nullptr && res_in != nullptr &&
                        rms2->op == GGML_OP_RMS_NORM && ggml_cuda_view_root(rms2->src[0]) == add &&
                        pre_w != nullptr &&
                        node->type == GGML_TYPE_F32 && rms1->type == GGML_TYPE_F32 &&
                        mul1->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 &&
                        rms2->type == GGML_TYPE_F32 && mul2->type == GGML_TYPE_F32 &&
                        post_w->type == GGML_TYPE_F32 && res_in->type == GGML_TYPE_F32 && pre_w->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(node) && ggml_is_contiguous(post_w) &&
                        ggml_is_contiguous(res_in) && ggml_is_contiguous(add) &&
                        ggml_is_contiguous(pre_w) && ggml_is_contiguous(mul2) &&
                        ggml_nelements(post_w) == n_embd && ggml_nelements(pre_w) == n_embd &&
                        ggml_nelements(res_in) == n_embd * n_tokens &&
                        ggml_nelements(add) == n_embd * n_tokens &&
                        ggml_nelements(mul2) == n_embd * n_tokens &&
                        add->ne[0] == n_embd && mul2->ne[0] == n_embd &&
                        !(rms1->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                        !(mul1->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                        !(rms2->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    enum ggml_op ops[16];
                    int outs[16];
                    int n_outs = 0;
                    for (int k = 0; k < count; ++k) {
                        ops[k] = cgraph->nodes[i + k]->op;
                        if (i + k == i_add || i + k == i_mul2 || ggml_cuda_is_view_or_noop(cgraph->nodes[i + k])) {
                            outs[n_outs++] = i + k;
                        }
                    }
                    const ggml_tensor * self_t = node->src[0];
                    if (!ov_tp(add, self_t) && !ov_tp(add, post_w) && !ov_tp(add, pre_w) &&
                            !ov_tp(mul2, self_t) && !ov_tp(mul2, res_in) && !ov_tp(mul2, add) &&
                            !ov_tp(mul2, post_w) && !ov_tp(mul2, pre_w) &&
                            ggml_can_fuse_subgraph(cgraph, i, count, ops, outs, n_outs)) {
                        void * q8_out = ggml_cuda_q8_1_produce_out(*cuda_ctx, cgraph, i_mul2);
                        ggml_cuda_op_tp_add_peer_post_add_pre_norm(*cuda_ctx, node, rms1, post_w, res_in, add, rms2, pre_w, mul2, q8_out);
                        return i_mul2 - i;
                    }
                }
            }
        }
        // Pass 3C: fuse P2P decode AllReduce + RMS_NORM + MUL(norm_w) (+ q8_1_out) (e.g. NemoChonk ffn_routed_norm)
        if (ggml_cuda_tp_p2p_rms_norm_mul_can_run(*cuda_ctx, node)) {
            const int i_rms = next_real_tp(i + 1);
            const int i_mul = i_rms < cgraph->n_nodes ? next_real_tp(i_rms + 1) : cgraph->n_nodes;
            const int count = i_mul - i + 1;
            if (i_mul < cgraph->n_nodes && count <= 8) {
                const ggml_tensor * rms = cgraph->nodes[i_rms];
                ggml_tensor *       mul = cgraph->nodes[i_mul];
                const ggml_tensor * norm_w = (mul->op == GGML_OP_MUL)
                    ? ((ggml_cuda_view_root(mul->src[0]) == rms) ? mul->src[1]
                       : (ggml_cuda_view_root(mul->src[1]) == rms) ? mul->src[0] : nullptr)
                    : nullptr;
                const int64_t n_embd   = node->ne[0];
                const int64_t n_tokens = ggml_nrows(node);
                if (rms->op == GGML_OP_RMS_NORM && ggml_cuda_view_root(rms->src[0]) == node &&
                        norm_w != nullptr &&
                        node->type == GGML_TYPE_F32 && rms->type == GGML_TYPE_F32 &&
                        norm_w->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(node) && ggml_is_contiguous(norm_w) && ggml_is_contiguous(mul) &&
                        ggml_nelements(norm_w) == n_embd && ggml_nelements(mul) == n_embd * n_tokens &&
                        mul->ne[0] == n_embd &&
                        !(node->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                        !(rms->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    enum ggml_op ops[8];
                    int outs[8];
                    int n_outs = 0;
                    for (int k = 0; k < count; ++k) {
                        ops[k] = cgraph->nodes[i + k]->op;
                        if (i + k == i_mul || ggml_cuda_is_view_or_noop(cgraph->nodes[i + k])) {
                            outs[n_outs++] = i + k;
                        }
                    }
                    if (!ov_tp(mul, node->src[0]) && !ov_tp(mul, norm_w) &&
                            ggml_can_fuse_subgraph(cgraph, i, count, ops, outs, n_outs)) {
                        void * q8_out = ggml_cuda_q8_1_produce_out(*cuda_ctx, cgraph, i_mul);
                        ggml_cuda_op_tp_add_peer_rms_norm_mul(*cuda_ctx, node, rms, norm_w, mul, q8_out);
                        return i_mul - i;
                    }
                }
            }
        }
        // Pass 3D: fuse P2P decode AllReduce + optional ADD(other_u) + wide-residual write (S=3) + 1/2 RMSNorm (+ q8_1)
        if (ggml_cuda_tp_p2p_wres_can_run(*cuda_ctx, node) && !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            const int i_wr = next_real_tp(i + 1);
            ggml_cuda_wres_write_read_match wm;
            if (i_wr < cgraph->n_nodes && ggml_cuda_match_wres_write_read(cgraph, i_wr, /*check_data=*/ true, &wm)) {
                const bool tp_is_u1 = (wm.u1 != nullptr && ggml_cuda_view_root(wm.u1) == node);
                const bool tp_is_u2 = (wm.u2 != nullptr && ggml_cuda_view_root(wm.u2) == node);
                if (tp_is_u1 != tp_is_u2) {
                    const ggml_tensor * other_u = tp_is_u1 ? wm.u2 : wm.u1;
                    const ggml_tensor * self_t  = node->src[0];
                    ggml_tensor * mm_wu  = cgraph->nodes[wm.w_idx];
                    ggml_tensor * mm_mix = cgraph->nodes[wm.w_idx + 1];
                    ggml_tensor * add_st = cgraph->nodes[wm.w_idx + 2];
                    ggml_tensor * mm0    = cgraph->nodes[wm.r0_idx];
                    ggml_tensor * rms0   = cgraph->nodes[wm.r0_idx + 2];
                    ggml_tensor * mul0   = cgraph->nodes[wm.r0_idx + 3];
                    ggml_tensor * mm1    = wm.r1_idx >= 0 ? cgraph->nodes[wm.r1_idx]     : nullptr;
                    ggml_tensor * rms1   = wm.r1_idx >= 0 ? cgraph->nodes[wm.r1_idx + 2] : nullptr;
                    ggml_tensor * mul1   = wm.r1_idx >= 0 ? cgraph->nodes[wm.r1_idx + 3] : nullptr;
                    const ggml_tensor * nw0 = mul0->src[0] == rms0 ? mul0->src[1] : mul0->src[0];
                    const ggml_tensor * nw1 = mul1 ? (mul1->src[0] == rms1 ? mul1->src[1] : mul1->src[0]) : nullptr;

                    bool tp_dead_after = true;
                    for (int j = wm.w_idx + 1; j < cgraph->n_nodes && tp_dead_after; ++j) {
                        const ggml_tensor * nj = cgraph->nodes[j];
                        for (int s = 0; s < GGML_MAX_SRC; ++s) {
                            if (nj->src[s] && ggml_cuda_view_root(nj->src[s]) == node) {
                                tp_dead_after = false;
                                break;
                            }
                        }
                    }
                    const int64_t D = mul0->ne[0];
                    const int64_t T = mul0->ne[1];
                    const bool shape_align_ok = tp_dead_after &&
                            mm_mix->src[0]->ne[0] == 3 &&
                            D == self_t->ne[0] && T == ggml_nrows(self_t) &&
                            ((uintptr_t) self_t->data & 15) == 0 &&
                            (!other_u || ((uintptr_t) other_u->data & 15) == 0) &&
                            ((uintptr_t) mm_mix->src[1]->data & 15) == 0 &&
                            ((uintptr_t) add_st->data & 15) == 0 &&
                            ((uintptr_t) nw0->data & 15) == 0 &&
                            ((uintptr_t) mul0->data & 15) == 0 &&
                            (!mul1 || (((uintptr_t) nw1->data & 15) == 0 && ((uintptr_t) mul1->data & 15) == 0)) &&
                            !ov_tp(add_st, self_t) && !ov_tp(mul0, self_t) && (!mul1 || !ov_tp(mul1, self_t));
                    if (shape_align_ok) {
                        const bool wres_q8_ok = (D % MATRIX_ROW_PADDING) == 0 && D <= 3 * 4 * 256;
                        void * q8_0 = nullptr;
                        void * q8_1 = nullptr;
                        if (wres_q8_ok) {
                            if (mul1 != nullptr) {
                                q8_1 = ggml_cuda_q8_1_produce(*cuda_ctx, cgraph, wm.r1_idx + 3);
                                q8_0 = ggml_cuda_q8_1_produce_out(*cuda_ctx, cgraph, wm.r0_idx + 3);
                            } else {
                                q8_0 = ggml_cuda_q8_1_produce(*cuda_ctx, cgraph, wm.r0_idx + 3);
                            }
                        }
                        ggml_cuda_op_tp_add_peer_wres_write_read(*cuda_ctx, node, other_u,
                                mm_wu, mm_mix, add_st, mm0, rms0, mul0, mm1, rms1, mul1, q8_0, q8_1);
                        return wm.last_idx - i;
                    }
                }
            }
        }
    }

    if (node->op == GGML_OP_SCALE || node->op == GGML_OP_MUL_MAT) {
        const int skip = ggml_cuda_try_fuse_qwen4_hc(*cuda_ctx, cgraph, i,
            [](const ggml_cgraph * g, int idx, int count, const int * outs, int n_outs) {
                return ggml_cuda_check_fusion_memory_ranges(g, idx, count, outs, n_outs);
            });
        if (skip > 0) {
            return skip;
        }
    }

    // sigmoid of the shared expert's gate -> gated shared expert, the weighted reduction of the routed
    // experts, then their sum: one kernel (qwen-style MoE with a gated shared expert). The gate's
    // product stays a kernel of its own: the output may reuse the memory of its input.
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID && i + 2 < cgraph->n_nodes) {
        const ggml_tensor * sig   = node;
        const ggml_tensor * logit = sig->src[0];
        const ggml_tensor * gated = cgraph->nodes[i + 1];
        const ggml_tensor * sh    = gated->op == GGML_OP_MUL ? (gated->src[0] == sig ? gated->src[1] : gated->src[0]) : nullptr;
        ggml_cuda_moe_weighted_reduction_match match;
        if (logit->type == GGML_TYPE_F32 && ggml_is_contiguous(logit) && logit->ne[0] == 1 && logit->ne[2] == 1 && logit->ne[3] == 1 &&
                sh && (gated->src[0] == sig || gated->src[1] == sig) && sh->type == GGML_TYPE_F32 && ggml_is_contiguous(sh) &&
                ggml_is_contiguous(gated) && sh->ne[1] == logit->ne[1] &&
                !ggml_cuda_match_moe_weighted_reduction(cgraph, i + 2, match)) {
            // ggml_mul_mat_id_sum's block (LLAMA_MOE_DOWN_SUM): the routed sum is one tensor, the shared expert added
            // to it by the same kernel and formula (a row of weight 1), the same bits as the reduction's on the same sum
            int add_idx = i + 2;
            while (add_idx < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[add_idx])) {
                add_idx++;
            }
            ggml_tensor * add = add_idx < cgraph->n_nodes ? cgraph->nodes[add_idx] : nullptr;
            const ggml_tensor * routed = add && add->op == GGML_OP_ADD ? (add->src[0] == gated ? add->src[1] : add->src[1] == gated ? add->src[0] : nullptr) : nullptr;
            const ggml_tensor * summed = routed;
            while (summed && summed->view_src && summed->op != GGML_OP_MUL_MAT_ID) {
                summed = summed->view_src;
            }
            const int count = add_idx - i + 1;
            if (summed && ggml_mul_mat_id_is_sum(summed) && ggml_is_contiguous(routed) && ggml_is_contiguous(add) &&
                    add->type == GGML_TYPE_F32 && ggml_nelements(add) == ggml_nelements(summed) && ggml_are_same_shape(sh, add) &&
                    summed->ne[2] == logit->ne[1] && count < 32) {
                // the computing nodes only: the routed sum's reshape in between is a view of a node before the group
                const int nodes3[3] = { i, i + 1, add_idx };
                const enum ggml_op ops3[3] = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
                // what the kernel reads (the sum, the shared expert, its logit) against what it writes: each thread
                // reads its element before writing it, so the output may be the sum or the shared expert exactly
                // (the allocator places an ADD over a dead source), never a part of them nor the logit
                const auto range_ok = [&](const ggml_tensor * in, bool exact_ok) {
                    const char * a0 = (const char *) add->data, * a1 = a0 + ggml_nbytes(add);
                    const char * b0 = (const char *) in->data,  * b1 = b0 + ggml_nbytes(in);
                    return !(a0 < b1 && b0 < a1) || (exact_ok && a0 == b0 && a1 == b1);
                };
                // the hyper-connection combine + norm that reads the block output computes it (qwen4exp), as the
                // unsummed block's below: the summed row with weight 1
                const int with_k1 = ggml_cuda_qwen4_hc_fuse_reduction_k1(*cuda_ctx, cgraph, i, add_idx + 1,
                    [](const ggml_cgraph * g, int idx, int n, const int * outs, int n_outs) {
                        return ggml_cuda_check_fusion_memory_ranges(g, idx, n, outs, n_outs);
                    }, summed, nullptr, nullptr, sh, logit);
                if (with_k1 > 0) {
                    return with_k1;
                }
                if (ggml_can_fuse_subgraph_ext(cgraph, nodes3, 3, ops3, &add_idx, 1) &&
                        range_ok(summed, true) && range_ok(sh, true) && range_ok(logit, false)) {
                    ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, summed, nullptr, nullptr, add, sh, logit);
                    return count - 1;
                }
                static int n_refused = 0;
                if (n_refused++ < 8) {
                    GGML_LOG_WARN("%s: %s: the shared expert's add on the summed down not fused (subgraph %d, ranges %d %d %d)\n",
                        __func__, add->name, (int) ggml_can_fuse_subgraph_ext(cgraph, nodes3, 3, ops3, &add_idx, 1),
                        (int) range_ok(summed, true), (int) range_ok(sh, true), (int) range_ok(logit, false));
                }
            } else if (summed && ggml_mul_mat_id_is_sum(summed)) {
                static int n_nomatch = 0;
                if (n_nomatch++ < 8) {
                    GGML_LOG_WARN("%s: %s: the shared expert's add on the summed down does not match\n", __func__, add ? add->name : "?");
                }
            }
        }
        if (logit->type == GGML_TYPE_F32 && ggml_is_contiguous(logit) && logit->ne[0] == 1 && logit->ne[2] == 1 && logit->ne[3] == 1 &&
                sh && (gated->src[0] == sig || gated->src[1] == sig) && sh->type == GGML_TYPE_F32 && ggml_is_contiguous(sh) &&
                ggml_is_contiguous(gated) && sh->ne[1] == logit->ne[1] &&
                ggml_cuda_match_moe_weighted_reduction(cgraph, i + 2, match) && i + 2 + match.node_count < cgraph->n_nodes) {
            const int add_idx = i + 2 + match.node_count;
            const ggml_tensor * add = cgraph->nodes[add_idx];
            const int count = match.node_count + 3;
            if (add->op == GGML_OP_ADD && ggml_is_contiguous(add) && add->type == GGML_TYPE_F32 && count < 32 &&
                    ((add->src[0] == match.dst && add->src[1] == gated) || (add->src[0] == gated && add->src[1] == match.dst)) &&
                    ggml_are_same_shape(add, match.dst) && ggml_are_same_shape(sh, match.dst)) {
                // the hyper-connection combine + norm that reads the block output computes it (qwen4exp)
                const int with_k1 = ggml_cuda_qwen4_hc_fuse_reduction_k1(*cuda_ctx, cgraph, i, add_idx + 1,
                    [](const ggml_cgraph * g, int idx, int n, const int * outs, int n_outs) {
                        return ggml_cuda_check_fusion_memory_ranges(g, idx, n, outs, n_outs);
                    }, match.experts, match.expert_scale, match.weights, sh, logit);
                if (with_k1 > 0) {
                    return with_k1;
                }
                enum ggml_op ops[32];
                for (int k = 0; k < count; k++) {
                    ops[k] = cgraph->nodes[i + k]->op;
                }
                if (ggml_can_fuse_subgraph(cgraph, i, count, ops, &add_idx, 1) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, count, &add_idx, 1)) {
                    ggml_cuda_moe_hosted_merge_args hm;
                    if (ggml_cuda_moe_hosted_take_merge_args(*cuda_ctx, match.experts, hm)) {
                        ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, match.experts, match.expert_scale, match.weights,
                                                            cgraph->nodes[add_idx], sh, logit, nullptr, &hm);
                    } else {
                        const uint64_t * row_mask = ggml_cuda_moe_hosted_take_resident_mask(*cuda_ctx, match.experts);
                        ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, match.experts, match.expert_scale, match.weights,
                                                            cgraph->nodes[add_idx], sh, logit, row_mask);
                    }
                    return count - 1;
                }
            }
        }
    }

    // the conv state's window, its rollback copies and the convolution (+ optional upstream concat(concat(q,k),v)): one kernel
    if (node->op == GGML_OP_CONCAT) {
        int conv_ci = i;
        // Check if `node` is cc1 = concat(q, k, 0) leading into cc2 = concat(cc1, v, 0) -> views -> conv_input
        if (i + 2 < cgraph->n_nodes && ggml_get_op_params_i32(node, 0) == 0 &&
                cgraph->nodes[i + 1]->op == GGML_OP_CONCAT && cgraph->nodes[i + 1]->src[0] == node) {
            int k = i + 2;
            while (k < cgraph->n_nodes && (ggml_cuda_is_view_or_noop(cgraph->nodes[k]) ||
                    (cgraph->nodes[k]->op == GGML_OP_GET_ROWS && cuda_ctx->gdn_gathers.count(cgraph->nodes[k]) > 0))) {
                k++;
            }
            if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_CONCAT) {
                const ggml_tensor * s1 = cgraph->nodes[k]->src[1];
                if (s1 && s1->op == GGML_OP_TRANSPOSE && s1->view_offs == 0) {
                    s1 = s1->src[0];
                }
                if (s1 && ggml_cuda_view_root(s1) == cgraph->nodes[i + 1]) {
                    conv_ci = k;
                }
            }
        }
        ggml_tensor * conv_node = cgraph->nodes[conv_ci];
        ggml_cuda_conv_cached_match m;
        const bool gathered = cuda_ctx->gdn_gathers.count(ggml_cuda_view_root(conv_node->src[0])) > 0;
        // DIAGNOSTIC GGML_CUDA_CONV_FORCE_RESCUE=N: decline cached conv fusion for the first N elided conv windows
        // per graph (when single-concat & no row_tail) to exercise eager elided-rescue paths on any SSM/GDN model.
        static const int force_conv_rescue = getenv("GGML_CUDA_CONV_FORCE_RESCUE") ? atoi(getenv("GGML_CUDA_CONV_FORCE_RESCUE")) : 0;
        const bool conv_matched = ggml_cuda_match_conv_cached(cgraph, conv_ci, m, gathered) && (conv_ci == i || m.cc1_idx == i);
        const bool conv_forced_rescue = conv_matched && force_conv_rescue > 0 && !gathered &&
                conv_ci == i && m.cc1_idx < 0 && !m.has_row_tail &&
                (conv_node->flags & GGML_TENSOR_FLAG_ELIDED) != 0 &&
                (int) cuda_ctx->elided_rescues.size() < force_conv_rescue;
        if (conv_matched && !conv_forced_rescue) {
            const ggml_tensor * state = conv_node->src[0];
            const float *   st  = gathered ? (const float *) m.root->src[0]->data : (const float *) m.root->data;
            const int32_t * ids = gathered ? (const int32_t *) m.root->src[1]->data : nullptr;
            const int64_t   row = gathered ? (int64_t) (m.root->src[0]->nb[1] / sizeof(float)) : state->ne[0] * state->ne[1];
            const ggml_tensor * x_arg  = m.x1 ? m.x0 : m.x;
            const ggml_tensor * x1_arg = m.x1;
            const ggml_tensor * x2_arg = m.x2;
            // the l2 norm of q and k after it, when its result overlaps nothing the conv reads or writes
            const int sc_idx = ggml_cuda_match_conv_l2_norm(cgraph, m.last, m.out);

            // Tier 2B (GGML_CUDA_GDP_FUSED_DECODE=1): single-kernel fused NemoChonk decode GDP
            // (zero-concat 3-source conv+silu + qk_l2_norm + 3x Householder GDN + replay/cache + silu(g)*out -> RMSNorm(64)*w).
            if (ggml_cuda_gdp_fused_decode_enabled() && sc_idx > 0 &&
                    m.cc1_idx == i && m.x0 && m.x1 && m.x2 && m.silu && !m.has_row_tail &&
                    state->ne[2] == 1 && m.x->ne[0] >= 1 && m.x->ne[0] <= 8) {
                const int64_t n_t = m.x->ne[0];
                const int64_t H   = m.x0->ne[0] / 128;
                const auto next_real_gdp = [&](int from) {
                    while (from < cgraph->n_nodes &&
                            (ggml_cuda_is_view_or_noop(cgraph->nodes[from]) || ggml_is_empty(cgraph->nodes[from]))) {
                        from++;
                    }
                    return from;
                };
                if (H > 0 && m.x0->ne[0] == H * 128 && m.x1->ne[0] == H * 384 && m.x2->ne[0] == H * 192 &&
                        state->ne[1] == H * 704) {
                    const int i_after_sc = next_real_gdp(sc_idx + 1);
                    const ggml_tensor * rs_node = nullptr;
                    int i_gdn = i_after_sc;
                    if (i_after_sc < cgraph->n_nodes && cgraph->nodes[i_after_sc]->op == GGML_OP_GET_ROWS &&
                            !(cgraph->nodes[i_after_sc]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                        rs_node = cgraph->nodes[i_after_sc];
                        i_gdn   = next_real_gdp(i_after_sc + 1);
                    }
                    ggml_tensor * gdn = (i_gdn < cgraph->n_nodes) ? cgraph->nodes[i_gdn] : nullptr;
                    ggml_cuda_gated_delta_net_fused_cache gdn_cache{};
                    const int skip_cpy = (gdn && gdn->op == GGML_OP_GATED_DELTA_NET)
                        ? ggml_cuda_try_gdn_cache_fusion(cgraph, i_gdn, gdn_cache) : 0;
                    if (skip_cpy > 0 && gdn->type == GGML_TYPE_F32 && !(gdn->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            ggml_get_op_params_i32(gdn, 2) == 3 &&
                            gdn->src[0]->ne[0] == 128 && gdn->src[2]->ne[0] == 64 &&
                            gdn->src[5]->ne[2] == H && gdn->src[2]->ne[2] == n_t && gdn->src[2]->ne[3] == 1 &&
                            gdn->src[0]->view_src == cgraph->nodes[sc_idx] && gdn->src[0]->view_offs == 0 &&
                            gdn->src[1]->view_src == cgraph->nodes[sc_idx] && gdn->src[1]->view_offs == (size_t) (H * 128) * sizeof(float) &&
                            gdn->src[2]->view_src == m.out && gdn->src[2]->view_offs == (size_t) (H * 512) * sizeof(float) &&
                            (!rs_node || ggml_cuda_view_root(gdn->src[5]) == rs_node)) {
                        const int i_cpy  = i_gdn + skip_cpy;
                        const int i_silu = next_real_gdp(i_cpy + 1);
                        const int i_mul1 = i_silu < cgraph->n_nodes ? next_real_gdp(i_silu + 1) : cgraph->n_nodes;
                        const int i_rms  = i_mul1 < cgraph->n_nodes ? next_real_gdp(i_mul1 + 1) : cgraph->n_nodes;
                        const int i_mul2 = i_rms  < cgraph->n_nodes ? next_real_gdp(i_rms  + 1) : cgraph->n_nodes;
                        if (i_mul2 < cgraph->n_nodes) {
                            const ggml_tensor * silu_n = cgraph->nodes[i_silu];
                            const ggml_tensor * mul1_n = cgraph->nodes[i_mul1];
                            const ggml_tensor * rms_n  = cgraph->nodes[i_rms];
                            ggml_tensor *       mul2_n = cgraph->nodes[i_mul2];
                            const ggml_tensor * gdn_side = (mul1_n->op == GGML_OP_MUL)
                                ? ((mul1_n->src[0] == silu_n) ? mul1_n->src[1] : (mul1_n->src[1] == silu_n) ? mul1_n->src[0] : nullptr)
                                : nullptr;
                            const ggml_tensor * r_side = (mul2_n->op == GGML_OP_MUL)
                                ? ((ggml_cuda_view_root(mul2_n->src[0]) == rms_n) ? mul2_n->src[0]
                                   : (ggml_cuda_view_root(mul2_n->src[1]) == rms_n) ? mul2_n->src[1] : nullptr)
                                : nullptr;
                            const ggml_tensor * norm_w = r_side ? ((mul2_n->src[0] == r_side) ? mul2_n->src[1] : mul2_n->src[0]) : nullptr;
                            const ggml_tensor * g_proj = (silu_n->op == GGML_OP_UNARY && ggml_get_unary_op(silu_n) == GGML_UNARY_OP_SILU)
                                ? silu_n->src[0] : nullptr;
                            const int64_t D = H * 64;
                            const bool chain_ok = g_proj && gdn_side && norm_w &&
                                    ggml_cuda_view_root(gdn_side) == gdn && gdn_side->view_offs == 0 &&
                                    rms_n->op == GGML_OP_RMS_NORM && ggml_cuda_view_root(rms_n->src[0]) == mul1_n &&
                                    rms_n->src[0]->ne[0] == 64 && rms_n->src[0]->ne[1] == H &&
                                    g_proj->type == GGML_TYPE_F32 && norm_w->type == GGML_TYPE_F32 && mul2_n->type == GGML_TYPE_F32 &&
                                    ggml_is_contiguous(g_proj) && ggml_is_contiguous(norm_w) && ggml_is_contiguous(mul2_n) &&
                                    ggml_nelements(g_proj) == D * n_t && ggml_nelements(norm_w) == D && ggml_nelements(mul2_n) == D * n_t &&
                                    !(m.out->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                                    !(cgraph->nodes[sc_idx]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                                    !(silu_n->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                                    !(mul1_n->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                                    !(rms_n->flags & GGML_TENSOR_FLAG_OUTPUT);
                            if (chain_ok) {
                                // Verify no node outside [i .. i_mul2] reads any elided intermediate tensor.
                                const ggml_tensor * dead[8] = {
                                    m.out, cgraph->nodes[sc_idx - 1], cgraph->nodes[sc_idx],
                                    rs_node, gdn, silu_n, mul1_n, rms_n
                                };
                                bool ext_read = false;
                                for (int j = i_mul2 + 1; j < cgraph->n_nodes && !ext_read; ++j) {
                                    const ggml_tensor * nj = cgraph->nodes[j];
                                    if (ggml_cuda_is_view_or_noop(nj)) {
                                        continue;
                                    }
                                    for (int q = 0; q < GGML_MAX_SRC && !ext_read; ++q) {
                                        const ggml_tensor * sq = nj->src[q];
                                        if (!sq) continue;
                                        const ggml_tensor * sr = sq;
                                        while (sr->view_src) sr = sr->view_src;
                                        for (const ggml_tensor * dt : dead) {
                                            if (dt && (sq == dt || sr == dt)) {
                                                ext_read = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                                const ggml_tensor * ssm_st_base = rs_node ? rs_node->src[0] : gdn->src[5];
                                const ggml_tensor * ssm_ids_t   = rs_node ? rs_node->src[1] : nullptr;
                                const ggml_tensor * conv_st_t   = gathered ? m.root->src[0] : m.root;
                                const ggml_tensor * stash_t     = gdn->src[6];
                                const ggml_tensor * ctl_t       = gdn->src[7];
                                const auto ov = [](const ggml_tensor * a, const ggml_tensor * b) {
                                    if (!a || !b || !a->data || !b->data) return false;
                                    const char * pa = (const char *) a->data, * pb = (const char *) b->data;
                                    return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
                                };
                                bool mem_ok = !ext_read &&
                                    ((uintptr_t) ssm_st_base->data & 15) == 0 &&
                                    ((uintptr_t) gdn_cache.data & 15) == 0 &&
                                    !ov(mul2_n, m.x0) && !ov(mul2_n, m.x1) && !ov(mul2_n, m.x2) &&
                                    !ov(mul2_n, g_proj) && !ov(mul2_n, m.w) && !ov(mul2_n, norm_w) &&
                                    !ov(mul2_n, gdn->src[3]) && !ov(mul2_n, gdn->src[4]) &&
                                    !ov(mul2_n, conv_st_t) && !ov(mul2_n, ssm_st_base) &&
                                    !ov(mul2_n, ssm_ids_t) && !ov(mul2_n, stash_t) && !ov(mul2_n, ctl_t);
                                for (int k = 0; k < m.slots.n && mem_ok; ++k) {
                                    const char * pa = (const char *) mul2_n->data;
                                    const char * pb = m.slots.dst[k];
                                    mem_ok = !(pa < pb + m.slots.nb1[k] && pb < pa + ggml_nbytes(mul2_n));
                                }
                                if (mem_ok) {
                                    const ggml_tensor * qk_rms = cgraph->nodes[sc_idx - 1];
                                    const ggml_tensor * qk_sc  = cgraph->nodes[sc_idx];
                                    float qk_eps = 1e-6f, norm_eps = 1e-5f;
                                    memcpy(&qk_eps, qk_rms->op_params, sizeof(float));
                                    memcpy(&norm_eps, rms_n->op_params, sizeof(float));
                                    const int replay_mode = (cuda_ctx->gdn_precommit && stash_t != nullptr) ? 2 : 0;
                                    const float * s_in = (replay_mode == 2) ? gdn_cache.data : (const float *) ssm_st_base->data;
                                    const int32_t * s_ids = (replay_mode == 2 || !rs_node) ? nullptr : (const int32_t *) ssm_ids_t->data;
                                    const int64_t s_row_stride = (replay_mode == 2 || !rs_node) ? 0 : (int64_t) (ssm_st_base->nb[1] / sizeof(float));

                                    ggml_cuda_gdp_fused_decode_args fa{};
                                    fa.q_proj                = (const float *) m.x0->data;
                                    fa.k_proj                = (const float *) m.x1->data;
                                    fa.v_proj                = (const float *) m.x2->data;
                                    fa.g_proj                = (const float *) g_proj->data;
                                    fa.conv_state            = st;
                                    fa.conv_ids              = ids;
                                    fa.conv_row_stride       = row;
                                    fa.conv_w                = (const float *) m.w->data;
                                    fa.conv_w_stride         = (int64_t) (m.w->nb[1] / sizeof(float));
                                    fa.conv_slots            = m.slots;
                                    fa.qk_eps                = qk_eps;
                                    fa.qk_scale              = ggml_get_op_params_f32(qk_sc, 0);
                                    fa.g_d                   = (const float *) gdn->src[3]->data;
                                    fa.beta_d                = (const float *) gdn->src[4]->data;
                                    fa.sg1                   = (int64_t) (gdn->src[3]->nb[1] / sizeof(float));
                                    fa.sg2                   = (int64_t) (gdn->src[3]->nb[2] / sizeof(float));
                                    fa.sb1                   = (int64_t) (gdn->src[4]->nb[1] / sizeof(float));
                                    fa.sb2                   = (int64_t) (gdn->src[4]->nb[2] / sizeof(float));
                                    fa.ssm_state_in          = s_in;
                                    fa.ssm_state_ids         = s_ids;
                                    fa.ssm_state_row_stride  = s_row_stride;
                                    fa.ssm_state_out         = gdn_cache.data;
                                    fa.ssm_state_slot_stride = gdn_cache.slot_stride;
                                    fa.K                     = ggml_get_op_params_i32(gdn, 0);
                                    fa.stash                 = stash_t ? (float *) stash_t->data : nullptr;
                                    fa.ctl                   = ctl_t ? (const int *) ctl_t->data : nullptr;
                                    fa.stash_row             = stash_t ? stash_t->ne[0] : 0;
                                    fa.stash_w               = stash_t ? (stash_t->ne[1] / 2) : 0;
                                    fa.replay_mode           = replay_mode;
                                    fa.ssm_norm              = (const float *) norm_w->data;
                                    fa.norm_eps              = norm_eps;
                                    fa.dst                   = (float *) mul2_n->data;
                                    fa.dst_q8_1              = ggml_cuda_q8_1_produce_out(*cuda_ctx, cgraph, i_mul2);
                                    fa.q_stride              = (int64_t) (m.x0->nb[1] / sizeof(float));
                                    fa.k_stride              = (int64_t) (m.x1->nb[1] / sizeof(float));
                                    fa.v_stride              = (int64_t) (m.x2->nb[1] / sizeof(float));
                                    fa.g_proj_stride         = (int64_t) (g_proj->nb[1] / sizeof(float));
                                    fa.dst_stride            = (int64_t) (mul2_n->nb[1] / sizeof(float));
                                    fa.H                     = H;
                                    fa.n_tokens              = n_t;

                                    static bool logged_gdp_fused = false;
                                    if (!logged_gdp_fused) {
                                        logged_gdp_fused = true;
                                        fprintf(stderr, "[valinor] gdp_fused_decode active: H=%lld n_tokens=%lld K=%d replay=%d q8=%d\n",
                                                (long long) H, (long long) n_t, fa.K, fa.stash != nullptr ? 1 : 0, fa.dst_q8_1 != nullptr ? 1 : 0);
                                    }
                                    ggml_cuda_op_gdp_fused_decode(*cuda_ctx, fa);
                                    return i_mul2 - i;
                                }
                            }
                        }
                    }
                }
            }

            if (sc_idx > 0) {
                cuda_ctx->conv_qk_inplace.erase(cgraph->nodes[sc_idx]);
            }
            cuda_ctx->conv_out_f16.erase(m.out);
            // a prompt batch whose q/k norm was not allocated (GGML_TENSOR_FLAG_ELIDED, graph_optimize): the norm goes
            // to the q and k channels of the conv's own output, which nothing else reads; else it takes memory after all
            if (sc_idx > 0 && (cgraph->nodes[sc_idx]->flags & GGML_TENSOR_FLAG_ELIDED)) {
                ggml_tensor * sc = cgraph->nodes[sc_idx];
                const ggml_tensor * rms = cgraph->nodes[sc_idx - 1];
                const int64_t n_qk = rms->src[0]->ne[0] * rms->src[0]->ne[1];
                if (m.has_row_tail && ggml_cuda_conv_low_channels_unread(cgraph, sc_idx, m.out, n_qk)) {
                    float eps;
                    memcpy(&eps, rms->op_params, sizeof(float));
                    // a row tail: the chunked gated delta rule and the norm are the output's only readers
                    // (ggml_cuda_conv_alias_root), so it may be FP16 for the chunks of 64
                    const bool f16 = ggml_cuda_gdn_f16() && state->ne[1] % 128 == 0 &&
                                     (ggml_cuda_ssm_conv_long_t() & (ggml_cuda_ssm_conv_long_t() - 1)) == 0;
                    ggml_cuda_op_ssm_conv_cached(*cuda_ctx, st, ids, row, x_arg, m.w, (float *) m.out->data,
                                                 state->ne[1], m.x->ne[0], state->ne[2], m.silu, m.slots,
                                                 nullptr, n_qk, eps, ggml_get_op_params_f32(sc, 0), true, m.row_tail, true, f16,
                                                 x1_arg, x2_arg);
                    cuda_ctx->conv_qk_inplace[sc] = m.out;
                    if (f16) {
                        cuda_ctx->conv_out_f16.insert(m.out);
                    }
                    return sc_idx - i;
                }
                ggml_cuda_elided_rescue(cuda_ctx, cgraph, sc_idx - 1);
                ggml_cuda_elided_rescue(cuda_ctx, cgraph, sc_idx);
            }
            if (sc_idx > 0) {
                ggml_tensor * sc = cgraph->nodes[sc_idx];
                const ggml_tensor * rms = cgraph->nodes[sc_idx - 1];
                const auto overlaps = [sc](const ggml_tensor * t) {
                    if (t == nullptr || t->data == nullptr) {
                        return false;
                    }
                    const char * a = (const char *) sc->data;
                    const char * b = (const char *) t->data;
                    return a < b + ggml_nbytes(t) && b < a + ggml_nbytes(sc);
                };
                // the state comes from the cache rows when the gather is skipped (its own memory is never used)
                bool ok = !overlaps(x_arg) && !overlaps(x1_arg) && !overlaps(x2_arg) && !overlaps(m.w) && !overlaps(m.out) &&
                          (gathered ? !overlaps(m.root->src[0]) && !overlaps(m.root->src[1]) : !overlaps(m.root));
                for (int k = 0; k < m.slots.n && ok; k++) {
                    const char * a = (const char *) sc->data;
                    ok = !(a < m.slots.dst[k] + m.slots.nb1[k] * state->ne[2] && m.slots.dst[k] < a + ggml_nbytes(sc));
                }
                if (ok) {
                    float eps;
                    memcpy(&eps, rms->op_params, sizeof(float));
                    const int64_t n_qk = rms->src[0]->ne[0] * rms->src[0]->ne[1];
                    // a prompt batch: q and k are read from the norm's output only, their raw channels go unwritten
                    // (156 MB per layer at a 9536-token ubatch). GGML_CUDA_CONV_QK_DST=1 writes them anyway
                    static const bool qk_dst = getenv("GGML_CUDA_CONV_QK_DST") && atoi(getenv("GGML_CUDA_CONV_QK_DST")) != 0;
                    const bool qk_unused = !qk_dst && ggml_cuda_conv_low_channels_unread(cgraph, sc_idx, m.out, n_qk);
                    static bool qk_said = false;
                    if (qk_unused && !qk_said) {
                        qk_said = true;
                        GGML_LOG_INFO("%s: a prompt batch's conv leaves the raw q/k channels unwritten\n", __func__);
                    }
                    ggml_cuda_op_ssm_conv_cached(*cuda_ctx, st, ids, row, x_arg, m.w, (float *) m.out->data,
                                                 state->ne[1], m.x->ne[0], state->ne[2], m.silu, m.slots,
                                                 (float *) sc->data, n_qk, eps,
                                                 ggml_get_op_params_f32(sc, 0), qk_unused, m.row_tail, false, false,
                                                 x1_arg, x2_arg);
                    return sc_idx - i;
                }
            }
            // the l2 norm reads q and k in the conv's own rows: with the rows moved, only the conv computes it
            GGML_ASSERT(!m.has_row_tail && "a conv output with a row tail whose l2 norm the conv does not compute");
            ggml_cuda_op_ssm_conv_cached(*cuda_ctx, st, ids, row, x_arg, m.w, (float *) m.out->data,
                                         state->ne[1], m.x->ne[0], state->ne[2], m.silu, m.slots,
                                         nullptr, 0, 0.0f, 1.0f, false, nullptr, false, false,
                                         x1_arg, x2_arg, m.bias);
            return m.last - i;
        }
        // Rescue elided pre-concat nodes if fusion ever declined at runtime
        if (node->flags & GGML_TENSOR_FLAG_ELIDED) {
            ggml_cuda_elided_rescue(cuda_ctx, cgraph, i);
        }
    }

    // NemoChonk prefill GDN gates: sigmoid(beta) -> add(alpha, dt) -> softplus -> mul(A) [-> clamp]
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID && i + 3 < cgraph->n_nodes) {
        const auto next_real = [&](int from) {
            while (from < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[from])) {
                from++;
            }
            return from;
        };
        const int i_add = next_real(i + 1);
        const int i_sp  = i_add < cgraph->n_nodes ? next_real(i_add + 1) : cgraph->n_nodes;
        const int i_mul = i_sp  < cgraph->n_nodes ? next_real(i_sp  + 1) : cgraph->n_nodes;
        if (i_mul < cgraph->n_nodes) {
            ggml_tensor * sig = node;
            const ggml_tensor * add = cgraph->nodes[i_add];
            const ggml_tensor * sp  = cgraph->nodes[i_sp];
            ggml_tensor * mul = cgraph->nodes[i_mul];
            const int i_cl_cand = next_real(i_mul + 1);
            ggml_tensor * cl = (i_cl_cand < cgraph->n_nodes && cgraph->nodes[i_cl_cand]->op == GGML_OP_CLAMP &&
                                cgraph->nodes[i_cl_cand]->src[0] == mul) ? cgraph->nodes[i_cl_cand] : nullptr;
            const int i_gout = cl ? i_cl_cand : i_mul;
            ggml_tensor * g_out = cl ? cl : mul;
            if (add->op == GGML_OP_ADD && sp->op == GGML_OP_UNARY && ggml_get_unary_op(sp) == GGML_UNARY_OP_SOFTPLUS &&
                    sp->src[0] == add && mul->op == GGML_OP_MUL && (mul->src[0] == sp || mul->src[1] == sp)) {
                const ggml_tensor * beta_in  = sig->src[0];
                const ggml_tensor * alpha_in = add->src[0];
                const ggml_tensor * dt       = add->src[1];
                const ggml_tensor * sa       = mul->src[0] == sp ? mul->src[1] : mul->src[0];
                const int64_t ha = alpha_in->ne[0];
                const int count  = i_gout - i + 1;
                if (count <= 16 && beta_in->type == GGML_TYPE_F32 && ggml_is_contiguous(beta_in) &&
                        alpha_in->type == GGML_TYPE_F32 && ggml_is_contiguous(alpha_in) &&
                        ggml_are_same_shape(add, alpha_in) &&
                        dt->type == GGML_TYPE_F32 && ggml_is_contiguous(dt) && ggml_nelements(dt) == ha &&
                        sa->type == GGML_TYPE_F32 && ggml_is_contiguous(sa) && ggml_nelements(sa) == ha &&
                        sig->type == GGML_TYPE_F32 && ggml_is_contiguous(sig) &&
                        g_out->type == GGML_TYPE_F32 && ggml_is_contiguous(g_out)) {
                    enum ggml_op ops[16];
                    int outs[16];
                    int n_outs = 0;
                    for (int k = 0; k < count; k++) {
                        ops[k] = cgraph->nodes[i + k]->op;
                        if (i + k == i || i + k == i_gout || ggml_cuda_is_view_or_noop(cgraph->nodes[i + k])) {
                            outs[n_outs++] = i + k;
                        }
                    }
                    const auto ov = [](const ggml_tensor * a, const ggml_tensor * b) {
                        const char * pa = (const char *) a->data, * pb = (const char *) b->data;
                        return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
                    };
                    const auto exact = [](const ggml_tensor * a, const ggml_tensor * b) {
                        return a->data == b->data && ggml_nbytes(a) == ggml_nbytes(b);
                    };
                    const bool mem_ok = (!ov(sig, beta_in) || exact(sig, beta_in)) && !ov(sig, alpha_in) &&
                                        !ov(sig, dt) && !ov(sig, sa) && !ov(sig, g_out) &&
                                        (!ov(g_out, alpha_in) || exact(g_out, alpha_in)) && !ov(g_out, beta_in) &&
                                        !ov(g_out, dt) && !ov(g_out, sa);
                    if (mem_ok && ggml_can_fuse_subgraph(cgraph, i, count, ops, outs, n_outs)) {
                        float cmin = 0.0f, cmax = 0.0f;
                        if (cl) {
                            memcpy(&cmin, (const float *) cl->op_params + 0, sizeof(float));
                            memcpy(&cmax, (const float *) cl->op_params + 1, sizeof(float));
                        }
                        // Pass 3B: if the immediately following real node is the NemoChonk GDP concat chain,
                        // absorb gdn_gates directly into k_gdp_fused_decode_f32 (deletes all 32 k_gdn_gates_general launches/step).
                        if (ggml_cuda_gdp_fused_decode_enabled() &&
                                !(sig->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                                !(g_out->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                            int i_cat = i_gout + 1;
                            const ggml_tensor * conv_gather_node = nullptr;
                            while (i_cat < cgraph->n_nodes) {
                                const ggml_tensor * cn = cgraph->nodes[i_cat];
                                if (ggml_cuda_is_view_or_noop(cn) || ggml_is_empty(cn)) {
                                    i_cat++;
                                } else if (cn->op == GGML_OP_GET_ROWS &&
                                           (cuda_ctx->gdn_gathers.count(cn) > 0 || ggml_cuda_conv_absorbs_gather(cgraph, i_cat))) {
                                    conv_gather_node = cn;
                                    i_cat++;
                                } else {
                                    break;
                                }
                            }
                            if (i_cat < cgraph->n_nodes && cgraph->nodes[i_cat]->op == GGML_OP_CONCAT) {
                                int conv_ci = i_cat;
                                const ggml_tensor * cat0 = cgraph->nodes[i_cat];
                                if (i_cat + 2 < cgraph->n_nodes && ggml_get_op_params_i32(cat0, 0) == 0 &&
                                        cgraph->nodes[i_cat + 1]->op == GGML_OP_CONCAT && cgraph->nodes[i_cat + 1]->src[0] == cat0) {
                                    int k2 = i_cat + 2;
                                    while (k2 < cgraph->n_nodes) {
                                        const ggml_tensor * kn = cgraph->nodes[k2];
                                        if (ggml_cuda_is_view_or_noop(kn)) {
                                            k2++;
                                        } else if (kn->op == GGML_OP_GET_ROWS &&
                                                   (cuda_ctx->gdn_gathers.count(kn) > 0 || ggml_cuda_conv_absorbs_gather(cgraph, k2))) {
                                            conv_gather_node = kn;
                                            k2++;
                                        } else {
                                            break;
                                        }
                                    }
                                    if (k2 < cgraph->n_nodes && cgraph->nodes[k2]->op == GGML_OP_CONCAT) {
                                        const ggml_tensor * s1 = cgraph->nodes[k2]->src[1];
                                        if (s1 && s1->op == GGML_OP_TRANSPOSE && s1->view_offs == 0) {
                                            s1 = s1->src[0];
                                        }
                                        if (s1 && ggml_cuda_view_root(s1) == cgraph->nodes[i_cat + 1]) {
                                            conv_ci = k2;
                                        }
                                    }
                                }
                                ggml_tensor * conv_node = cgraph->nodes[conv_ci];
                                ggml_cuda_conv_cached_match m;
                                const ggml_tensor * conv_root = ggml_cuda_view_root(conv_node->src[0]);
                                const bool gathered = cuda_ctx->gdn_gathers.count(conv_root) > 0 ||
                                                      (conv_gather_node != nullptr && conv_root == conv_gather_node);
                                if (ggml_cuda_match_conv_cached(cgraph, conv_ci, m, gathered) && m.cc1_idx == i_cat &&
                                        m.x0 && m.x1 && m.x2 && m.silu && !m.has_row_tail &&
                                        conv_node->src[0]->ne[2] == 1 && m.x->ne[0] >= 1 && m.x->ne[0] <= 8) {
                                    const int sc_idx = ggml_cuda_match_conv_l2_norm(cgraph, m.last, m.out);
                                    const int64_t n_t = m.x->ne[0];
                                    const int64_t H   = m.x0->ne[0] / 128;
                                    const auto next_real_gdp = [&](int from) {
                                        while (from < cgraph->n_nodes &&
                                                (ggml_cuda_is_view_or_noop(cgraph->nodes[from]) || ggml_is_empty(cgraph->nodes[from]))) {
                                            from++;
                                        }
                                        return from;
                                    };
                                    if (sc_idx > 0 && H > 0 && m.x0->ne[0] == H * 128 && m.x1->ne[0] == H * 384 && m.x2->ne[0] == H * 192 &&
                                            conv_node->src[0]->ne[1] == H * 704 &&
                                            alpha_in->ne[0] == H && ggml_nelements(alpha_in) == H * n_t &&
                                            beta_in->ne[0] == H * 3 && ggml_nelements(beta_in) == H * 3 * n_t) {
                                        const int i_after_sc = next_real_gdp(sc_idx + 1);
                                        const ggml_tensor * rs_node = nullptr;
                                        int i_gdn = i_after_sc;
                                        if (i_after_sc < cgraph->n_nodes && cgraph->nodes[i_after_sc]->op == GGML_OP_GET_ROWS &&
                                                !(cgraph->nodes[i_after_sc]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                                            rs_node = cgraph->nodes[i_after_sc];
                                            i_gdn   = next_real_gdp(i_after_sc + 1);
                                        }
                                        ggml_tensor * gdn = (i_gdn < cgraph->n_nodes) ? cgraph->nodes[i_gdn] : nullptr;
                                        ggml_cuda_gated_delta_net_fused_cache gdn_cache{};
                                        const int skip_cpy = (gdn && gdn->op == GGML_OP_GATED_DELTA_NET)
                                            ? ggml_cuda_try_gdn_cache_fusion(cgraph, i_gdn, gdn_cache) : 0;
                                        if (skip_cpy > 0 && gdn->type == GGML_TYPE_F32 && !(gdn->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                                                ggml_get_op_params_i32(gdn, 2) == 3 &&
                                                gdn->src[0]->ne[0] == 128 && gdn->src[2]->ne[0] == 64 &&
                                                gdn->src[5]->ne[2] == H && gdn->src[2]->ne[2] == n_t && gdn->src[2]->ne[3] == 1 &&
                                                gdn->src[0]->view_src == cgraph->nodes[sc_idx] && gdn->src[0]->view_offs == 0 &&
                                                gdn->src[1]->view_src == cgraph->nodes[sc_idx] && gdn->src[1]->view_offs == (size_t) (H * 128) * sizeof(float) &&
                                                gdn->src[2]->view_src == m.out && gdn->src[2]->view_offs == (size_t) (H * 512) * sizeof(float) &&
                                                ggml_cuda_view_root(gdn->src[3]) == g_out && gdn->src[3]->view_offs == 0 &&
                                                ggml_cuda_view_root(gdn->src[4]) == sig && gdn->src[4]->view_offs == 0 &&
                                                (!rs_node || ggml_cuda_view_root(gdn->src[5]) == rs_node)) {
                                            const int i_cpy  = i_gdn + skip_cpy;
                                            const int i_silu = next_real_gdp(i_cpy + 1);
                                            const int i_mul1 = i_silu < cgraph->n_nodes ? next_real_gdp(i_silu + 1) : cgraph->n_nodes;
                                            const int i_rms  = i_mul1 < cgraph->n_nodes ? next_real_gdp(i_mul1 + 1) : cgraph->n_nodes;
                                            const int i_mul2 = i_rms  < cgraph->n_nodes ? next_real_gdp(i_rms  + 1) : cgraph->n_nodes;
                                            if (i_mul2 < cgraph->n_nodes) {
                                                const ggml_tensor * silu_n = cgraph->nodes[i_silu];
                                                const ggml_tensor * mul1_n = cgraph->nodes[i_mul1];
                                                const ggml_tensor * rms_n  = cgraph->nodes[i_rms];
                                                ggml_tensor *       mul2_n = cgraph->nodes[i_mul2];
                                                const ggml_tensor * gdn_side = (mul1_n->op == GGML_OP_MUL)
                                                    ? ((mul1_n->src[0] == silu_n) ? mul1_n->src[1] : (mul1_n->src[1] == silu_n) ? mul1_n->src[0] : nullptr)
                                                    : nullptr;
                                                const ggml_tensor * r_side = (mul2_n->op == GGML_OP_MUL)
                                                    ? ((ggml_cuda_view_root(mul2_n->src[0]) == rms_n) ? mul2_n->src[0]
                                                       : (ggml_cuda_view_root(mul2_n->src[1]) == rms_n) ? mul2_n->src[1] : nullptr)
                                                    : nullptr;
                                                const ggml_tensor * norm_w = r_side ? ((mul2_n->src[0] == r_side) ? mul2_n->src[1] : mul2_n->src[0]) : nullptr;
                                                const ggml_tensor * g_proj = (silu_n->op == GGML_OP_UNARY && ggml_get_unary_op(silu_n) == GGML_UNARY_OP_SILU)
                                                    ? silu_n->src[0] : nullptr;
                                                const int64_t D = H * 64;
                                                const bool chain_ok = g_proj && gdn_side && norm_w &&
                                                        ggml_cuda_view_root(gdn_side) == gdn && gdn_side->view_offs == 0 &&
                                                        rms_n->op == GGML_OP_RMS_NORM && ggml_cuda_view_root(rms_n->src[0]) == mul1_n &&
                                                        rms_n->src[0]->ne[0] == 64 && rms_n->src[0]->ne[1] == H &&
                                                        g_proj->type == GGML_TYPE_F32 && norm_w->type == GGML_TYPE_F32 && mul2_n->type == GGML_TYPE_F32 &&
                                                        ggml_is_contiguous(g_proj) && ggml_is_contiguous(norm_w) && ggml_is_contiguous(mul2_n) &&
                                                        ggml_nelements(g_proj) == D * n_t && ggml_nelements(norm_w) == D && ggml_nelements(mul2_n) == D * n_t &&
                                                        !(m.out->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                                                        !(cgraph->nodes[sc_idx]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                                                        !(silu_n->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                                                        !(mul1_n->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                                                        !(rms_n->flags & GGML_TENSOR_FLAG_OUTPUT);
                                                if (chain_ok) {
                                                    const ggml_tensor * dead[10] = {
                                                        sig, g_out, m.out, cgraph->nodes[sc_idx - 1], cgraph->nodes[sc_idx],
                                                        rs_node, gdn, silu_n, mul1_n, rms_n
                                                    };
                                                    bool ext_read = false;
                                                    for (int j = i_mul2 + 1; j < cgraph->n_nodes && !ext_read; ++j) {
                                                        const ggml_tensor * nj = cgraph->nodes[j];
                                                        if (ggml_cuda_is_view_or_noop(nj)) {
                                                            continue;
                                                        }
                                                        for (int q = 0; q < GGML_MAX_SRC && !ext_read; ++q) {
                                                            const ggml_tensor * sq = nj->src[q];
                                                            if (!sq) continue;
                                                            const ggml_tensor * sr = sq;
                                                            while (sr->view_src) sr = sr->view_src;
                                                            for (const ggml_tensor * dtx : dead) {
                                                                if (dtx && (sq == dtx || sr == dtx)) {
                                                                    ext_read = true;
                                                                    break;
                                                                }
                                                            }
                                                        }
                                                    }
                                                    const ggml_tensor * ssm_st_base = rs_node ? rs_node->src[0] : gdn->src[5];
                                                    const ggml_tensor * ssm_ids_t   = rs_node ? rs_node->src[1] : nullptr;
                                                    const ggml_tensor * conv_st_t   = gathered ? m.root->src[0] : m.root;
                                                    const ggml_tensor * stash_t     = gdn->src[6];
                                                    const ggml_tensor * ctl_t       = gdn->src[7];
                                                    const auto ov2 = [](const ggml_tensor * a, const ggml_tensor * b) {
                                                        if (!a || !b || !a->data || !b->data) return false;
                                                        const char * pa = (const char *) a->data, * pb = (const char *) b->data;
                                                        return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
                                                    };
                                                    bool gdp_mem_ok = !ext_read &&
                                                        ((uintptr_t) ssm_st_base->data & 15) == 0 &&
                                                        ((uintptr_t) gdn_cache.data & 15) == 0 &&
                                                        !ov2(mul2_n, m.x0) && !ov2(mul2_n, m.x1) && !ov2(mul2_n, m.x2) &&
                                                        !ov2(mul2_n, g_proj) && !ov2(mul2_n, m.w) && !ov2(mul2_n, norm_w) &&
                                                        !ov2(mul2_n, alpha_in) && !ov2(mul2_n, beta_in) &&
                                                        !ov2(mul2_n, dt) && !ov2(mul2_n, sa) &&
                                                        !ov2(mul2_n, conv_st_t) && !ov2(mul2_n, ssm_st_base) &&
                                                        !ov2(mul2_n, ssm_ids_t) && !ov2(mul2_n, stash_t) && !ov2(mul2_n, ctl_t);
                                                    for (int k2 = 0; k2 < m.slots.n && gdp_mem_ok; ++k2) {
                                                        const char * pa = (const char *) mul2_n->data;
                                                        const char * pb = m.slots.dst[k2];
                                                        gdp_mem_ok = !(pa < pb + m.slots.nb1[k2] && pb < pa + ggml_nbytes(mul2_n));
                                                    }
                                                    if (gdp_mem_ok) {
                                                        const ggml_tensor * qk_rms = cgraph->nodes[sc_idx - 1];
                                                        const ggml_tensor * qk_sc  = cgraph->nodes[sc_idx];
                                                        float qk_eps = 1e-6f, norm_eps = 1e-5f;
                                                        memcpy(&qk_eps, qk_rms->op_params, sizeof(float));
                                                        memcpy(&norm_eps, rms_n->op_params, sizeof(float));
                                                        const ggml_tensor * state = conv_node->src[0];
                                                        const float *   st  = gathered ? (const float *) m.root->src[0]->data : (const float *) m.root->data;
                                                        const int32_t * ids = gathered ? (const int32_t *) m.root->src[1]->data : nullptr;
                                                        const int64_t   row = gathered ? (int64_t) (m.root->src[0]->nb[1] / sizeof(float)) : state->ne[0] * state->ne[1];
                                                        const int replay_mode = (cuda_ctx->gdn_precommit && stash_t != nullptr) ? 2 : 0;
                                                        const float * s_in = (replay_mode == 2) ? gdn_cache.data : (const float *) ssm_st_base->data;
                                                        const int32_t * s_ids = (replay_mode == 2 || !rs_node) ? nullptr : (const int32_t *) ssm_ids_t->data;
                                                        const int64_t s_row_stride = (replay_mode == 2 || !rs_node) ? 0 : (int64_t) (ssm_st_base->nb[1] / sizeof(float));

                                                        ggml_cuda_gdp_fused_decode_args fa{};
                                                        fa.q_proj                = (const float *) m.x0->data;
                                                        fa.k_proj                = (const float *) m.x1->data;
                                                        fa.v_proj                = (const float *) m.x2->data;
                                                        fa.g_proj                = (const float *) g_proj->data;
                                                        fa.conv_state            = st;
                                                        fa.conv_ids              = ids;
                                                        fa.conv_row_stride       = row;
                                                        fa.conv_w                = (const float *) m.w->data;
                                                        fa.conv_w_stride         = (int64_t) (m.w->nb[1] / sizeof(float));
                                                        fa.conv_slots            = m.slots;
                                                        fa.qk_eps                = qk_eps;
                                                        fa.qk_scale              = ggml_get_op_params_f32(qk_sc, 0);
                                                        fa.g_d                   = (const float *) alpha_in->data;
                                                        fa.beta_d                = (const float *) beta_in->data;
                                                        fa.sg1                   = 1;
                                                        fa.sg2                   = (int64_t) (alpha_in->nb[1] / sizeof(float));
                                                        fa.sb1                   = 1;
                                                        fa.sb2                   = (int64_t) (beta_in->nb[1] / sizeof(float));
                                                        fa.gate_dt               = (const float *) dt->data;
                                                        fa.gate_sa               = (const float *) sa->data;
                                                        fa.gate_cmin             = cmin;
                                                        fa.gate_cmax             = cmax;
                                                        fa.gate_has_clamp        = cl != nullptr ? 1 : 0;
                                                        fa.ssm_state_in          = s_in;
                                                        fa.ssm_state_ids         = s_ids;
                                                        fa.ssm_state_row_stride  = s_row_stride;
                                                        fa.ssm_state_out         = gdn_cache.data;
                                                        fa.ssm_state_slot_stride = gdn_cache.slot_stride;
                                                        fa.K                     = ggml_get_op_params_i32(gdn, 0);
                                                        fa.stash                 = stash_t ? (float *) stash_t->data : nullptr;
                                                        fa.ctl                   = ctl_t ? (const int *) ctl_t->data : nullptr;
                                                        fa.stash_row             = stash_t ? stash_t->ne[0] : 0;
                                                        fa.stash_w               = stash_t ? (stash_t->ne[1] / 2) : 0;
                                                        fa.replay_mode           = replay_mode;
                                                        fa.ssm_norm              = (const float *) norm_w->data;
                                                        fa.norm_eps              = norm_eps;
                                                        fa.dst                   = (float *) mul2_n->data;
                                                        fa.dst_q8_1              = ggml_cuda_q8_1_produce_out(*cuda_ctx, cgraph, i_mul2);
                                                        fa.q_stride              = (int64_t) (m.x0->nb[1] / sizeof(float));
                                                        fa.k_stride              = (int64_t) (m.x1->nb[1] / sizeof(float));
                                                        fa.v_stride              = (int64_t) (m.x2->nb[1] / sizeof(float));
                                                        fa.g_proj_stride         = (int64_t) (g_proj->nb[1] / sizeof(float));
                                                        fa.dst_stride            = (int64_t) (mul2_n->nb[1] / sizeof(float));
                                                        fa.H                     = H;
                                                        fa.n_tokens              = n_t;

                                                        static bool logged_gdp_gates_fused = false;
                                                        if (!logged_gdp_gates_fused) {
                                                            logged_gdp_gates_fused = true;
                                                            fprintf(stderr, "[valinor] gdp_fused_decode+gates active: H=%lld n_tokens=%lld K=%d replay=%d q8=%d\n",
                                                                    (long long) H, (long long) n_t, fa.K, fa.stash != nullptr ? 1 : 0, fa.dst_q8_1 != nullptr ? 1 : 0);
                                                        }
                                                        ggml_cuda_op_gdp_fused_decode(*cuda_ctx, fa);
                                                        return i_mul2 - i;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        ggml_cuda_gdn_gates_general(*cuda_ctx, beta_in, alpha_in, dt, sa, sig, g_out, cmin, cmax, cl != nullptr);
                        return i_gout - i;
                    }
                }
            }
        }
    }

    // NemoChonk GDP output fusion: silu(g) -> mul(x, silu) -> reshape([64, h, T]) -> rms_norm -> reshape([D, T]) -> mul(w)
    // (+ optional q8_1_out for decode wo or f16 image for prefill wo) in one zero-LDS Wave32 kernel.
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SILU && i + 3 < cgraph->n_nodes) {
        static const bool gdp_out_on = !getenv("GGML_CUDA_GDP_OUT_FUSE") || atoi(getenv("GGML_CUDA_GDP_OUT_FUSE")) != 0;
        if (gdp_out_on) {
            const auto next_real = [&](int from) {
                while (from < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[from])) {
                    from++;
                }
                return from;
            };
            const int i_mul1 = next_real(i + 1);
            const int i_rms  = i_mul1 < cgraph->n_nodes ? next_real(i_mul1 + 1) : cgraph->n_nodes;
            const int i_mul2 = i_rms  < cgraph->n_nodes ? next_real(i_rms  + 1) : cgraph->n_nodes;
            const int count  = i_mul2 - i + 1;
            if (i_mul2 < cgraph->n_nodes && count <= 16) {
                const ggml_tensor * mul1 = cgraph->nodes[i_mul1];
                const ggml_tensor * rms  = cgraph->nodes[i_rms];
                ggml_tensor *       mul2 = cgraph->nodes[i_mul2];
                if (mul1->op == GGML_OP_MUL && (mul1->src[0] == node || mul1->src[1] == node) &&
                        rms->op == GGML_OP_RMS_NORM && ggml_cuda_view_root(rms->src[0]) == mul1 &&
                        rms->src[0]->ne[0] == 64 && rms->src[0]->ne[3] == 1 &&
                        mul2->op == GGML_OP_MUL) {
                    const ggml_tensor * x = (mul1->src[0] == node) ? mul1->src[1] : mul1->src[0];
                    const ggml_tensor * g = node->src[0];
                    const ggml_tensor * r_side = (ggml_cuda_view_root(mul2->src[0]) == rms) ? mul2->src[0]
                                               : (ggml_cuda_view_root(mul2->src[1]) == rms) ? mul2->src[1] : nullptr;
                    const ggml_tensor * w = r_side ? ((mul2->src[0] == r_side) ? mul2->src[1] : mul2->src[0]) : nullptr;
                    const int64_t n_heads = rms->src[0]->ne[1];
                    const int64_t D = 64 * n_heads;
                    if (w && x->type == GGML_TYPE_F32 && g->type == GGML_TYPE_F32 &&
                            w->type == GGML_TYPE_F32 && mul2->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(x) && ggml_is_contiguous(g) &&
                            ggml_is_contiguous(w) && ggml_is_contiguous(mul2) &&
                            ggml_nelements(x) == ggml_nelements(mul2) && ggml_nelements(g) == ggml_nelements(mul2) &&
                            ggml_nelements(w) == D && mul2->ne[0] == D && ggml_nelements(mul2) % D == 0) {
                        enum ggml_op ops[16];
                        int outs[16];
                        int n_outs = 0;
                        for (int k = 0; k < count; k++) {
                            ops[k] = cgraph->nodes[i + k]->op;
                            if (i + k == i_mul2 || ggml_cuda_is_view_or_noop(cgraph->nodes[i + k])) {
                                outs[n_outs++] = i + k;
                            }
                        }
                        const auto ov = [](const ggml_tensor * a, const ggml_tensor * b) {
                            const char * pa = (const char *) a->data, * pb = (const char *) b->data;
                            return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
                        };
                        const auto exact = [](const ggml_tensor * a, const ggml_tensor * b) {
                            return a->data == b->data && ggml_nbytes(a) == ggml_nbytes(b);
                        };
                        const bool mem_ok = (!ov(mul2, x) || exact(mul2, x)) &&
                                            (!ov(mul2, g) || exact(mul2, g)) && !ov(mul2, w);
                        if (mem_ok && ggml_can_fuse_subgraph(cgraph, i, count, ops, outs, n_outs)) {
                            float eps = 0.0f;
                            memcpy(&eps, rms->op_params, sizeof(float));
                            const ggml_tensor * img_mm = nullptr;
                            const ggml_cuda_img img = ggml_cuda_f16_image_target(*cuda_ctx, cgraph, i, mul2, &img_mm, false);
                            void * q8_out = (img.p == nullptr) ? ggml_cuda_q8_1_produce_out(*cuda_ctx, cgraph, i_mul2) : nullptr;
                            ggml_cuda_op_gdp_silu_rms_norm_mul(*cuda_ctx, x, g, w, mul2, eps, 64, n_heads, q8_out, img);
                            if (img.p) {
                                ggml_cuda_f16_image_written(*cuda_ctx, img_mm, img);
                            }
                            return i_mul2 - i;
                        }
                    }
                }
            }
        }
    }

    // gated delta net gates: add(alpha, dt) -> softplus -> mul(A), then sigmoid(b), next to each other
    // (views in between): one kernel
    if (node->op == GGML_OP_ADD && i + 3 < cgraph->n_nodes) {
        int idx[4] = { i, -1, -1, -1 };   // add, softplus, mul, sigmoid
        int k = i + 1;
        const auto next_real = [&](int from) {
            while (from < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[from])) {
                from++;
            }
            return from;
        };
        k = next_real(k);       idx[1] = k < cgraph->n_nodes ? k : -1;
        k = next_real(k + 1);   idx[2] = idx[1] >= 0 && k < cgraph->n_nodes ? k : -1;
        k = next_real(k + 1);   idx[3] = idx[2] >= 0 && k < cgraph->n_nodes ? k : -1;
        if (idx[3] >= 0) {
            const ggml_tensor * add = node;
            const ggml_tensor * sp  = cgraph->nodes[idx[1]];
            ggml_tensor *       mul = cgraph->nodes[idx[2]];
            ggml_tensor *       sig = cgraph->nodes[idx[3]];
            const auto vec = [](const ggml_tensor * t, int64_t n) {
                return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == n;
            };
            const int64_t H = add->ne[0];
            const int64_t n = ggml_nelements(add);
            const ggml_tensor * dt    = add->src[1];
            const ggml_tensor * alpha = add->src[0];
            const ggml_tensor * a     = mul->src[0] == sp ? mul->src[1] : mul->src[0];
            const ggml_tensor * b     = sig->src[0];
            if (sp->op == GGML_OP_UNARY && ggml_get_unary_op(sp) == GGML_UNARY_OP_SOFTPLUS && sp->src[0] == add &&
                    mul->op == GGML_OP_MUL && (mul->src[0] == sp || mul->src[1] == sp) &&
                    sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
                    vec(add, n) && vec(alpha, n) && vec(dt, H) && dt->ne[0] == H && vec(a, H) && a->ne[0] == H &&
                    vec(sp, n) && vec(mul, n) && vec(sig, n) && vec(b, n) && ggml_are_same_shape(add, alpha)) {
                const int count = idx[3] - i + 1;
                enum ggml_op ops[32];
                bool fits = count < 32;
                for (int j = 0; fits && j < count; j++) {
                    ops[j] = cgraph->nodes[i + j]->op;
                }
                // the outputs, and the views in between (the GDN reads g through a reshape)
                int outs[32];
                int n_outs = 0;
                for (int j = i; fits && j <= idx[3]; j++) {
                    if (j == idx[2] || j == idx[3] || ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                        outs[n_outs++] = j;
                    }
                }
                // each thread reads alpha[i] and b[i] before writing g[i] and beta[i]: an output may alias
                // alpha or b exactly (ggml-alloc gives beta the memory of alpha once the add has read
                // it), not dt or A (read by every token)
                const auto no_overlap = [&]() {
                    const ggml_tensor * ins[4] = { alpha, b, dt, a };
                    const ggml_tensor * os[2]  = { mul, sig };
                    for (const ggml_tensor * o : os) {
                        const char * lo = (const char *) o->data, * hi = lo + ggml_nbytes(o);
                        for (int j = 0; j < 4; j++) {
                            const char * il = (const char *) ins[j]->data, * ih = il + ggml_nbytes(ins[j]);
                            const bool exact = j < 2 && il == lo && ih == hi;
                            if (!exact && il < hi && lo < ih) {
                                return false;
                            }
                        }
                    }
                    const char * m0 = (const char *) mul->data, * s0 = (const char *) sig->data;
                    return !(m0 < s0 + ggml_nbytes(sig) && s0 < m0 + ggml_nbytes(mul));
                };
                if (fits && ggml_can_fuse_subgraph(cgraph, i, count, ops, outs, n_outs) && no_overlap()) {
                    ggml_cuda_op_gdn_gates(*cuda_ctx, alpha, dt, a, b, mul, sig);
                    return count - 1;
                }
            }
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_moe_hosted_merge_args hm;
                if (ggml_cuda_moe_hosted_take_merge_args(*cuda_ctx, match.experts, hm)) {
                    ggml_cuda_op_moe_weighted_reduction(
                        *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst, nullptr, nullptr, nullptr, &hm);
                } else {
                    const uint64_t * row_mask = ggml_cuda_moe_hosted_take_resident_mask(*cuda_ctx, match.experts);
                    ggml_cuda_op_moe_weighted_reduction(
                        *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst, nullptr, nullptr, row_mask);
                }
                return match.node_count - 1;
            }
        }
        // Fallback: if a hosted merge was deferred for this node and weighted_reduction didn't match, flush it now!
        ggml_cuda_moe_hosted_flush(*cuda_ctx, node);
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        cuda_ctx->gdn_o16 = ggml_cuda_gdn_out16_plan(cuda_ctx, cgraph, i) ? node : nullptr;
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // Mamba-2 dt fusion (Nemotron-H / Cascade-3): CONT(strided dt) -> ADD(dt, ssm_dt_b) -> SSM_SCAN [-> CPY(state)]
    // Reads strided dt directly from zxBCdt and adds ssm_dt_b inside ssm_scan / ssm_ssd_prepare_dt, eliminating 2 launches/layer.
    if (node->op == GGML_OP_CONT && i + 2 < cgraph->n_nodes) {
        GGML_DEV_ENV_BOOL(ssm_dt_fuse, "GGML_CUDA_SSM_DT_FUSE", true);
        if (ssm_dt_fuse) {
            const auto next_real_dt = [&](int from) {
                while (from < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[from])) {
                    from++;
                }
                return from;
            };
            const int i_add = next_real_dt(i + 1);
            const int i_ssm = i_add < cgraph->n_nodes ? next_real_dt(i_add + 1) : cgraph->n_nodes;
            const int count = i_ssm - i + 1;
            if (i_ssm < cgraph->n_nodes && count <= 16) {
                const ggml_tensor * add = cgraph->nodes[i_add];
                ggml_tensor *       ssm = cgraph->nodes[i_ssm];
                const ggml_tensor * dt_src = node->src[0];
                if (add->op == GGML_OP_ADD && (add->src[0] == node || add->src[1] == node) &&
                        ssm->op == GGML_OP_SSM_SCAN && ggml_cuda_view_root(ssm->src[2]) == add &&
                        dt_src && dt_src->type == GGML_TYPE_F32 && dt_src->nb[0] == sizeof(float) &&
                        dt_src->nb[1] <= (size_t) INT_MAX && dt_src->nb[2] <= (size_t) INT_MAX &&
                        dt_src->ne[0] == node->ne[0] && dt_src->ne[1] == node->ne[1] && dt_src->ne[2] == node->ne[2] &&
                        ssm->src[3]->nb[1] == sizeof(float) &&
                        (ssm->src[0]->ne[0] == 96 || ssm->src[0]->ne[0] == 128 || ssm->src[0]->ne[0] == 256)) {
                    const ggml_tensor * dt_bias = (add->src[0] == node) ? add->src[1] : add->src[0];
                    if (dt_bias && dt_bias->type == GGML_TYPE_F32 && ggml_is_contiguous(dt_bias) &&
                            dt_bias->ne[0] == dt_src->ne[0] && ggml_nelements(dt_bias) == dt_src->ne[0] &&
                            !(node->flags & GGML_TENSOR_FLAG_OUTPUT) && !(add->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                        enum ggml_op ops[16];
                        int outs[16];
                        int n_outs = 0;
                        for (int k = 0; k < count; ++k) {
                            ops[k] = cgraph->nodes[i + k]->op;
                            if (i + k == i_ssm || ggml_cuda_is_view_or_noop(cgraph->nodes[i + k])) {
                                outs[n_outs++] = i + k;
                            }
                        }
                        const auto ov_dt = [](const ggml_tensor * a, const ggml_tensor * b) {
                            const char * pa = (const char *) a->data, * pb = (const char *) b->data;
                            return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
                        };
                        if (!ov_dt(ssm, dt_src) && !ov_dt(ssm, dt_bias) &&
                                ggml_can_fuse_subgraph(cgraph, i, count, ops, outs, n_outs)) {
                            static bool logged_ssm_dt = false;
                            if (!logged_ssm_dt) {
                                logged_ssm_dt = true;
                                GGML_LOG_INFO("[valinor] ssm_dt_fuse active: H=%lld T=%lld S=%lld\n",
                                        (long long) dt_src->ne[0], (long long) dt_src->ne[1], (long long) dt_src->ne[2]);
                            }
                            ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
                            const int skip_cpy = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i_ssm, fused_state_cpy);
                            if (skip_cpy > 0) {
                                ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, ssm, fused_state_cpy, dt_src, dt_bias);
                                return (i_ssm + skip_cpy) - i;
                            }
                            ggml_cuda_op_ssm_scan(*cuda_ctx, ssm, dt_src, dt_bias);
                            return i_ssm - i;
                        }
                    }
                }
            }
        }
    }

    // Mamba-2 post-SSM fusion (Nemotron-H / Cascade-3):
    //   [CONT(z), MUL(x, ssm_d), ADD(y, mul_d)] -> GLU(SWIGLU_SPLIT) -> [RESHAPE] -> RMS_NORM -> MUL(ssm_norm)
    //   (+ optional q8_1_out for Q8_0 ssm_out decode or FP16 img for dense-f16 prefill) in one Wave32 kernel.
    if ((node->op == GGML_OP_CONT || node->op == GGML_OP_MUL) && i + 5 < cgraph->n_nodes &&
            ggml_cuda_info().devices[cuda_ctx->device].warp_size == 32) {
        GGML_DEV_ENV_BOOL(m2_post_fuse, "GGML_CUDA_MAMBA2_POST_FUSE", true);
        if (m2_post_fuse) {
            const auto next_real_m2 = [&](int from) {
                while (from < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[from])) {
                    from++;
                }
                return from;
            };
            const int i1 = next_real_m2(i + 1);
            const int i2 = i1 < cgraph->n_nodes ? next_real_m2(i1 + 1) : cgraph->n_nodes;
            const int i3 = i2 < cgraph->n_nodes ? next_real_m2(i2 + 1) : cgraph->n_nodes;
            const int i4 = i3 < cgraph->n_nodes ? next_real_m2(i3 + 1) : cgraph->n_nodes;
            const int i5 = i4 < cgraph->n_nodes ? next_real_m2(i4 + 1) : cgraph->n_nodes;
            const int count = i5 - i + 1;
            if (i5 < cgraph->n_nodes && count <= 24) {
                const ggml_tensor * cont_z = nullptr;
                const ggml_tensor * mul_d  = nullptr;
                const ggml_tensor * add_d  = nullptr;
                if (node->op == GGML_OP_CONT && cgraph->nodes[i1]->op == GGML_OP_MUL && cgraph->nodes[i2]->op == GGML_OP_ADD) {
                    cont_z = node;
                    mul_d  = cgraph->nodes[i1];
                    add_d  = cgraph->nodes[i2];
                } else if (node->op == GGML_OP_MUL && cgraph->nodes[i1]->op == GGML_OP_ADD && cgraph->nodes[i2]->op == GGML_OP_CONT) {
                    mul_d  = node;
                    add_d  = cgraph->nodes[i1];
                    cont_z = cgraph->nodes[i2];
                }
                const ggml_tensor * glu      = cgraph->nodes[i3];
                const ggml_tensor * rms      = cgraph->nodes[i4];
                ggml_tensor *       mul_norm = cgraph->nodes[i5];
                if (cont_z && mul_d && add_d &&
                        glu->op == GGML_OP_GLU && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                        ggml_get_op_params_i32(glu, 1) == 0 &&
                        glu->src[0] == cont_z && glu->src[1] == add_d &&
                        (add_d->src[0] == mul_d || add_d->src[1] == mul_d) &&
                        rms->op == GGML_OP_RMS_NORM && ggml_cuda_view_root(rms->src[0]) == glu &&
                        mul_norm->op == GGML_OP_MUL && (mul_norm->src[0] == rms || mul_norm->src[1] == rms)) {
                    const ggml_tensor * y        = (add_d->src[0] == mul_d) ? add_d->src[1] : add_d->src[0];
                    const ggml_tensor * z_src    = cont_z->src[0];
                    const ggml_tensor * ssm_norm = (mul_norm->src[0] == rms) ? mul_norm->src[1] : mul_norm->src[0];
                    // Identify x [head_dim, n_head, n_t, n_s] and ssm_d [1, n_head] from mul_d
                    const ggml_tensor * x     = (mul_d->src[0]->ne[0] > 1) ? mul_d->src[0] : mul_d->src[1];
                    const ggml_tensor * ssm_d = (mul_d->src[0] == x) ? mul_d->src[1] : mul_d->src[0];

                    const int64_t head_dim     = x->ne[0];
                    const int64_t n_head       = x->ne[1];
                    const int64_t n_seq_tokens = x->ne[2];
                    const int64_t n_seqs       = x->ne[3];
                    const int64_t D            = head_dim * n_head;
                    const int64_t group_size   = rms->src[0]->ne[0];
                    const int64_t n_group      = rms->src[0]->ne[1];

                    const bool shape_ok = head_dim > 0 && n_head > 0 && n_group > 0 &&
                            group_size * n_group == D && group_size % 128 == 0 && group_size <= 1024 &&
                            (group_size % head_dim == 0) &&
                            rms->src[0]->ne[2] == n_seq_tokens && rms->src[0]->ne[3] == n_seqs &&
                            y->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && z_src->type == GGML_TYPE_F32 &&
                            ssm_d->type == GGML_TYPE_F32 && ssm_norm->type == GGML_TYPE_F32 && mul_norm->type == GGML_TYPE_F32 &&
                            y->ne[0] == head_dim && y->ne[1] == n_head && y->ne[2] == n_seq_tokens && y->ne[3] == n_seqs &&
                            z_src->ne[0] == head_dim && z_src->ne[1] == n_head && z_src->ne[2] == n_seq_tokens && z_src->ne[3] == n_seqs &&
                            y->nb[0] == sizeof(float) && y->nb[1] == (size_t) head_dim * sizeof(float) &&
                            x->nb[0] == sizeof(float) && x->nb[1] == (size_t) head_dim * sizeof(float) &&
                            z_src->nb[0] == sizeof(float) && z_src->nb[1] == (size_t) head_dim * sizeof(float) &&
                            ssm_d->ne[0] == 1 && ssm_d->ne[1] == n_head && ssm_d->ne[2] == 1 && ssm_d->ne[3] == 1 &&
                            ggml_is_contiguous(ssm_norm) && ggml_nelements(ssm_norm) == D &&
                            ssm_norm->ne[0] == group_size && ssm_norm->ne[1] == n_group &&
                            ggml_is_contiguous(mul_norm) && ggml_nelements(mul_norm) == D * n_seq_tokens * n_seqs;
                    if (shape_ok) {
                        enum ggml_op ops[24];
                        int outs[24];
                        int n_outs = 0;
                        for (int k = 0; k < count; ++k) {
                            ops[k] = cgraph->nodes[i + k]->op;
                            if (i + k == i5 || ggml_cuda_is_view_or_noop(cgraph->nodes[i + k])) {
                                outs[n_outs++] = i + k;
                            }
                        }
                        const auto ov_m2 = [](const ggml_tensor * a, const ggml_tensor * b) {
                            const char * pa = (const char *) a->data, * pb = (const char *) b->data;
                            return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
                        };
                        const bool mem_ok = !ov_m2(mul_norm, y) && !ov_m2(mul_norm, x) && !ov_m2(mul_norm, z_src) &&
                                            !ov_m2(mul_norm, ssm_d) && !ov_m2(mul_norm, ssm_norm);
                        if (mem_ok && ggml_can_fuse_subgraph(cgraph, i, count, ops, outs, n_outs)) {
                            float eps = 0.0f;
                            memcpy(&eps, rms->op_params, sizeof(float));
                            const ggml_tensor * img_mm = nullptr;
                            const ggml_cuda_img img = ggml_cuda_f16_image_target(*cuda_ctx, cgraph, i4, mul_norm, &img_mm, false);
                            void * q8_out = nullptr;
                            if (img.p == nullptr && (D % QK8_1) == 0 && i5 + 1 < cgraph->n_nodes) {
                                const ggml_tensor * rsh = cgraph->nodes[i5 + 1];
                                if (rsh->op == GGML_OP_RESHAPE && rsh->view_src == mul_norm && rsh->view_offs == 0 &&
                                        rsh->ne[0] == D && rsh->ne[1] == n_seq_tokens * n_seqs) {
                                    q8_out = ggml_cuda_q8_1_produce_out(*cuda_ctx, cgraph, i5 + 1);
                                }
                            }
                            static bool logged_m2_post = false;
                            if (!logged_m2_post) {
                                logged_m2_post = true;
                                GGML_LOG_INFO("[valinor] mamba2_post_ssm_norm active: D=%lld G=%lld T=%lld S=%lld q8=%d img=%d\n",
                                        (long long) D, (long long) n_group, (long long) n_seq_tokens, (long long) n_seqs,
                                        q8_out != nullptr ? 1 : 0, img.p != nullptr ? 1 : 0);
                            }
                            ggml_cuda_op_mamba2_post_ssm_norm(*cuda_ctx, y, x, ssm_d, z_src, ssm_norm, mul_norm,
                                    eps, head_dim, n_head, n_group, n_seq_tokens, n_seqs, q8_out, img);
                            if (img.p) {
                                ggml_cuda_f16_image_written(*cuda_ctx, img_mm, img);
                            }
                            return i5 - i;
                        }
                    }
                }
            }
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * clamp   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                if (args.prob_bias) {
                    bias = cgraph->nodes[i_probs + 2]->src[1];
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                            GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 4;
                } else {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 3;
                }
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(),
                               { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                    clamp = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    // the ids read next by a MoE block whose weights are in host memory (a hosted block): its entry
                    // kernel computes the top-k, a kernel less
                    bool hosted_reader = false;
                    for (int k = i + (int) ops.size(); k < cgraph->n_nodes; k++) {
                        const ggml_tensor * n = cgraph->nodes[k];
                        if (n->op == GGML_OP_MUL_MAT_ID && n->src[2] == ids) {
                            hosted_reader = n->src[0]->buffer && !ggml_backend_buft_is_cuda(n->src[0]->buffer->buft);
                            break;
                        }
                    }
                    if (!(hosted_reader && ggml_cuda_topk_moe_defer(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args))) {
                        ggml_cuda_router_flush(*cuda_ctx);
                        ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                        // WP 4.3 (LLAMA_NEMOCHONK_PREFILL_HOIST=1): start non-blocking async D2H of
                        // hoisted prefill routing ids (and hoisted latent_down activation when CPU split is on)
                        // on a dedicated SDMA D2H stream before GDP/MQA mixer runs.
                        if (ids->ne[1] > 64) {
                            const ggml_tensor * latent_opt = nullptr;
                            const ggml_tensor * shortcut = logits ? logits->src[1] : nullptr;
                            if (shortcut) {
                                for (int k = i - 1; k >= 0 && k >= i - 6; --k) {
                                    const ggml_tensor * cand = cgraph->nodes[k];
                                    if (cand && cand->op == GGML_OP_MUL_MAT && cand->src[1] == shortcut &&
                                            cand->type == GGML_TYPE_F32 && cand->ne[1] == ids->ne[1] &&
                                            cand->ne[0] < shortcut->ne[0]) {
                                        latent_opt = cand;
                                        break;
                                    }
                                }
                            }
                            ggml_cuda_nemochonk_prefill_hoist_notify(*cuda_ctx, ids, latent_opt);
                        }
                    }
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_mul_mat_scale = [](const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        const bool scale_lhs_mm = scale_node->src[0] == mm_node;
        const bool scale_rhs_mm = scale_node->src[1] == mm_node;
        if (!scale_lhs_mm && !scale_rhs_mm) {
            return nullptr;
        }

        const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_mul_mat_id_scale = [](const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
            const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
            return nullptr;
        }
        if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
                (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
            return nullptr;
        }

        const ggml_tensor * scale = reshape->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional scale/bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (op == GGML_OP_MUL_MAT) {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 1;
                const int gate_bias_idx  = with_bias ? i + 2 : -1;
                const int up_idx         = with_bias ? i + 3 : i + 2;
                const int up_scale_idx   = up_idx + 1;
                const int up_bias_idx    = with_bias ? up_idx + 2 : -1;
                const int glu_idx        = with_bias ? up_idx + 3 : up_idx + 2;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[7];
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                    ops[3] = op;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                    ops[6] = GGML_OP_GLU;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = op;
                    ops[3] = GGML_OP_MUL;
                    ops[4] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 7 : 5;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_scale(gate_scale_n, gate_n);
                const ggml_tensor * up_scale   = get_mul_mat_scale(up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!ggml_are_same_shape(gate_out_n->src[0], gate_out_n->src[1]) ||
                        !ggml_are_same_shape(up_out_n->src[0], up_out_n->src[1]))) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (!with_bias && !ids && gate_n->src[1] == src1 &&
                        ggml_cuda_quant_wmma_glu_applies(ggml_cuda_info().devices[cuda_ctx->device].cc, cuda_ctx->device,
                            gate_n->src[0], src0, src1, glu)) {
                    ggml_cuda_quant_wmma_glu_f32(*cuda_ctx, gate_n->src[0], src0, src1, cgraph->nodes[glu_idx], gate_scale, up_scale);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        } else {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 4;
                const int gate_bias_idx  = with_bias ? i + 5 : -1;
                const int up_idx         = with_bias ? i + 6 : i + 5;
                const int up_scale_idx   = up_idx + 4;
                const int up_bias_idx    = with_bias ? up_idx + 5 : -1;
                const int glu_idx        = with_bias ? up_idx + 6 : up_idx + 5;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[13];
                if (with_bias) {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = bias_op;
                    ops[6]  = op;
                    ops[7]  = GGML_OP_RESHAPE;
                    ops[8]  = GGML_OP_REPEAT;
                    ops[9]  = GGML_OP_GET_ROWS;
                    ops[10] = GGML_OP_MUL;
                    ops[11] = bias_op;
                    ops[12] = GGML_OP_GLU;
                } else {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = op;
                    ops[6]  = GGML_OP_RESHAPE;
                    ops[7]  = GGML_OP_REPEAT;
                    ops[8]  = GGML_OP_GET_ROWS;
                    ops[9]  = GGML_OP_MUL;
                    ops[10] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 13 : 11;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_id_scale(cgraph->nodes[gate_idx + 1], cgraph->nodes[gate_idx + 2],
                        cgraph->nodes[gate_idx + 3], gate_scale_n, gate_n);
                const ggml_tensor * up_scale = get_mul_mat_id_scale(cgraph->nodes[up_idx + 1], cgraph->nodes[up_idx + 2],
                        cgraph->nodes[up_idx + 3], up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (!with_bias && !ids && gate_n->src[1] == src1 &&
                        ggml_cuda_quant_wmma_glu_applies(ggml_cuda_info().devices[cuda_ctx->device].cc, cuda_ctx->device,
                            gate_n->src[0], src0, src1, glu)) {
                    ggml_cuda_quant_wmma_glu_f32(*cuda_ctx, gate_n->src[0], src0, src1, cgraph->nodes[glu_idx], gate_scale, up_scale);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        }

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (!ids && op == GGML_OP_MUL_MAT && gate->src[1] == src1 &&
                    ggml_cuda_q4k_planar_glu_applies(ggml_cuda_info().devices[cuda_ctx->device].cc, gate->src[0], src0, src1, glu)) {
                ggml_cuda_q4k_planar_glu_f32(*cuda_ctx, gate->src[0], src0, src1, glu);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (!ids && op == GGML_OP_MUL_MAT && gate->src[1] == src1 &&
                    ggml_cuda_quant_wmma_glu_applies(ggml_cuda_info().devices[cuda_ctx->device].cc, cuda_ctx->device,
                        gate->src[0], src0, src1, glu)) {
                ggml_cuda_quant_wmma_glu_f32(*cuda_ctx, gate->src[0], src0, src1, glu);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);
                // the q8_1 of the GLU for the product that reads it, written by the kernel (a dense FFN of a few
                // tokens: the shared expert's down); GGML_CUDA_FFN_Q8=0: quantized by that product
                static const bool ffn_q8 = !getenv("GGML_CUDA_FFN_Q8") || atoi(getenv("GGML_CUDA_FFN_Q8")) != 0;
                if (ffn_q8 && !ids && glu->ne[0] % QK8_1 == 0 && glu->ne[1] <= 8 && ggml_nrows(glu) == glu->ne[1]) {
                    fusion_data.q8_dst = ggml_cuda_q8_1_produce_out(*cuda_ctx, cgraph, i + 2);
                    fusion_data.q8_stride = (uint32_t) (GGML_PAD(glu->ne[0], MATRIX_ROW_PADDING) / QK8_1);
                    fusion_data.q8_count = cuda_ctx->q8_1_out.count;
                }

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // mul_mat + scale + optional bias
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        for (const bool with_bias : { false, true }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            const ggml_tensor * ids  = mm_node->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;

            if (!with_bias && op == GGML_OP_MUL_MAT && !ids && ggml_cuda_quant_wmma_enabled()) {
                const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                if (ggml_cuda_quant_wmma_decode_applies(cc, cuda_ctx->device, src0, src1, out_node)) {
                    ggml_cuda_quant_wmma_decode_f32(*cuda_ctx, src0, src1, out_node, scale);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
                if (ggml_cuda_quant_wmma_prefill_applies(cc, cuda_ctx->device, src0, src1, out_node)) {
                    ggml_cuda_quant_wmma_prefill_f16(cuda_ctx->stream(), src0, src1, out_node, scale);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (!with_bias && src0->type == GGML_TYPE_NVFP4 && src1->type == GGML_TYPE_F32 && mm_node->type == GGML_TYPE_F32 &&
                    !ggml_cuda_quant_wmma_planar_lookup(cuda_ctx->device, src0->data, nullptr)) {
                const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                const bool is_id = op == GGML_OP_MUL_MAT_ID;
                const int64_t ncols = is_id ? src1->ne[2] : src1->ne[1];
                const bool use_mmvq = is_id ? ncols <= ggml_cuda_mmid_mmvq_max(src0->type, cc) :
                                            ggml_cuda_should_use_mmvq(src0->type, cc, ncols);
                const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                               ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                               src0->view_src;
                if (!use_mmvq && !bad_padding_clear &&
                        ggml_cuda_should_use_mmq(src0->type, cc, ncols, /*n_experts =*/ is_id ? src0->ne[2] : 0)) {
                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, out_node, scale, mm_node);
                    return n_ops - 1;
                }
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // gated norm: rms_norm(x) * w * sigmoid(gate), w one vector
    if (node->op == GGML_OP_RMS_NORM && i + 3 < cgraph->n_nodes) {
        int idx[3];
        if (ggml_cuda_norm_gate_match(cgraph, i, idx)) {
            const ggml_tensor * mul_w = cgraph->nodes[idx[0]];
            const ggml_tensor * sig   = cgraph->nodes[idx[1]];
            ggml_tensor *       out   = cgraph->nodes[idx[2]];
            const ggml_tensor * x     = node->src[0];
            const ggml_tensor * w     = mul_w->src[0] == node ? mul_w->src[1] : mul_w->src[0];
            const ggml_tensor * gate  = sig->src[0];
            const int out_idx = idx[2];
            const int count = idx[2] - i + 1;
            // a row of x and of gate is read before it is written: out may alias either exactly, not w
            const auto aliasing_ok = [&]() {
                const char * lo = (const char *) out->data, * hi = lo + ggml_nbytes(out);
                const ggml_tensor * ins[3] = { x, gate, w };
                for (int j = 0; j < 3; j++) {
                    const char * il = (const char *) ins[j]->data, * ih = il + ggml_nbytes(ins[j]);
                    const bool exact = j < 2 && il == lo && ih == hi && ggml_is_contiguous(ins[j]);
                    if (!exact && il < hi && lo < ih) {
                        return false;
                    }
                }
                return true;
            };
            // its x the FP16 output of the GDN before it (ggml_cuda_gdn_out16_plan, which checked all of this): FP16 out,
            // read by the product right after it
            if (cuda_ctx->gdn_o16_done != nullptr && x->view_src == cuda_ctx->gdn_o16_done) {
                cuda_ctx->gdn_o16_done = nullptr;
                GGML_ASSERT(aliasing_ok());
                const ggml_tensor * mm = nullptr;
                for (int j = out_idx + 1; j < cgraph->n_nodes && !mm; j++) {
                    if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                        mm = cgraph->nodes[j];
                    }
                }
                GGML_ASSERT(mm && mm->op == GGML_OP_MUL_MAT && ggml_cuda_view_root(mm->src[1]) == out);
                ggml_cuda_op_rms_norm_mul_sigmoid_gate_h16(*cuda_ctx, node, w, gate, out);
                static bool said = false;
                if (!said) {
                    said = true;
                    GGML_LOG_INFO("%s: gated norm in FP16 between %s and %s\n", __func__, x->view_src->name, mm->name);
                }
                cuda_ctx->x16_mm  = mm;
                cuda_ctx->x16_p   = out->data;
                cuda_ctx->x16_res = ggml_cuda_dense_f16_res();
                return count - 1;
            }
            if (aliasing_ok()) {
                // the q8_1 of the output too when the next product reads it (whole warps per q8_1 block)
                void * q8_1 = x->ne[0] % QK8_1 == 0 ? ggml_cuda_q8_1_produce(*cuda_ctx, cgraph, out_idx) : nullptr;
                const ggml_tensor * img_mm = nullptr;
                // q8_1: whole warps when every lane takes a value of each row (blocks of 128 threads)
                const ggml_cuda_img img = ggml_cuda_f16_image_target(*cuda_ctx, cgraph, i, out, &img_mm, x->ne[0] % 128 == 0);
                // GGML_CUDA_NORM_GATE_SKIP_DST=1: out's FP32 values unwritten when the image's product is its only reader
                // (ggml_cuda_only_image_reader); never under GGML_CUDA_F16_IMAGE_CHECK, which compares the image with them
                static const bool skip_on = getenv("GGML_CUDA_NORM_GATE_SKIP_DST") && atoi(getenv("GGML_CUDA_NORM_GATE_SKIP_DST")) != 0 &&
                                            !getenv("GGML_CUDA_F16_IMAGE_CHECK");
                const bool dst_unused = skip_on && img.p && q8_1 == nullptr && ggml_cuda_only_image_reader(cgraph, out_idx, out, img_mm);
                static bool skip_said = false;
                if (dst_unused && !skip_said) {
                    skip_said = true;
                    GGML_LOG_INFO("%s: a prompt batch's gated norm writes only the image of %s for %s\n", __func__, out->name, img_mm->name);
                }
                ggml_cuda_op_rms_norm_mul_sigmoid_gate(*cuda_ctx, node, w, gate, out, q8_1, img, dst_unused);
                if (img.p) {
                    ggml_cuda_f16_image_written(*cuda_ctx, img_mm, img);
                }
                return count - 1;
            }
        }
        GGML_ASSERT(!(cuda_ctx->gdn_o16_done && ggml_cuda_view_root(node->src[0]) == cuda_ctx->gdn_o16_done) &&
                    "a GDN's FP16 output read by a norm that does not know it");
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        // the rotation of the rope's rows that follows and the SET_ROWS of these rows into a Q8_0 tensor: computed by the
        // same kernel (ggml_cuda_norm_rope_match; qwen4exp's Q and K before attention)
        ggml_tensor * rope = cgraph->nodes[i + 2];
        ggml_cuda_norm_rope_nodes m;
        ggml_cuda_norm_rope_match(cgraph, i, m);
        // a row of x is read whole (norm) before the row of the output is written; rows of x are views of the
        // projection, other rows of the output may be written meanwhile: no overlap at all
        const ggml_tensor * x = node->src[0];
        const auto overlaps_x = [x](const ggml_tensor * t) {
            const char * xl = (const char *) x->data, * xh = xl + ggml_nbytes(x);
            const char * ol = (const char *) t->data, * oh = ol + ggml_nbytes(t);
            return xl < oh && ol < xh;
        };
        if (m.sr && !overlaps_x(m.sr) && ggml_can_fuse_subgraph_ext(cgraph, m.nodes, m.nq, m.ops, &m.kq, 1)) {
            ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], rope, m.sr, m.fwht);
            return m.kq - i;
        }
        // (an output the plan left unallocated, GGML_TENSOR_FLAG_ELIDED, written after all: device memory of its own)
        if (m.fwht && ggml_can_fuse_subgraph_ext(cgraph, m.nodes, m.n, m.ops, &m.nodes[m.n - 1], 1) && !overlaps_x(m.fwht)) {
            if (m.fwht->flags & GGML_TENSOR_FLAG_ELIDED) {
                ggml_cuda_elided_rescue(cuda_ctx, cgraph, m.nodes[m.n - 1]);
            }
            ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], rope, nullptr, m.fwht);
            return m.nodes[m.n - 1] - i;
        }
        if (rope->flags & GGML_TENSOR_FLAG_ELIDED) {
            ggml_cuda_elided_rescue(cuda_ctx, cgraph, i + 2);
        }
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    // rms_norm(x) * w and its product by a Q8_0 matrix of 4 or 8 rows (qwen4exp's hc inject) in a prompt batch: one kernel
    // (ggml_cuda_op_rms_norm_mul_inject), not a cuBLAS or MMQ launch over the whole activation for 4 outputs (4090,
    // 131k: 249 us per launch, 0.31 s). GGML_CUDA_NORM_INJECT=0: the product apart
    static const bool norm_inject = !getenv("GGML_CUDA_NORM_INJECT") || atoi(getenv("GGML_CUDA_NORM_INJECT")) != 0;
    // the gate of a hyper-connection read and its mix in one kernel (ggml_cuda_hc_upmix_match);
    // GGML_CUDA_HC_UPMIX_LOG=1 counts the blocks taken, those whose normalized streams were not written, and those left to the two kernels
    if (node->op == GGML_OP_MUL_MAT) {
        static const bool say = getenv("GGML_CUDA_HC_UPMIX_LOG") != nullptr;
        static int64_t n_taken = 0, n_f16 = 0, n_left = 0;
        const int k = ggml_cuda_hc_upmix_match(cuda_ctx, cgraph, i);
        int kp = i + 1;
        while (kp < cgraph->n_nodes && kp < i + 4 && ggml_cuda_is_view_or_noop(cgraph->nodes[kp])) {
            kp++;
        }
        const bool is_gate = kp < cgraph->n_nodes && cgraph->nodes[kp]->op == GGML_OP_DSV4_HC_PRE && cgraph->nodes[kp]->src[1] &&
            cgraph->nodes[kp]->src[1]->view_src == node;
        if (k >= 0) {
            ggml_tensor * pre = cgraph->nodes[k];
            const bool lazy = g_hc_lazy.xn != nullptr && pre->src[0]->data == g_hc_lazy.xn;
            ggml_cuda_hc_upmix(*cuda_ctx, node, pre, lazy ? g_hc_lazy.res : nullptr, lazy ? g_hc_lazy.w : nullptr,
                    lazy && g_hc_res16.count(g_hc_lazy.res->data) > 0);
            g_hc_lazy.xn = nullptr;
            n_taken++;
            n_f16 += lazy;
        } else if (is_gate) {
            // the producer left the streams unwritten only after the same test said the kernel takes this mix
            GGML_ASSERT((g_hc_lazy.xn == nullptr || cgraph->nodes[kp]->src[0]->data != g_hc_lazy.xn) && "unwritten streams of a mix the one kernel does not take");
            n_left += cgraph->nodes[kp]->src[0]->ne[2] >= 256;
        }
        if (say && k >= 0 && n_taken % 96 == 0) {
            GGML_LOG_INFO("%s: hc gate + mix in one kernel: %lld blocks taken (%lld with unwritten streams), %lld left\n", __func__,
                    (long long) n_taken, (long long) n_f16, (long long) n_left);
        }
        if (k >= 0) {
            return k - i;
        }
    }

    if (norm_inject && node->op == GGML_OP_RMS_NORM && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL) {
        int k = i + 2;
        while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
            k++;
        }
        ggml_tensor * mul = cgraph->nodes[i + 1];
        ggml_tensor * mm  = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
        if (mm && mm->op == GGML_OP_MUL_MAT && mm->ne[1] > 8 && (mul->src[0] == node || mul->src[1] == node) &&
                ggml_get_op_params_i32(mm, 3) == GGML_PREC_DEFAULT &&
                ggml_cuda_rms_norm_mul_inject_supported(node, mul, mm)) {
            const int nodes[3] = { i, i + 1, k };
            const enum ggml_op ops[3] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT };
            const int outputs[2] = { i + 1, k };
            const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
                const char * a0 = (const char *) a->data, * a1 = a0 + ggml_cuda_nbytes_own(a);
                const char * b0 = (const char *) b->data, * b1 = b0 + ggml_cuda_nbytes_own(b);
                return a0 < b1 && b0 < a1;
            };
            if (ggml_can_fuse_subgraph_ext(cgraph, nodes, 3, ops, outputs, 2) && !overlaps(mm, node->src[0]) &&
                    !overlaps(mm, mul) && !overlaps(mul, node->src[0])) {
                const ggml_tensor * img_mm = nullptr;
                bool img_small = false;
                ggml_cuda_img img = ggml_cuda_f16_image_target(*cuda_ctx, cgraph, i, mul, &img_mm, node->src[0]->ne[0] % 128 == 0, &img_small);
                bool lazy = ggml_cuda_hc_xn_lazy_ok(cuda_ctx, cgraph, i + 2, mul, k, img, img_mm) && node->src[0]->ne[1] == 4;
                const bool down16 = lazy && ggml_cuda_hc_down16(cuda_ctx, cgraph, i + 2, mul, k, &img);
                if (!down16 && (img_small || ggml_cuda_hc_down_repacked(cgraph, i + 2, mul, k))) {
                    img  = {};      // no room for the q8_1 image, or no reader of it: the streams in F32
                    lazy = false;
                }
                if ((mul->flags & GGML_TENSOR_FLAG_HALF) && !lazy) {
                    ggml_cuda_elided_rescue(cuda_ctx, cgraph, i + 1);   // reserved at half, written as F32 after all
                }
                if (down16) {
                    const ggml_tensor * x = node->src[0];
                    ggml_cuda_hc_down_res(cuda_ctx, &img, mul, x->data, false, x->nb[1] == (size_t) x->ne[0]*sizeof(float), x->nb[2],
                            mul->src[0] == node ? mul->src[1] : mul->src[0]);
                }
                ggml_cuda_op_rms_norm_mul_inject(*cuda_ctx, node, mul, mm, img, nullptr, nullptr, lazy);
                ggml_cuda_hc_xn_count(mul, lazy);
                g_hc_lazy.xn = lazy ? mul->data : nullptr;
                g_hc_lazy.res = node->src[0];
                g_hc_lazy.w = mul->src[0] == node ? mul->src[1] : mul->src[0];
                if (img.p && !down16) {
                    ggml_cuda_f16_image_written(*cuda_ctx, img_mm, img);
                }
                return k - i;
            }
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        const ggml_tensor * img_mm = nullptr;
        // q8_1: rms_norm_f32's float4 path, rows of 128 values (its dispatch checks it)
        const ggml_tensor * nx  = node->src[0];
        const ggml_tensor * nm  = cgraph->nodes[i + 1];
        const ggml_tensor * nw  = nm->src[0] == node ? nm->src[1] : nm->src[0];
        const bool          nq8 = nx->ne[0] % 128 == 0 && nx->ne[0] <= 16384 && ggml_cuda_is_aligned(nx, 16) &&
            ggml_cuda_is_aligned(nw, 16) && ggml_cuda_is_aligned(nm, 16) && nw->ne[0] == nx->ne[0];
        const ggml_cuda_img img = ggml_cuda_f16_image_target(*cuda_ctx, cgraph, i, nm, &img_mm, nq8);
        if ((nm->flags & GGML_TENSOR_FLAG_HALF) && getenv("GGML_CUDA_HC_HALF_TRACE")) {
            int k = i + 2;
            while (k < cgraph->n_nodes && (ggml_cuda_is_view_or_noop(cgraph->nodes[k]) ||
                    (cgraph->nodes[k]->op == GGML_OP_GET_ROWS && cuda_ctx->gdn_gathers.count(cgraph->nodes[k]) > 0))) {
                k++;
            }
            const ggml_tensor * mm = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
            const int nodes[3] = { i, i + 1, k };
            const enum ggml_op ops[3] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT };
            const int outputs[2] = { i + 1, k };
            const auto ov = [](const ggml_tensor * a, const ggml_tensor * b) {
                const char * a0 = (const char *) a->data, * a1 = a0 + ggml_cuda_nbytes_own(a);
                const char * b0 = (const char *) b->data, * b1 = b0 + ggml_cuda_nbytes_own(b);
                return a0 < b1 && b0 < a1;
            };
            fprintf(stderr, "HALF_TRACE rms_norm_fused path %s T %ld: mm %s ne1 %ld prec %d supported %d fuse %d ov(mm,x) %d ov(mm,mul) %d ov(mul,x) %d norm_inject_next %s\n",
                    nm->name, (long) nm->ne[2], mm ? ggml_op_name(mm->op) : "-", mm ? (long) mm->ne[1] : -1L, mm ? ggml_get_op_params_i32(mm, 3) : -1,
                    mm && mm->op == GGML_OP_MUL_MAT ? (int) ggml_cuda_rms_norm_mul_inject_supported(node, nm, mm) : -1,
                    mm ? (int) ggml_can_fuse_subgraph_ext(cgraph, nodes, 3, ops, outputs, 2) : -1,
                    mm ? (int) ov(mm, node->src[0]) : -1, mm ? (int) ov(mm, nm) : -1, (int) ov(nm, node->src[0]), cgraph->nodes[i + 2]->name);
        }
        if (nm->flags & (GGML_TENSOR_FLAG_HALF | GGML_TENSOR_FLAG_ELIDED)) {
            ggml_cuda_elided_rescue(cuda_ctx, cgraph, i + 1);
        }
        void * q8_out = (img.p == nullptr && nx->ne[0] % QK8_1 == 0 && nx->ne[2] == 1 &&
                         nx->ne[3] == 1 && nw->ne[0] == nx->ne[0] && nw->ne[1] == 1 &&
                         nw->ne[2] == 1 && nw->ne[3] == 1 && ggml_is_contiguous(nx) && ggml_is_contiguous(nm))
                        ? ggml_cuda_q8_1_produce_out(*cuda_ctx, cgraph, i + 1) : nullptr;
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1], img, q8_out);
        if (img.p) {
            ggml_cuda_f16_image_written(*cuda_ctx, img_mm, img);
        }
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    // hc_combine, then the next half's grouped norm of its result (qwen4exp's prompt batches; the small ones fuse the
    // norm into their own hc kernels): the gated hc_post, RMS_NORM and the MUL by the norm weights in one kernel
    // With the next half's inject product right after (MUL_MAT [n_embd*hc] -> 4 by Q8_0 weights, views in between) the
    // kernel of RMS_NORM + MUL + MUL_MAT (ggml_cuda_op_rms_norm_mul_inject) computes the hc_post too; both write the
    // normalized streams' image for the products after them (ggml_cuda_f16_image_target, the scratch of the RMS_NORM node)
    if (node->op == GGML_OP_SCALE && i + 5 < cgraph->n_nodes && ggml_cuda_hc_post_norm_fusable(cgraph, i)) {
        ggml_tensor * post = cgraph->nodes[i + 3];
        ggml_tensor * rms  = cgraph->nodes[i + 4];
        ggml_tensor * mul  = cgraph->nodes[i + 5];
        const bool    q8   = rms->src[0]->ne[0] % 128 == 0;
        int k = i + 6;
        while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
            k++;
        }
        ggml_tensor * mm = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
        static const bool norm_inject = !getenv("GGML_CUDA_NORM_INJECT") || atoi(getenv("GGML_CUDA_NORM_INJECT")) != 0;
        if (norm_inject && mm && mm->op == GGML_OP_MUL_MAT && mm->ne[1] > 8 && mm->src[0]->ne[1] == 4 &&
                ggml_get_op_params_i32(mm, 3) == GGML_PREC_DEFAULT && ggml_cuda_rms_norm_mul_inject_supported(rms, mul, mm)) {
            const ggml_tensor * residual = post->src[1];
            const ggml_tensor * bo       = post->src[0];
            const ggml_tensor * raw      = node->src[0];
            const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
                const char * a0 = (const char *) a->data, * a1 = a0 + ggml_cuda_nbytes_own(a);
                const char * b0 = (const char *) b->data, * b1 = b0 + ggml_cuda_nbytes_own(b);
                return a0 < b1 && b0 < a1;
            };
            const int nodes[7] = { i, i + 1, i + 2, i + 3, i + 4, i + 5, k };
            const enum ggml_op ops[7] = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM,
                                          GGML_OP_MUL, GGML_OP_MUL_MAT };
            const int outputs[3] = { i + 3, i + 5, k };
            // the inject's 4 values per token may not take the block output's memory (freed by hc_post, often given to
            // them by ggml-alloc: 37 of 186 boundaries at 19k): a block writes them while others still read bo, so the
            // product runs apart then, from the image (the values of a product in F16 instead of F32, as before e917e6e53)
            // (ggml_backend_cuda_graph_optimize keeps the block output, the residual and the raw gate alive until mm)
            if (residual->type == GGML_TYPE_F32 && residual->nb[0] == sizeof(float) && ggml_cuda_is_aligned(residual, 16) &&
                    residual->nb[1] % 16 == 0 && residual->nb[2] % 16 == 0 && ggml_are_same_shape(residual, post) &&
                    ggml_can_fuse_subgraph_ext(cgraph, nodes, 7, ops, outputs, 3) &&
                    !overlaps(mm, residual) && !overlaps(mm, bo) && !overlaps(mm, raw) && !overlaps(mm, mul) && !overlaps(mm, post)) {
                const ggml_tensor * img_mm = nullptr;
                bool img_small = false;
                const ggml_tensor * img_scratch = cgraph->nodes[i + 4]->src[GGML_SCHED_SCRATCH_SRC];
                ggml_cuda_img img = ggml_cuda_f16_image_target(*cuda_ctx, cgraph, i + 4, mul, &img_mm, q8, &img_small);
                img = ggml_cuda_f16_image_if_free(cgraph, i, k, img, mul, img_small && img_scratch ? ggml_nbytes(img_scratch) : SIZE_MAX);
                // GGML_CUDA_HC_HALF_FORCE_RESCUE=N (test): the Nth producer site writes its streams in full after all
                static const long force_n = getenv("GGML_CUDA_HC_HALF_FORCE_RESCUE") ? atol(getenv("GGML_CUDA_HC_HALF_FORCE_RESCUE")) : -1;
                static long site_n = 0;
                const bool forced = force_n >= 0 && post->ne[2] > 256 && site_n++ == force_n;
                bool lazy = !forced && ggml_cuda_hc_xn_lazy_ok(cuda_ctx, cgraph, i + 6, mul, k, img, img_mm) && post->ne[1] == 4;
                const bool down16 = lazy && ggml_cuda_hc_down16(cuda_ctx, cgraph, i + 6, mul, k, &img);
                if (!down16 && (img_small || ggml_cuda_hc_down_repacked(cgraph, i + 6, mul, k))) {
                    img  = {};      // no room for the q8_1 image, or no reader of it: the streams in F32
                    lazy = false;
                }
                // the residual as the previous producer wrote it; the combined streams FP16 when their readers are known
                const bool x16   = g_hc_res16.erase(residual->data) > 0;
                const bool dst16 = lazy && ggml_cuda_hc_res16_ok(cgraph, post, k);
                if (getenv("GGML_CUDA_HC_HALF_TRACE") && (((post->flags & GGML_TENSOR_FLAG_HALF) && !dst16) || ((mul->flags & GGML_TENSOR_FLAG_HALF) && !lazy))) {
                    fprintf(stderr, "HALF_TRACE producer %s: lazy %d down16 %d dst16 %d img %p kind %d post half %d mul half %d\n", post->name, lazy, down16, dst16,
                            (void *) img.p, img.kind, (post->flags & GGML_TENSOR_FLAG_HALF) != 0, (mul->flags & GGML_TENSOR_FLAG_HALF) != 0);
                }
                if ((post->flags & GGML_TENSOR_FLAG_HALF) && !dst16) {
                    ggml_cuda_elided_rescue(cuda_ctx, cgraph, i + 3);   // reserved at half, written as F32 after all
                }
                if ((mul->flags & GGML_TENSOR_FLAG_HALF) && !lazy) {
                    ggml_cuda_elided_rescue(cuda_ctx, cgraph, i + 5);
                }
                if (down16) {
                    // the combined streams as the kernel writes them: contiguous, FP16 or F32
                    ggml_cuda_hc_down_res(cuda_ctx, &img, mul, post->data, dst16, true,
                            (size_t) post->ne[0]*post->ne[1]*(dst16 ? sizeof(half) : sizeof(float)), mul->src[0] == rms ? mul->src[1] : mul->src[0]);
                }
                ggml_cuda_op_rms_norm_mul_inject(*cuda_ctx, rms, mul, mm, img, node, cgraph->nodes[i + 2], lazy, x16, dst16);
                if (dst16) {
                    g_hc_res16.insert(post->data);
                }
                {
                    static const bool say = getenv("GGML_CUDA_HC_UPMIX_LOG") != nullptr;
                    static int64_t n_w = 0, n_w16 = 0, n_r16 = 0;
                    n_w++; n_w16 += dst16; n_r16 += x16;
                    if (say && n_w % 96 == 0) {
                        GGML_LOG_INFO("%s: hc streams: %lld writes, %lld as FP16, %lld read as FP16\n", __func__, (long long) n_w,
                                (long long) n_w16, (long long) n_r16);
                    }
                }
                ggml_cuda_hc_xn_count(mul, lazy);
                g_hc_lazy.xn = lazy ? mul->data : nullptr;
                g_hc_lazy.res = post;   // the combined streams, which the kernel writes
                g_hc_lazy.w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
                if (img.p && !down16) {
                    ggml_cuda_f16_image_written(*cuda_ctx, img_mm, img);
                }
                return k - i;
            }
        }
        // a residual written as FP16 is read by the kernel above only (ggml_cuda_hc_res16_ok made the same test)
        GGML_ASSERT(g_hc_res16.count(post->src[1]->data) == 0 && "an FP16 residual the producer kernel does not take");
        if (getenv("GGML_CUDA_HC_HALF_TRACE") && ((post->flags | mul->flags) & GGML_TENSOR_FLAG_HALF)) {
            fprintf(stderr, "HALF_TRACE post_norm path %s (the producer kernel did not take it)\n", post->name);
        }
        if (post->flags & GGML_TENSOR_FLAG_HALF) {
            ggml_cuda_elided_rescue(cuda_ctx, cgraph, i + 3);
        }
        if (mul->flags & GGML_TENSOR_FLAG_HALF) {
            ggml_cuda_elided_rescue(cuda_ctx, cgraph, i + 5);
        }
        const ggml_tensor * img_mm = nullptr;
        const ggml_cuda_img img = ggml_cuda_f16_image_if_free(cgraph, i, i + 5,
                ggml_cuda_f16_image_target(*cuda_ctx, cgraph, i + 4, mul, &img_mm, q8), mul);
        ggml_cuda_op_dsv4_hc_post_norm(*cuda_ctx, post, node, cgraph->nodes[i + 2], rms, mul, img);
        if (img.p) {
            ggml_cuda_f16_image_written(*cuda_ctx, img_mm, img);
        }
        return 5;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        if (cgraph->nodes[i + 3]->flags & GGML_TENSOR_FLAG_HALF) {
            ggml_cuda_elided_rescue(cuda_ctx, cgraph, i + 3);
        }
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_match_softcap_relu_sqr(cgraph, i)) {
        ggml_tensor * sq_out = cgraph->nodes[i + 4];
        if (sq_out->flags & GGML_TENSOR_FLAG_ELIDED) {
            ggml_cuda_elided_rescue(cuda_ctx, cgraph, i + 4);
        }
        void * q8_dst = (sq_out->ne[0] % MATRIX_ROW_PADDING == 0 && (ggml_nelements(sq_out) & 31) == 0 &&
                         ((uintptr_t) node->src[0]->data & 15) == 0 && ((uintptr_t) sq_out->data & 15) == 0)
                        ? ggml_cuda_q8_1_produce(*cuda_ctx, cgraph, i + 4) : nullptr;
        ggml_cuda_op_softcap_relu_sqr(*cuda_ctx, sq_out, node, cgraph->nodes[i + 2], q8_dst);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_tensor * sc_out = cgraph->nodes[i + 2];
        if (sc_out->flags & GGML_TENSOR_FLAG_ELIDED) {
            ggml_cuda_elided_rescue(cuda_ctx, cgraph, i + 2);
        }
        ggml_cuda_op_softcap(*cuda_ctx, sc_out, node);
        return 2;
    }

    if (ggml_cuda_match_wres_read_rms_norm(cgraph, i, /*check_data=*/ true)) {
        static const bool read2_on = !getenv("GGML_CUDA_WRES_READ2") || atoi(getenv("GGML_CUDA_WRES_READ2")) != 0;
        if (read2_on && ggml_cuda_match_wres_read_rms_norm(cgraph, i + 4, /*check_data=*/ true)) {
            const ggml_tensor * mm0  = node;
            const ggml_tensor * mm1  = cgraph->nodes[i + 4];
            ggml_tensor * mul0       = cgraph->nodes[i + 3];
            ggml_tensor * mul1       = cgraph->nodes[i + 7];
            const ggml_tensor * st0  = mm0->src[1];
            const ggml_tensor * st1  = mm1->src[1];
            const ggml_tensor * nw0  = mul0->src[0] == cgraph->nodes[i + 2] ? mul0->src[1] : mul0->src[0];
            const ggml_tensor * nw1  = mul1->src[0] == cgraph->nodes[i + 6] ? mul1->src[1] : mul1->src[0];
            const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
                const char * a0 = (const char *) a->data, * a1 = a0 + ggml_nbytes(a);
                const char * b0 = (const char *) b->data, * b1 = b0 + ggml_nbytes(b);
                return a0 < b1 && b0 < a1;
            };
            if (st0->data == st1->data && mm0->src[0]->ne[0] == 3 && (mul0->ne[0] & 3) == 0 &&
                    mul0->ne[0] == mul1->ne[0] && mul0->ne[1] == mul1->ne[1] &&
                    ((uintptr_t) st0->data  & 15) == 0 && ((uintptr_t) nw0->data  & 15) == 0 &&
                    ((uintptr_t) nw1->data  & 15) == 0 && ((uintptr_t) mul0->data & 15) == 0 &&
                    ((uintptr_t) mul1->data & 15) == 0 && !overlaps(mul0, mul1) &&
                    !overlaps(mul0, mm1->src[0]) && !overlaps(mul0, nw1) &&
                    !overlaps(mul1, mm0->src[0]) && !overlaps(mul1, nw0)) {
                ggml_cuda_op_wres_read2_rms_norm(*cuda_ctx,
                        mm0, cgraph->nodes[i + 2], mul0,
                        mm1, cgraph->nodes[i + 6], mul1);
                return 7;
            }
        }
        ggml_cuda_op_wres_read_rms_norm(*cuda_ctx, node, cgraph->nodes[i + 2], cgraph->nodes[i + 3]);
        return 3;
    }

    {
        ggml_cuda_wres_write_read_match wm;
        if (ggml_cuda_match_wres_write_read(cgraph, i, /*check_data=*/ true, &wm)) {
            ggml_tensor * mm_wu  = cgraph->nodes[wm.w_idx];
            ggml_tensor * mm_mix = cgraph->nodes[wm.w_idx + 1];
            ggml_tensor * add_st = cgraph->nodes[wm.w_idx + 2];
            ggml_tensor * mm0    = cgraph->nodes[wm.r0_idx];
            ggml_tensor * rms0   = cgraph->nodes[wm.r0_idx + 2];
            ggml_tensor * mul0   = cgraph->nodes[wm.r0_idx + 3];
            ggml_tensor * mm1    = wm.r1_idx >= 0 ? cgraph->nodes[wm.r1_idx]     : nullptr;
            ggml_tensor * rms1   = wm.r1_idx >= 0 ? cgraph->nodes[wm.r1_idx + 2] : nullptr;
            ggml_tensor * mul1   = wm.r1_idx >= 0 ? cgraph->nodes[wm.r1_idx + 3] : nullptr;
            const ggml_tensor * u1_p = wm.u1 ? wm.u1 : mm_wu->src[1];
            const ggml_tensor * nw0  = mul0->src[0] == rms0 ? mul0->src[1] : mul0->src[0];
            const ggml_tensor * nw1  = mul1 ? (mul1->src[0] == rms1 ? mul1->src[1] : mul1->src[0]) : nullptr;
            const bool wres_q8_ok = mm_mix->src[0]->ne[0] == 3 && (mul0->ne[0] % MATRIX_ROW_PADDING) == 0 &&
                    mul0->ne[0] <= 3 * 4 * 256 &&
                    ((uintptr_t) mm_mix->src[1]->data & 15) == 0 &&
                    ((uintptr_t) add_st->data & 15) == 0 &&
                    ((uintptr_t) u1_p->data & 15) == 0 &&
                    (!wm.u2 || ((uintptr_t) wm.u2->data & 15) == 0) &&
                    ((uintptr_t) nw0->data & 15) == 0 &&
                    ((uintptr_t) mul0->data & 15) == 0 &&
                    (!mul1 || (((uintptr_t) nw1->data & 15) == 0 && ((uintptr_t) mul1->data & 15) == 0));
            void * q8_0 = nullptr;
            void * q8_1 = nullptr;
            if (wres_q8_ok) {
                if (mul1 != nullptr) {
                    // Dual read (MoE layer): shortcut (mul1) is read first by latent_down -> q8_1_reuse;
                    // cur (mul0) is read after k_moe_hosted_enter (which claims q8_1_reuse for latent) -> q8_1_out!
                    q8_1 = ggml_cuda_q8_1_produce(*cuda_ctx, cgraph, wm.r1_idx + 3);
                    q8_0 = ggml_cuda_q8_1_produce_out(*cuda_ctx, cgraph, wm.r0_idx + 3);
                } else {
                    q8_0 = ggml_cuda_q8_1_produce(*cuda_ctx, cgraph, wm.r0_idx + 3);
                }
            }
            ggml_cuda_op_wres_write_read_rms_norm(*cuda_ctx,
                    mm_wu, mm_mix, add_st, wm.u1, wm.u2,
                    mm0, rms0, mul0, mm1, rms1, mul1, q8_0, q8_1);
            return wm.last_idx - i;
        }
    }

    if (ggml_cuda_match_wres_write(cgraph, i, /*check_data=*/ true)) {
        ggml_cuda_op_wres_write(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    // WP 5.3 (GGML_CUDA_NEMOCHONK_FUSE_ROUTER_LATENT=1 or GGML_CUDA_MOE_FUSE_SHEXP_LAUNCH=1): single-launch fused
    // router (F32/BF16/F16) + latent_down (Q8_0/MXFP4) on the exact same F32 activation vector (decode <= 8 tokens).
    static auto fuse_router_latent_enabled = []() -> bool {
        GGML_DEV_ENV_BOOL(rl_on, "GGML_CUDA_NEMOCHONK_FUSE_ROUTER_LATENT", false);
        return rl_on || ggml_cuda_nemochonk_fuse_shexp_enabled();
    };
    if (fuse_router_latent_enabled() &&
            node->op == GGML_OP_MUL_MAT && node->src[1]->ne[1] <= MMVQ_MAX_BATCH_SIZE) {
        int next_idx = -1;
        for (int k = i + 1; k < cgraph->n_nodes && k <= i + 3; ++k) {
            if (ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                continue;
            }
            if (cgraph->nodes[k]->op == GGML_OP_MUL_MAT) {
                next_idx = k;
            }
            break;
        }
        if (next_idx > i) {
            ggml_tensor * n1 = cgraph->nodes[next_idx];
            const ggml_tensor * x0 = node->src[1];
            const ggml_tensor * x1 = n1->src[1];
            if ((x0 == x1 || (x0->data == x1->data && ggml_are_same_shape(x0, x1) && ggml_are_same_stride(x0, x1))) &&
                    !ggml_cuda_q8_planar_lookup(cuda_ctx->device, node->src[0]->data, nullptr) &&
                    !ggml_cuda_q8_planar_lookup(cuda_ctx->device, n1->src[0]->data, nullptr) &&
                    ggml_cuda_nemochonk_fused_router_latent_supported(node->src[0], node, n1->src[0], n1, x0)) {
                const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
                    const char * a0 = (const char *) a->data, * a1 = a0 + ggml_nbytes(a);
                    const char * b0 = (const char *) b->data, * b1 = b0 + ggml_nbytes(b);
                    return a0 < b1 && b0 < a1;
                };
                if (!overlaps(node, x0) && !overlaps(n1, x0) && !overlaps(node, n1)) {
                    ggml_cuda_nemochonk_fused_router_latent(*cuda_ctx, node->src[0], node, n1->src[0], n1, x0);
                    return next_idx - i;
                }
            }
        }
    }

    // consecutive mmvf products of the same activation by float matrices of one type, width and row stride (qwen4exp's
    // indexer key and query): one launch. A later product is taken only if no other fusion starts at it (its reader is
    // not an operation one takes next).
    if (node->op == GGML_OP_MUL_MAT && node->src[1]->ne[1] <= MMVF_MAX_BATCH_SIZE) {
        // GGML_CUDA_MMVF_MULTI_WIDE=0: groups only of products that each take mmvf (as before 15 Dec.)
        static const bool mmvf_multi_wide = !getenv("GGML_CUDA_MMVF_MULTI_WIDE") || atoi(getenv("GGML_CUDA_MMVF_MULTI_WIDE")) != 0;
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const ggml_tensor * src1 = node->src[1];
        const auto member = [&](const ggml_tensor * mm) {
            const ggml_tensor * w = mm->src[0];
            const ggml_tensor * a = mm->src[1];
            return mm->op == GGML_OP_MUL_MAT && w->type == node->src[0]->type &&
                   (w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) &&
                   w->ne[0] == node->src[0]->ne[0] && w->nb[1] == node->src[0]->nb[1] && w->ne[2] == 1 && w->ne[3] == 1 &&
                   w->nb[0] == ggml_type_size(w->type) && w->buffer && ggml_backend_buft_is_cuda(w->buffer->buft) &&
                   (a == src1 || (a->data == src1->data && ggml_are_same_shape(a, src1) && ggml_are_same_stride(a, src1))) &&
                   a->type == GGML_TYPE_F32 && a->nb[0] == sizeof(float) && a->ne[2] == 1 && a->ne[3] == 1 &&
                   mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm) && !ggml_cuda_op_mul_mat_use_fwht(mm) &&
                   (ggml_cuda_should_use_mmvf(w->type, cc, ggml_cuda_info().devices[cuda_ctx->device].warp_size, w->ne, w->nb, a->ne[1]) ||
                    // up to MMVF_MAX_BATCH_SIZE columns as a group even where one product alone would take mmf (RDNA3, BF16:
                    // from 4 columns): the group's one launch instead of one each (qwen4exp's K / V, indexer Q / K)
                    (mmvf_multi_wide && w->type != GGML_TYPE_F32 && a->ne[1] <= MMVF_MAX_BATCH_SIZE &&
                     ggml_cuda_should_use_mmvf(w->type, cc, ggml_cuda_info().devices[cuda_ctx->device].warp_size, w->ne, w->nb, 1)));
        };
        const auto read_by_fusion = [&](int idx) {
            for (int k = idx + 1; k < std::min(idx + 4, cgraph->n_nodes); k++) {
                const ggml_tensor * n = cgraph->nodes[k];
                bool reads = false;
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    reads = reads || (n->src[j] && (n->src[j] == cgraph->nodes[idx] || n->src[j]->view_src == cgraph->nodes[idx]));
                }
                if (reads && (n->op == GGML_OP_GLU || n->op == GGML_OP_ADD || n->op == GGML_OP_MUL || n->op == GGML_OP_UNARY ||
                              n->op == GGML_OP_SOFT_MAX || n->op == GGML_OP_ARGSORT || n->op == GGML_OP_TOP_K)) {
                    return true;
                }
            }
            return false;
        };
        if (member(node) && !read_by_fusion(i)) {
            int idx[GGML_CUDA_MMVQ_MULTI_MAX] = { i };
            int n = 1;
            for (int k = i + 1; k < cgraph->n_nodes && n < GGML_CUDA_MMVQ_MULTI_MAX; k++) {
                const ggml_tensor * nk = cgraph->nodes[k];
                if (ggml_cuda_is_view_or_noop(nk)) {
                    continue;
                }
                if (!member(nk) || read_by_fusion(k)) {
                    break;
                }
                idx[n++] = k;
            }
            if (n >= 2) {
                const ggml_tensor * w[GGML_CUDA_MMVQ_MULTI_MAX];
                ggml_tensor *       d[GGML_CUDA_MMVQ_MULTI_MAX];
                bool ok = true;
                for (int m = 0; m < n; m++) {
                    w[m] = cgraph->nodes[idx[m]]->src[0];
                    d[m] = cgraph->nodes[idx[m]];
                    // the outputs overlap neither the activation nor each other
                    const char * lo = (const char *) d[m]->data, * hi = lo + ggml_nbytes(d[m]);
                    const char * al = (const char *) src1->data, * ah = al + ggml_nbytes(src1);
                    ok = ok && !(lo < ah && al < hi);
                    for (int q = 0; q < m && ok; q++) {
                        const char * ql = (const char *) d[q]->data, * qh = ql + ggml_nbytes(d[q]);
                        ok = !(lo < qh && ql < hi);
                    }
                }
                if (ok) {
#if defined(GGML_USE_HIP)
                    const ggml_cuda_mm_ao_mark & mk = g_ggml_cuda_mm_ao;
                    // the main stream only: a side stream forked behind the quantized products has their kernel as its tail too
                    // (and no concurrent streams at all: a fork behind the float products would wait for them only)
                    if (ggml_cuda_mm_ao_on() && mk.cgraph == cgraph && mk.act == src1->data && mk.tail != nullptr &&
                            cuda_ctx->curr_stream_no == 0 && mk.stream == cuda_ctx->stream() &&
                            cuda_ctx->stream_context().concurrent_events.empty()) {
                        int prev = i - 1;
                        while (prev > mk.last && ggml_cuda_is_view_or_noop(cgraph->nodes[prev])) {
                            prev--;
                        }
                        unsigned long long id = 0;
                        bool ao = prev == mk.last && ggml_cuda_capture_tail(cuda_ctx->stream(), &id) == mk.tail && id == mk.id;
                        const char * al = (const char *) src1->data, * ah = al + ggml_nbytes(src1);
                        for (int q = 0; q < mk.n && ao; q++) {
                            ao = !(al < mk.hi[q] && mk.lo[q] < ah);   // this activation's whole range, not its address only
                        }
                        for (int m = 0; m < n && ao; m++) {
                            const char * lo = (const char *) d[m]->data, * hi = lo + ggml_nbytes(d[m]);
                            const char * wl = (const char *) w[m]->data, * wh = wl + ggml_nbytes(w[m]);
                            for (int q = 0; q < mk.n && ao; q++) {
                                ao = !(lo < mk.hi[q] && mk.lo[q] < hi) && !(wl < mk.hi[q] && mk.lo[q] < wh);
                            }
                        }
                        if (ao) {
                            g_ggml_cuda_launch_ao = true;
                            static bool said = false;
                            if (!said) {
                                said = true;
                                GGML_LOG_INFO("%s: float products launched without the barrier behind the quantized ones of the same activation (GGML_CUDA_MM_AO)\n", __func__);
                            }
                        }
                    }
#endif // defined(GGML_USE_HIP)
                    ggml_cuda_mul_mat_vec_f_multi(*cuda_ctx, w, d, n, src1);
#if defined(GGML_USE_HIP)
                    if (g_ggml_cuda_launch_ao) {
                        g_ggml_cuda_launch_ao = false;   // not taken: no later launch may get it
                        GGML_LOG_ERROR("%s: the launch without the barrier was not taken (GGML_CUDA_MM_AO)\n", __func__);
                    }
#endif // defined(GGML_USE_HIP)
                    return idx[n - 1] - i;
                }
            }
        }
    }

    // consecutive mmvq products of the same activation by matrices of one type and width (qkv / z /
    // alpha / beta, Q / K / V): one launch. Last among the fusions, so that the others keep their nodes.
    if (node->op == GGML_OP_MUL_MAT) {
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const ggml_tensor * src1 = node->src[1];
        const bool first_planar = node->src[0]->type == GGML_TYPE_Q8_0 &&
                ggml_cuda_q8_planar_lookup(cuda_ctx->device, node->src[0]->data, nullptr);
        const bool first_q4k_planar = node->src[0]->type == GGML_TYPE_Q4_K &&
                (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) &&
                ggml_cuda_q4k_planar_lookup(cuda_ctx->device, node->src[0]->data, nullptr);
        const bool first_qwmma = !first_planar && !first_q4k_planar &&
                ggml_cuda_quant_wmma_decode_applies(cc, cuda_ctx->device, node->src[0], src1, node);
        const bool first_qwmma_planar = first_qwmma &&
                ggml_cuda_quant_wmma_planar_lookup(cuda_ctx->device, node->src[0]->data, nullptr);
        const auto member = [&](const ggml_tensor * mm) {
            const ggml_tensor * w = mm->src[0];
            const ggml_tensor * a = mm->src[1];
            if (first_qwmma) {
                const bool is_p64 = ggml_cuda_quant_wmma_planar_lookup(cuda_ctx->device, w->data, nullptr);
                return mm->op == GGML_OP_MUL_MAT &&
                       is_p64 == first_qwmma_planar &&
                       (first_qwmma_planar ? ((w->ne[1] % 64) == 0 && (node->src[0]->ne[1] % 64) == 0) : (w->type == node->src[0]->type)) &&
                       w->ne[0] == node->src[0]->ne[0] &&
                       (a == src1 || (a->data == src1->data && ggml_are_same_shape(a, src1) && ggml_are_same_stride(a, src1))) &&
                       ggml_is_contiguous(mm) &&
                       !ggml_cuda_op_mul_mat_use_fwht(mm) &&
                       ggml_cuda_quant_wmma_decode_applies(cc, cuda_ctx->device, w, a, mm);
            }
            const bool is_planar = w->type == GGML_TYPE_Q8_0 &&
                    ggml_cuda_q8_planar_lookup(cuda_ctx->device, w->data, nullptr);
            const bool is_q4k_planar = w->type == GGML_TYPE_Q4_K &&
                    ggml_cuda_q4k_planar_lookup(cuda_ctx->device, w->data, nullptr);
            return mm->op == GGML_OP_MUL_MAT && w->type == node->src[0]->type && ggml_is_quantized(w->type) &&
                   !(w->type == GGML_TYPE_Q8_0 && ggml_cuda_head_prune_planar(w)) &&
                   is_planar == first_planar && is_q4k_planar == first_q4k_planar &&
                   (!first_planar || (a->ne[1] <= 8 && (a->nb[1] % 16) == 0 && ((uintptr_t) a->data % 16) == 0)) &&
                   (!first_q4k_planar || (a->ne[1] >= 1 && a->ne[1] <= 16 && (a->nb[1] % 16) == 0 && ((uintptr_t) a->data % 16) == 0)) &&
                   w->ne[0] == node->src[0]->ne[0] && w->ne[2] == 1 && w->ne[3] == 1 && w->nb[0] == ggml_type_size(w->type) &&
                   w->buffer && ggml_backend_buft_is_cuda(w->buffer->buft) &&
                   // a compute-buffer matrix would need its padding cleared first, as ggml_cuda_mul_mat_vec_q does
                   ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                   (a == src1 || (a->data == src1->data && ggml_are_same_shape(a, src1) && ggml_are_same_stride(a, src1))) &&
                   a->type == GGML_TYPE_F32 && a->nb[0] == sizeof(float) && a->ne[2] == 1 && a->ne[3] == 1 &&
                   mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm) &&
                   !ggml_cuda_op_mul_mat_use_fwht(mm) &&
                   !ggml_cuda_should_use_mmvf(w->type, cc, ggml_cuda_info().devices[cuda_ctx->device].warp_size, w->ne, w->nb, a->ne[1]) &&
                   (first_q4k_planar || ggml_cuda_should_use_mmvq(w->type, cc, a->ne[1]));
        };
        // a member whose result an existing fusion takes next (bias add, glu) is left alone.
        // Exception: OP_ADD followed by SOFTPLUS is gdn_gates (alpha_proj + ssm_dt_b), not bias-add fusion.
        const auto taken_by_fusion = [&](int idx) {
            for (int k = idx + 1; k < std::min(idx + 4, cgraph->n_nodes); k++) {
                const ggml_tensor * n = cgraph->nodes[k];
                if (n->op == GGML_OP_GLU && (n->src[0] == cgraph->nodes[idx] || n->src[1] == cgraph->nodes[idx])) {
                    return true;
                }
                if (n->op == GGML_OP_ADD && (n->src[0] == cgraph->nodes[idx] || n->src[1] == cgraph->nodes[idx])) {
                    const bool is_gdn_dt = (k + 1 < cgraph->n_nodes &&
                            cgraph->nodes[k + 1]->op == GGML_OP_UNARY &&
                            ggml_get_unary_op(cgraph->nodes[k + 1]) == GGML_UNARY_OP_SOFTPLUS &&
                            cgraph->nodes[k + 1]->src[0] == n);
                    if (!is_gdn_dt) {
                        return true;
                    }
                }
            }
            return false;
        };
        if (member(node) && !taken_by_fusion(i)) {
            int idx[GGML_CUDA_MMVQ_MULTI_MAX] = { i };
            int n = 1;
            for (int k = i + 1; k < cgraph->n_nodes && n < GGML_CUDA_MMVQ_MULTI_MAX; k++) {
                const ggml_tensor * nk = cgraph->nodes[k];
                if (ggml_cuda_is_view_or_noop(nk)) {
                    continue;
                }
                if (!member(nk) || taken_by_fusion(k)) {
                    break;
                }
                if (first_planar && (nk->src[0]->ne[1] % 8 != 0 ||
                        cgraph->nodes[idx[n - 1]]->src[0]->ne[1] % 8 != 0)) {
                    break;
                }
                idx[n++] = k;
            }
            if (n >= 2) {
                const ggml_tensor * w[GGML_CUDA_MMVQ_MULTI_MAX];
                ggml_tensor *       d[GGML_CUDA_MMVQ_MULTI_MAX];
                bool ok = true;
                for (int m = 0; m < n; m++) {
                    w[m] = cgraph->nodes[idx[m]]->src[0];
                    d[m] = cgraph->nodes[idx[m]];
                    // the outputs overlap neither the activation nor each other
                    const char * lo = (const char *) d[m]->data, * hi = lo + ggml_nbytes(d[m]);
                    const char * al = (const char *) src1->data, * ah = al + ggml_nbytes(src1);
                    ok = ok && !(lo < ah && al < hi);
                    for (int q = 0; q < m && ok; q++) {
                        const char * ql = (const char *) d[q]->data, * qh = ql + ggml_nbytes(d[q]);
                        ok = !(lo < qh && ql < hi);
                    }
                }
                if (ok) {
                    if (first_q4k_planar) {
                        ggml_cuda_q4k_planar_multi_f32(*cuda_ctx, w, d, n, src1);
                    } else if (first_qwmma) {
                        ggml_cuda_quant_wmma_multi_f32(*cuda_ctx, w, d, n, src1);
                    } else if (first_planar) {
                        ggml_cuda_q8_planar_multi_f32(*cuda_ctx, w, d, n, src1);
                    } else {
                        ggml_cuda_mul_mat_vec_q_multi(*cuda_ctx, w, d, n, src1);
                    }
#if defined(GGML_USE_HIP)
                    if (ggml_cuda_mm_ao_on()) {
                        ggml_cuda_mm_ao_mark & mk = g_ggml_cuda_mm_ao;
                        mk.cgraph = cgraph;
                        mk.last   = idx[n - 1];
                        mk.act    = src1->data;
                        mk.stream = cuda_ctx->stream();
                        mk.tail   = ggml_cuda_capture_tail(mk.stream, &mk.id);
                        mk.n      = n;
                        for (int m = 0; m < n; m++) {
                            mk.lo[m] = (const char *) d[m]->data;
                            mk.hi[m] = mk.lo[m] + ggml_nbytes(d[m]);
                        }
                    }
#endif // defined(GGML_USE_HIP)
                    return idx[n - 1] - i;
                }
            }
        }
    }

    return 0;
}

// DIAGNOSTIC (GGML_CUDA_DEPCHAIN=1): the dependency structure of a graph's launch units (a node, a fused group, a hosted
// MoE block: what the evaluation launches in one go), once per graph size. A unit depends on the units that produced its
// sources (through views) and on the last unit that wrote the memory a source views (a cache filled by set_rows). Per
// layer (the "-N" suffix of the unit's first computed node): its units and its longest chain of dependent units inside
// the layer; the gap between the two is what concurrent streams could overlap.
static void ggml_cuda_depchain_report(const ggml_cgraph * cgraph, const std::vector<std::pair<int, int>> & units) {
    static std::set<int> seen;
    if (!seen.insert(cgraph->n_nodes).second) {
        return;
    }
    const auto root = [](const ggml_tensor * t) { while (t->view_src) { t = t->view_src; } return t; };
    std::unordered_map<const ggml_tensor *, int> prod, last_writer;
    std::vector<int> depth(units.size(), 0), ldepth(units.size(), 0), layer(units.size(), -1);
    std::vector<int> has_fa(units.size(), 0), has_gdn(units.size(), 0);
    for (size_t u = 0; u < units.size(); u++) {
        for (int k = units[u].first; k <= units[u].second && k < cgraph->n_nodes; k++) {
            const ggml_tensor * n = cgraph->nodes[k];
            if (layer[u] < 0 && !ggml_cuda_is_view_or_noop(n)) {
                const char * dash = strrchr(n->name, '-');
                if (dash && isdigit((unsigned char) dash[1])) {
                    layer[u] = atoi(dash + 1);
                }
            }
            has_fa[u] |= n->op == GGML_OP_FLASH_ATTN_EXT || n->op == GGML_OP_SET_ROWS && strstr(n->name, "cache_idx");
            has_gdn[u] |= n->op == GGML_OP_GATED_DELTA_NET;
        }
        if (layer[u] < 0 && u > 0) {   // a unit whose nodes carry no layer suffix: the layer of the unit before it
            layer[u] = layer[u - 1];
        }
        for (int k = units[u].first; k <= units[u].second && k < cgraph->n_nodes; k++) {
            const ggml_tensor * n = cgraph->nodes[k];
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                const ggml_tensor * src = n->src[j];
                for (int hop = 0; src && hop < 16; hop++) {   // through views to a producer
                    const auto pi = prod.find(src);
                    if (pi != prod.end() && pi->second != (int) u) {
                        depth[u] = std::max(depth[u], depth[pi->second]);
                        if (layer[pi->second] == layer[u]) {
                            ldepth[u] = std::max(ldepth[u], ldepth[pi->second]);
                        }
                        break;
                    }
                    const auto wi = last_writer.find(root(src));
                    if (wi != last_writer.end() && wi->second != (int) u) {
                        depth[u] = std::max(depth[u], depth[wi->second]);
                        if (layer[wi->second] == layer[u]) {
                            ldepth[u] = std::max(ldepth[u], ldepth[wi->second]);
                        }
                    }
                    src = src->view_src ? src->view_src : (ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr);
                }
            }
        }
        depth[u]++;
        ldepth[u]++;
        for (int k = units[u].first; k <= units[u].second && k < cgraph->n_nodes; k++) {
            prod[cgraph->nodes[k]] = (int) u;
            last_writer[root(cgraph->nodes[k])] = (int) u;
        }
    }
    std::map<int, std::array<int, 4>> per_layer;   // units, longest chain, flash attention, gated delta net
    int chain = 0;
    for (size_t u = 0; u < units.size(); u++) {
        auto & l = per_layer[layer[u]];
        l[0]++;
        l[1] = std::max(l[1], ldepth[u]);
        l[2] |= has_fa[u];
        l[3] |= has_gdn[u];
        chain = std::max(chain, depth[u]);
    }
    GGML_LOG_INFO("depchain: graph of %d nodes: %zu launch units, longest chain %d\n", cgraph->n_nodes, units.size(), chain);
    // GGML_CUDA_DEPCHAIN=2: the units of layers 4 and 7 (a linear attention layer, an attention one here), with their depth
    if (atoi(getenv("GGML_CUDA_DEPCHAIN")) >= 2 && units.size() > 500) {
        for (size_t u = 0; u < units.size(); u++) {
            if (layer[u] != 4 && layer[u] != 7) {
                continue;
            }
            std::string names;
            for (int k = units[u].first; k <= units[u].second && k < cgraph->n_nodes; k++) {
                if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                    names += std::string(names.empty() ? "" : " + ") + ggml_op_desc(cgraph->nodes[k]) + "(" + cgraph->nodes[k]->name + ")";
                }
            }
            GGML_LOG_INFO("depchain:   L%d unit %4zu depth %2d: %s\n", layer[u], u, ldepth[u], names.substr(0, 160).c_str());
        }
    }
    std::map<std::string, std::array<long, 3>> by_type;   // layers, units, chain
    for (const auto & [l, v] : per_layer) {
        const std::string type = l < 0 ? "outside layers" : v[2] ? "attention (QSA)" : v[3] ? "linear attention (GDN)" : "other";
        auto & t = by_type[type];
        t[0]++; t[1] += v[0]; t[2] += v[1];
        GGML_LOG_INFO("depchain:   layer %3d %-24s %3d units, chain %3d\n", l, type.c_str(), v[0], v[1]);
    }
    for (const auto & [type, t] : by_type) {
        GGML_LOG_INFO("depchain: %-24s %ld layers, %.1f units and a chain of %.1f per layer\n", type.c_str(), t[0],
            (double) t[1] / t[0], (double) t[2] / t[0]);
    }
}

// GGML_CUDA_BLOCK_AUDIT=1 (diagnostic, synchronizes at every node; captured graphs off): how much of each block of a
// prompt graph's compute buffer is written. A block (the nodes that share an address) is filled with a marker before the
// node that owns it, when its memory holds nothing alive by the graph's readers (else it is left out), and the marker
// words left are counted after its last reader. By kind of block (op, name without the layer, size) at the graph's end
#define GGML_CUDA_AUDIT_MARK 0x7fc5a5a5u
static __global__ void k_audit_fill(uint32_t * p, const size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        p[i] = GGML_CUDA_AUDIT_MARK;
    }
}
static __global__ void k_audit_count(const uint32_t * p, const size_t n, unsigned int * out) {
    unsigned int c = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        c += p[i] == GGML_CUDA_AUDIT_MARK;
    }
    if (c) {
        atomicAdd(out, c);
    }
}
struct ggml_cuda_audit_block {
    char * p; size_t size; int first, last, owner; bool filled, done;
};
struct ggml_cuda_audit {
    std::vector<ggml_cuda_audit_block> blocks;
    std::vector<std::pair<const char *, size_t>> leafs;
    std::map<std::string, std::array<double, 6>> kinds;   // blocks, bytes, bytes left, blocks not measured
    unsigned int * counter = nullptr;
    bool on = false;
};
static ggml_cuda_audit g_audit;

static void ggml_cuda_audit_begin(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph) {
    static const bool enabled = getenv("GGML_CUDA_BLOCK_AUDIT") != nullptr;
    g_audit.on = false;
    if (!enabled || cgraph->n_nodes < 2000) {
        return;
    }
    g_audit.blocks.clear(); g_audit.leafs.clear(); g_audit.kinds.clear();
    const auto root = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };
    for (int i = 0; i < cgraph->n_leafs; i++) {
        const ggml_tensor * l = cgraph->leafs[i];
        if (l->data) {
            g_audit.leafs.push_back({ (const char *) root(l)->data, ggml_nbytes(root(l)) });
        }
    }
    const auto in_buffer = [](const ggml_tensor * t, size_t nbytes) {
        if (!t->buffer) {
            return false;
        }
        const char * base = (const char *) ggml_backend_buffer_get_base(t->buffer);
        const size_t size = ggml_backend_buffer_get_size(t->buffer);
        return base != nullptr && (const char *) t->data >= base && (const char *) t->data + nbytes <= base + size;
    };
    // a block: a computed tensor (not a view), and the tensors computed in its place (an op over its own source's memory)
    std::unordered_map<const ggml_tensor *, int> index, block_of;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        index[cgraph->nodes[i]] = i;
    }
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * n = cgraph->nodes[i];
        const ggml_tensor * r = root(n);
        // a work block (GGML_SCHED_SCRATCH_SRC): its own block, from its first node to its last
        if (ggml_tensor * sc = n->src[GGML_SCHED_SCRATCH_SRC]) {
            if (sc->data && in_buffer(sc, ggml_nbytes(sc))) {
                auto is = block_of.find(sc);
                if (is == block_of.end()) {
                    block_of[sc] = (int) g_audit.blocks.size();
                    g_audit.blocks.push_back({ (char *) sc->data, ggml_nbytes(sc) / 4 * 4, i, i, -1 - i, false, false });
                } else {
                    g_audit.blocks[is->second].last = std::max(g_audit.blocks[is->second].last, i);
                }
            }
        }
        if (index.find(r) == index.end() || !r->data || (r->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_ELIDED)) ||
                !in_buffer(r, ggml_nbytes(r))) {
            continue;   // an input, a leaf, a tensor of another graph or outside its buffer
        }
        if (n == r && block_of.find(r) == block_of.end()) {
            int in_place = -1;
            for (int s = 0; s < GGML_SCHED_SCRATCH_SRC && in_place < 0; s++) {
                const ggml_tensor * src = n->src[s] ? root(n->src[s]) : nullptr;
                const auto is = src ? block_of.find(src) : block_of.end();
                if (is != block_of.end() && src->data == r->data) {
                    in_place = is->second;
                }
            }
            if (in_place >= 0) {
                block_of[r] = in_place;
            } else {
                block_of[r] = (int) g_audit.blocks.size();
                g_audit.blocks.push_back({ (char *) r->data, ggml_nbytes(r) / 4 * 4, i, i, i, false, false });
            }
        }
        const auto ib = block_of.find(r);
        if (ib != block_of.end()) {
            g_audit.blocks[ib->second].last = std::max(g_audit.blocks[ib->second].last, i);
        }
        for (int s = 0; s < GGML_MAX_SRC; s++) {   // a reader of a tensor keeps its block
            const ggml_tensor * src = n->src[s] ? root(n->src[s]) : nullptr;
            const auto is = src ? block_of.find(src) : block_of.end();
            if (is != block_of.end()) {
                g_audit.blocks[is->second].last = std::max(g_audit.blocks[is->second].last, i);
            }
        }
    }
    if (!g_audit.counter) {
        ggml_cuda_set_device(cuda_ctx->device);
        CUDA_CHECK(cudaMalloc(&g_audit.counter, sizeof(unsigned int)));
    }
    size_t largest = 0;
    for (const auto & b : g_audit.blocks) {
        largest = std::max(largest, b.size);
    }
    g_audit.on = largest >= ((size_t) 16 << 20);   // a prompt batch
}

// before node i (i == n_nodes: the end): the dead blocks counted, the blocks born from i on filled when their memory is free
static void ggml_cuda_audit_step(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    if (!g_audit.on) {
        return;
    }
    cudaStream_t stream = cuda_ctx->stream();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto kind_of = [&](const ggml_cuda_audit_block & b) {
        const bool work = b.owner < 0;   // the work block of node -1 - owner
        const ggml_tensor * t = cgraph->nodes[work ? -1 - b.owner : b.owner];
        std::string name = t->name;
        const size_t dash = name.rfind('-');
        if (dash != std::string::npos && dash + 1 < name.size() && isdigit((unsigned char) name[dash + 1])) {
            name = name.substr(0, dash);
        }
        if (name.rfind("node_", 0) == 0) {
            name = "(unnamed)";
        }
        char buf[256];
        snprintf(buf, sizeof(buf), "%-16s %-22s %9.1f MiB", work ? "work block of" : ggml_op_name(t->op), name.c_str(), b.size / 1048576.0);
        return std::string(buf);
    };
    for (auto & b : g_audit.blocks) {
        if (b.done || b.last >= i) {
            continue;
        }
        b.done = true;
        auto & k = g_audit.kinds[kind_of(b)];
        k[0] += 1; k[1] += (double) b.size;
        if (!b.filled) {
            k[3] += 1;
            continue;
        }
        CUDA_CHECK(cudaMemsetAsync(g_audit.counter, 0, sizeof(unsigned int), stream));
        k_audit_count<<<256, 256, 0, stream>>>((const uint32_t *) b.p, b.size / 4, g_audit.counter);
        unsigned int left = 0;
        CUDA_CHECK(cudaMemcpyAsync(&left, g_audit.counter, sizeof(left), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        k[2] += 4.0 * left;
        k[4] += 4.0 * left >= 0.99 * (double) b.size;   // blocks not written at all
        if (4.0 * left >= 0.99 * (double) b.size && b.size >= ((size_t) 1 << 20)) {   // which node, between what, read by whom
            const int o = b.owner < 0 ? -1 - b.owner : b.owner;
            const ggml_tensor * t = cgraph->nodes[o];
            fprintf(stderr, "AUDIT_EMPTY node %d %s %s%s %zu bytes flags %d [%ld %ld %ld %ld] nodes %d..%d :", o, ggml_op_name(t->op), t->name,
                    b.owner < 0 ? " (work block)" : "", b.size, (int) t->flags, (long) t->ne[0], (long) t->ne[1], (long) t->ne[2], (long) t->ne[3], b.first, b.last);
            for (int k2 = std::max(0, o - 3); k2 < std::min(cgraph->n_nodes, o + 5); k2++) {
                fprintf(stderr, " %d:%s(%s)", k2, ggml_op_name(cgraph->nodes[k2]->op), cgraph->nodes[k2]->name);
            }
            fprintf(stderr, " | readers:");
            for (int k2 = o + 1; k2 < cgraph->n_nodes; k2++) {
                for (int sidx = 0; sidx < GGML_MAX_SRC; sidx++) {
                    const ggml_tensor * u = cgraph->nodes[k2]->src[sidx];
                    if (u && (u == t || u->view_src == t)) {
                        fprintf(stderr, " %d:%s(%s)", k2, ggml_op_name(cgraph->nodes[k2]->op), cgraph->nodes[k2]->name);
                    }
                }
            }
            fprintf(stderr, "\n");
        }
        k[5] += 4.0 * left <= 0.005 * (double) b.size;  // blocks written whole
    }
    if (i >= cgraph->n_nodes) {
        fprintf(stderr, "BLOCK_AUDIT %d nodes, %zu blocks; kinds of 1 MiB or more: blocks, not measured, written\n", cgraph->n_nodes, g_audit.blocks.size());
        for (const auto & kv : g_audit.kinds) {
            const auto & k = kv.second;
            if (k[1] / k[0] >= 1048576.0) {
                const double measured = k[0] - k[3];
                fprintf(stderr, "BLOCK_AUDIT %s x %4.0f, %3.0f not measured, written %5.1f %% (%.0f whole, %.0f not at all)\n", kv.first.c_str(), k[0], k[3],
                        measured > 0 ? 100.0 * (1.0 - k[2] / (k[1] * measured / k[0])) : -1.0, k[5], k[4]);
            }
        }
        g_audit.on = false;
        return;
    }
    const auto overlaps = [](const char * a, size_t na, const char * b, size_t nb) { return a < b + nb && b < a + na; };
    for (auto & b : g_audit.blocks) {
        // its own node only (a block of a node further on may hold what a fused kernel or a host task still reads or has
        // written), and of some size (the small ones: rows the host writes ahead, indices)
        if (b.filled || b.done || b.first != i || b.size < ((size_t) 1 << 20)) {
            continue;
        }
        bool free_mem = true;
        for (const auto & l : g_audit.leafs) {
            free_mem = free_mem && !overlaps(b.p, b.size, l.first, l.second);
        }
        // (the allocator gave the node this memory: nothing alive is there, the kept inputs of fused kernels included)
        if (free_mem) {
            static const bool trace = getenv("GGML_CUDA_BLOCK_AUDIT_TRACE") != nullptr;
            if (trace) {
                const ggml_tensor * t = cgraph->nodes[b.owner < 0 ? -1 - b.owner : b.owner];
                fprintf(stderr, "AUDIT_FILL at node %d: block of node %d %s %s%s, %zu bytes at %p (buffer %p + %zu)\n", i, b.first, ggml_op_name(t->op), t->name,
                        b.owner < 0 ? " (work block)" : "", b.size, (void *) b.p, t->buffer ? ggml_backend_buffer_get_base(t->buffer) : nullptr,
                        t->buffer ? ggml_backend_buffer_get_size(t->buffer) : (size_t) 0);
            }
            if (trace) {   // everything of the graph at these addresses
                for (int k = 0; k < cgraph->n_nodes; k++) {
                    const ggml_tensor * n = cgraph->nodes[k];
                    for (int sidx = -1; sidx < GGML_MAX_SRC; sidx++) {
                        const ggml_tensor * u = sidx < 0 ? n : n->src[sidx];
                        if (u && u->data && overlaps(b.p, b.size, (const char *) u->data, ggml_nbytes(u)) && abs(k - i) < 200 && k != b.first) {
                            fprintf(stderr, "   AUDIT_AT node %d%s %s %s%s%s, %zu bytes at %p\n", k, sidx < 0 ? "" : " src", ggml_op_name(u->op), u->name,
                                    u->view_src ? " (view)" : "", (u->flags & GGML_TENSOR_FLAG_INPUT) ? " (input)" : "", ggml_nbytes(u), u->data);
                        }
                    }
                }
            }
            k_audit_fill<<<256, 256, 0, stream>>>((uint32_t *) b.p, b.size / 4);
            if (trace) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            b.filled = true;
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

// A GGML_TENSOR_FLAG_ELIDED node computed after all (its fusion refused at run time, or the fusions off): device memory of
// its own until the end of the graph (ggml_cuda_elided_release), for it and for its views among the nodes that follow.
// Outside the compute buffer the cache lends: a path that must not be the usual one (said once)
bool ggml_cuda_elided_rescued(ggml_backend_cuda_context * cuda_ctx, const ggml_tensor * node) {
    for (const auto & r : cuda_ctx->elided_rescues) {
        if (!r.saved.empty() && r.saved[0].first == node) {
            return true;
        }
    }
    return false;
}

// a rescue's memory for captured graphs (must outlive the graph): from the spare when the card is full
static void * ggml_cuda_rescue_malloc(int device, size_t need) {
    void * ptr = nullptr;
    const cudaError_t err = cudaMalloc(&ptr, need);
    if (err == cudaErrorMemoryAllocation) {
        (void) cudaGetLastError();
        ggml_cuda_oom_report(device, "an elided node's rescue", need, 0);
        size_t spare_size = 0;
        if (void * spare = ggml_cuda_oom_spare_take(device, need, &spare_size)) {
            return spare;
        }
    }
    CUDA_CHECK(err);
    return ptr;
}

// a rescue's memory for eager (non-captured) graphs: on OOM, first try transiently borrowing from moe-cache's slab
// (evacuating just 'need' bytes and returning 100% at end of graph, safe under both 1-GPU and LLAMA_TP=1), then fall
// back to a reusable g_oom_spare block returned intact at end of graph.
static void * ggml_cuda_rescue_malloc_eager(
        ggml_backend_cuda_context * cuda_ctx,
        size_t                      need,
        void                     ** out_moe_session,
        size_t                    * out_spare_size) {
    *out_moe_session = nullptr;
    *out_spare_size  = 0;
    const int device = cuda_ctx->device;
    void * ptr = nullptr;
    static const bool inject_oom = getenv("GGML_CUDA_RESCUE_OOM_INJECT") && atoi(getenv("GGML_CUDA_RESCUE_OOM_INJECT")) != 0;
    const cudaError_t err = inject_oom ? cudaErrorMemoryAllocation : cudaMalloc(&ptr, need);
    if (err == cudaErrorMemoryAllocation) {
        if (!inject_oom) {
            (void) cudaGetLastError();
        }
        ggml_cuda_oom_report(device, "an elided node's rescue", need, 0);

        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        const bool not_capturing = cudaStreamIsCapturing(cuda_ctx->stream(), &capture) == cudaSuccess &&
                                   capture == cudaStreamCaptureStatusNone;
        if (not_capturing) {
            // Drain any pending hosted MoE mailbox and sync the compute stream so no kernel still reads band_slab
            // before moe_cache_borrow_transient evacuates slots on moe_cache_zone_stream.
            (void) ggml_cuda_moe_hosted_wait((void *) cuda_ctx->stream(), nullptr, device);
            CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
            void * mc_session = nullptr;
            if (void * borrowed = ggml_cuda_moe_cache_borrow_transient(device, need, &mc_session)) {
                ggml_cuda_set_device(device);
                fprintf(stderr, "ggml_cuda: CUDA%d: elided rescue borrowed %.1f MiB transiently from moe-cache\n",
                        device, need / 1048576.0);
                *out_moe_session = mc_session;
                return borrowed;
            }
            ggml_cuda_set_device(device);
        }

        size_t spare_size = 0;
        if (void * spare = ggml_cuda_oom_spare_take(device, need, &spare_size)) {
            *out_spare_size = spare_size;
            return spare;
        }
    }
    CUDA_CHECK(err);
    return ptr;
}

void ggml_cuda_elided_rescue(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];
    if (ggml_cuda_elided_rescued(cuda_ctx, node)) {
        return;
    }
    ggml_backend_cuda_context::elided_rescue r;
    ggml_cuda_set_device(cuda_ctx->device);
    const size_t need = ggml_nbytes(node);
    const bool is_eager_pool = (cuda_ctx->rescue_pool == &cuda_ctx->rescue_mem_eager);
    // in a graph being captured: memory of the graph's own, kept for its replays (freed with it, it was freed at the end
    // of the capture and the replays then wrote freed memory: an illegal memory access, 1 Dec., the MTP draft's graph
    // with GGML_ALLOC_PLAN=0). The same buffers at its next captures (no allocation, which synchronizes, in a capture)
    if (auto * pool = cuda_ctx->rescue_pool; pool != nullptr && !is_eager_pool) {
        while (cuda_ctx->rescue_pool_next < pool->size() && (*pool)[cuda_ctx->rescue_pool_next].second < need) {
            cuda_ctx->rescue_pool_next++;   // too small for this one: left to the graph, freed with it
        }
        if (cuda_ctx->rescue_pool_next < pool->size()) {
            r.mem = (*pool)[cuda_ctx->rescue_pool_next++].first;
        } else {
            r.mem = ggml_cuda_rescue_malloc(cuda_ctx->device, need);
            pool->push_back({ r.mem, need });
            cuda_ctx->rescue_pool_next = pool->size();
        }
        r.pooled = true;
    } else {
        // Eager (non-captured) graph: only pool small (< 8 MiB, <= 16 entries) plain cudaMalloc rescues in
        // rescue_mem_eager using best-fit reuse so decode/MTP eager graphs avoid per-graph sync overhead.
        // Large prompt rescues (>= 8 MiB) and any transient moe-cache / spare borrows are NEVER retained in
        // rescue_mem_eager; they are released/returned at end of graph so long-running servers cannot leak VRAM.
        static constexpr size_t eager_pool_max_bytes   = (size_t) 8 << 20;
        static constexpr size_t eager_pool_max_entries = 16;
        auto * eager_pool = is_eager_pool ? cuda_ctx->rescue_pool : nullptr;
        if (eager_pool != nullptr && need < eager_pool_max_bytes) {
            size_t best_idx  = SIZE_MAX;
            size_t best_size = SIZE_MAX;
            for (size_t j = cuda_ctx->rescue_pool_next; j < eager_pool->size(); ++j) {
                if ((*eager_pool)[j].second >= need && (*eager_pool)[j].second < best_size) {
                    best_idx  = j;
                    best_size = (*eager_pool)[j].second;
                }
            }
            if (best_idx != SIZE_MAX) {
                if (best_idx != cuda_ctx->rescue_pool_next) {
                    std::swap((*eager_pool)[cuda_ctx->rescue_pool_next], (*eager_pool)[best_idx]);
                }
                r.mem    = (*eager_pool)[cuda_ctx->rescue_pool_next++].first;
                r.pooled = true;
            } else {
                r.mem = ggml_cuda_rescue_malloc_eager(cuda_ctx, need, &r.moe_cache_session, &r.spare_size);
                if (r.moe_cache_session == nullptr && r.spare_size == 0 && eager_pool->size() < eager_pool_max_entries) {
                    eager_pool->push_back({ r.mem, need });
                    if (eager_pool->size() - 1 != cuda_ctx->rescue_pool_next) {
                        std::swap((*eager_pool)[cuda_ctx->rescue_pool_next], eager_pool->back());
                    }
                    cuda_ctx->rescue_pool_next++;
                    r.pooled = true;
                }
            }
        } else {
            r.mem = ggml_cuda_rescue_malloc_eager(cuda_ctx, need, &r.moe_cache_session, &r.spare_size);
        }
    }
    r.saved.push_back({ node, node->data });
    node->data = r.mem;
    for (int k = i + 1; k < cgraph->n_nodes; k++) {
        ggml_tensor * v = cgraph->nodes[k];
        if (v->view_src == node) {
            r.saved.push_back({ v, v->data });
            v->data = (char *) r.mem + v->view_offs;
        }
    }
    cuda_ctx->elided_rescues.push_back(std::move(r));
    static bool said = false;
    if (!said) {
        said = true;
        GGML_LOG_WARN("%s: %s (%s, %.1f MiB) is computed after all: device memory outside the compute buffer\n", __func__,
            node->name, ggml_op_name(node->op), ggml_nbytes(node) / 1048576.0);
    }
    // DIAGNOSTIC GGML_CUDA_ELIDED_RESCUE_LOG=1: each of them, with its shape and the nodes around it
    if (getenv("GGML_CUDA_ELIDED_RESCUE_LOG")) {
        std::string around;
        for (int k = std::max(0, i - 3); k < std::min(cgraph->n_nodes, i + 8); k++) {
            around += std::string(k == i ? " [" : " ") + ggml_op_name(cgraph->nodes[k]->op) + ":" + cgraph->nodes[k]->name + (k == i ? "]" : "");
        }
        GGML_LOG_WARN("%s: node %d %s [%lld %lld %lld %lld] %s, src %s / %s |%s\n", __func__, i, node->name, (long long) node->ne[0], (long long) node->ne[1],
            (long long) node->ne[2], (long long) node->ne[3], ggml_type_name(node->type), node->src[0] ? node->src[0]->name : "-",
            node->src[1] ? node->src[1]->name : "-", around.c_str());
    }
}

static void ggml_cuda_elided_release(ggml_backend_cuda_context * cuda_ctx) {
    if (cuda_ctx->elided_rescues.empty()) {
        return;
    }
    bool sync = false;
    for (auto & r : cuda_ctx->elided_rescues) {
        for (auto & s : r.saved) {
            s.first->data = s.second;
        }
        if (!r.pooled) {
            // Compute stream only, never the whole device (hosted MoE kernels waiting on the host may run on
            // other streams; serve hosted MoE mailboxes first so stream sync can never deadlock).
            if (!sync) {
                ggml_cuda_set_device(cuda_ctx->device);
                (void) ggml_cuda_moe_hosted_wait((void *) cuda_ctx->stream(), nullptr, cuda_ctx->device);
                CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
                sync = true;
            }
            if (r.moe_cache_session != nullptr) {
                ggml_cuda_moe_cache_give_back_transient(r.moe_cache_session, cuda_ctx->device, r.mem);
            } else if (r.spare_size > 0) {
                if (!ggml_cuda_oom_spare_return(cuda_ctx->device, r.mem, r.spare_size)) {
                    CUDA_CHECK(cudaFree(r.mem));
                }
            } else {
                CUDA_CHECK(cudaFree(r.mem));
            }
        }
    }
    cuda_ctx->elided_rescues.clear();
}

// GGML_CUDA_MOE_IDS_GROUPED: the down tensor of each MoE block, by its ids (the MUL_MAT_ID on the same ids whose input is the
// output of the first: up / gate n_embd -> n_ff, down n_ff -> n_embd), for one plan a layer (mmvq.cu), made per graph
static thread_local std::unordered_map<const ggml_tensor *, const ggml_tensor *> g_mmid_down;
const ggml_tensor * ggml_cuda_mmid_down_of(const ggml_tensor * ids) {
    const auto it = g_mmid_down.find(ids);
    return it == g_mmid_down.end() ? nullptr : it->second;
}
static void ggml_cuda_mmid_down_scan(const ggml_cgraph * cgraph) {
    g_mmid_down.clear();
    std::unordered_map<const ggml_tensor *, const ggml_tensor *> first;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        const ggml_tensor * ids = n->src[2];
        const auto it = first.find(ids);
        if (it == first.end()) {
            first[ids] = n->src[0];
        } else if (n->src[0]->ne[0] == it->second->ne[1] && n->src[0]->ne[1] == it->second->ne[0]) {
            g_mmid_down[ids] = n->src[0];
        }
    }
}

// GGML_CUDA_MOE4: qwen4exp's MoE block, nodes ffn_moe_logits-<il> to ffn_out-<il>, of 1 to 8 tokens, in the 4 kernels of
// ggml_cuda_moe4 (mmvq.cu), experts on the device or served by the expert cache; the index of ffn_out-<il>, or -1. On by
// default on HIP (19 Dec., Fred: the 19 Dec. curves ran with it), off on NVIDIA where it is not measured; 0 / 1 force
static int ggml_cuda_moe4_match(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, ggml_cuda_moe4_args & a) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_MOE4");
#if defined(GGML_USE_HIP)
        return !e || atoi(e) != 0;
#else
        return e && atoi(e) != 0;
#endif // defined(GGML_USE_HIP)
    }();
    const ggml_tensor * lg = cgraph->nodes[i];
    if (!on || lg->op != GGML_OP_MUL_MAT || strncmp(lg->name, "ffn_moe_logits-", 15) != 0) {
        return -1;
    }
    const std::string il = lg->name + 15;
    const ggml_tensor * x = lg->src[1], * router = lg->src[0];
    const int64_t T = lg->ne[1];
    if (T < 1 || T > 8 || lg->ne[0] != 256 || lg->ne[2] != 1 || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
            x->ne[0] != 2048 || (router->type != GGML_TYPE_BF16 && router->type != GGML_TYPE_F32) || !ggml_is_contiguous(router) ||
            ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size != 32) {
        return -1;
    }
    const ggml_tensor * gate = nullptr, * up = nullptr, * down = nullptr, * sg = nullptr, * su = nullptr, * sd = nullptr, * sr = nullptr;
    const ggml_tensor * out = nullptr;
    int end = -1;
    for (int k = i + 1; k < cgraph->n_nodes && k <= i + 80 && end < 0; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        const std::string nm = n->name;
        if      (nm == "ffn_moe_gate-" + il && n->op == GGML_OP_MUL_MAT_ID) gate = n->src[0];
        else if (nm == "ffn_moe_up-" + il && n->op == GGML_OP_MUL_MAT_ID)   up = n->src[0];
        else if (nm == "ffn_moe_down-" + il && n->op == GGML_OP_MUL_MAT_ID) down = n->src[0];
        else if (nm == "ffn_gate-" + il && n->op == GGML_OP_MUL_MAT)        sg = n->src[0];
        else if (nm == "ffn_up-" + il && n->op == GGML_OP_MUL_MAT)          su = n->src[0];
        else if (nm == "ffn_shexp-" + il && n->op == GGML_OP_MUL_MAT)       sd = n->src[0];
        else if (nm == "shared_expert_gate-" + il && n->op == GGML_OP_MUL_MAT) sr = n->src[0];
        else if (nm == "ffn_out-" + il && n->op == GGML_OP_ADD) { out = n; end = k; }
    }
    if (end < 0 || !gate || !up || !down || !sg || !su || !sd || !sr) {
        return -1;
    }
    // every node of the range reads the range, the input or weights (nothing else of the graph is computed there)
    std::unordered_set<const ggml_tensor *> in_range;
    for (int k = i; k <= end; k++) {
        in_range.insert(cgraph->nodes[k]);
    }
    for (int k = i + 1; k <= end; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const ggml_tensor * s = n->src[j];
            // the products' scratch (ggml_cuda_add_mmq_scratch, from 5 tokens on): memory for MMQ, which MOE4 replaces
            if (!s || (j == GGML_SCHED_SCRATCH_SRC && n->op == GGML_OP_MUL_MAT_ID)) continue;
            const ggml_tensor * r = s;
            while (r->view_src && !in_range.count(r)) r = r->view_src;
            const bool weight = r->buffer && ggml_backend_buffer_get_usage(r->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
            if (!in_range.count(s) && !in_range.count(r) && !weight && r != x && s != x && r != (x->view_src ? x->view_src : x)) {
return -1;
            }
        }
    }
    const auto host = [](const ggml_tensor * t) { return !t->buffer || ggml_backend_buffer_is_host(t->buffer); };
    const auto rows_ok = [](const ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t ne2) {
        return t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == ne2 && t->ne[3] == 1 && t->nb[1] == ggml_row_size(t->type, ne0);
    };
    // experts in host memory: served by the expert cache (the card plans from its table), all three or none
    const bool cached = host(gate) && host(up) && host(down);
    const int64_t s_ff = sg->ne[1];
    if (((host(gate) || host(up) || host(down)) && !cached) || host(sg) || host(su) || host(sd) || host(sr) || host(router) ||
            gate->type != up->type || !ggml_cuda_moe4_supported(gate->type, down->type) ||
            sg->type != GGML_TYPE_Q8_0 || su->type != GGML_TYPE_Q8_0 || sd->type != GGML_TYPE_Q8_0 || sr->type != GGML_TYPE_F32 ||
            (s_ff != 512 && s_ff != 256) ||
            !rows_ok(gate, 2048, 512, 256) || !rows_ok(up, 2048, 512, 256) || !rows_ok(down, 512, 2048, 256) ||
            !rows_ok(sg, 2048, s_ff, 1) || !rows_ok(su, 2048, s_ff, 1) || !rows_ok(sd, s_ff, 2048, 1) || ggml_nelements(sr) != 2048 ||
            out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) || out->ne[0] != 2048 || out->ne[1] != T) {
        return -1;
    }
    a = {};
    a.x = (const float *) x->data; a.router = router->data; a.router_bf16 = router->type == GGML_TYPE_BF16;
    a.shared_router = (const float *) sr->data;
    a.gate = gate->data; a.up = up->data; a.gu_type = gate->type; a.gate_nb2 = gate->nb[2]; a.up_nb2 = up->nb[2];
    a.down = down->data; a.down_type = down->type; a.down_nb2 = down->nb[2];
    a.sgate = sg->data; a.sup = su->data; a.sdown = sd->data;
    a.out = (float *) out->data; a.T = (int) T; a.s_ff = (int) s_ff;
    if (cached && !ggml_cuda_moe4_cache_args(ctx, gate, up, down, (int) T, a)) {
        return -1;
    }
    return end;
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key) {
#if defined(GGML_USE_HIP)
    g_ggml_cuda_mm_ao = {};   // no mark from another graph
    g_ggml_cuda_ao_sig = 0;
#endif // defined(GGML_USE_HIP)
    struct elided_guard {
        ggml_backend_cuda_context * c;
        ~elided_guard() { ggml_cuda_elided_release(c); c->rescue_pool = nullptr; }
    } elided_guard_ { cuda_ctx };
#ifdef USE_CUDA_GRAPH
    // a capture: the nodes computed outside the compute buffer take the graph's own memory (ggml_cuda_elided_rescue)
    if (use_cuda_graph && cuda_graph_update_required) {
        cuda_ctx->rescue_pool      = &cuda_ctx->cuda_graph(graph_key)->rescue_mem;
        cuda_ctx->rescue_pool_next = 0;
    }
#endif // USE_CUDA_GRAPH
    // no capture: the context's own pool (ggml_backend_cuda_context::rescue_mem_eager), never freed per graph
    if (cuda_ctx->rescue_pool == nullptr) {
        cuda_ctx->rescue_pool      = &cuda_ctx->rescue_mem_eager;
        cuda_ctx->rescue_pool_next = 0;
    }
    bool graph_evaluated_or_captured = false;
    cuda_ctx->split_wait_captured = false;
    cuda_ctx->moe_gpu_fast_captured = false;
    cuda_ctx->moe_guest_only_captured = true;
    cuda_ctx->moe_nosplit_captured = false;
    cuda_ctx->moe_all_resident_captured = false;
    if (ggml_cuda_mmid_grouped_on()) {
        ggml_cuda_mmid_down_scan(cgraph);
    }
    // TEMPORARY: GGML_CUDA_DUMP_LAYER=<il>: the nodes of layer il (names ending in -il) of the first graph of a few tokens
    {
        static const char * dl = getenv("GGML_CUDA_DUMP_LAYER");
        static bool dumped = false;
        if (dl && !dumped && cgraph->n_nodes > 500) {
            const std::string suf = std::string("-") + dl;
            int first = -1, lastn = -1;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                const std::string nm = cgraph->nodes[i]->name;
                if (nm.size() > suf.size() && nm.compare(nm.size() - suf.size(), suf.size(), suf) == 0) {
                    if (first < 0) first = i;
                    lastn = i;
                }
            }
            const ggml_tensor * f0 = first >= 0 ? cgraph->nodes[first] : nullptr;
            if (f0 && f0->ne[1] >= 2 && f0->ne[1] <= 8) {
                dumped = true;
                for (int i = first; i <= lastn; i++) {
                    const ggml_tensor * n = cgraph->nodes[i];
                    fprintf(stderr, "NODE %4d %-14s %-34s %-6s [%lld,%lld,%lld,%lld] op_params0 %d <-", i, ggml_op_desc(n), n->name,
                        ggml_type_name(n->type), (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2], (long long) n->ne[3],
                        n->op_params[0]);
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        if (n->src[j]) fprintf(stderr, " %s(%s)", n->src[j]->name, ggml_type_name(n->src[j]->type));
                    }
                    fprintf(stderr, "\n");
                }
            }
        }
    }

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    std::vector<ggml_cuda_side_mixer_span> sm_spans;
    cudaEvent_t sm_ev_fork = nullptr;
    cudaEvent_t sm_ev_join = nullptr;
    if (ggml_cuda_side_mixer_enabled(cuda_ctx->device)) {
        std::lock_guard<std::mutex> sm_lock(g_side_mixer_mu);
        auto it = g_side_mixer_map.find(cuda_ctx);
        if (it != g_side_mixer_map.end() && it->second.cgraph == cgraph && !it->second.spans.empty()) {
            // Verify spans still match current cgraph nodes at their exact indices
            bool valid = true;
            for (const auto & sp : it->second.spans) {
                if (sp.join_idx >= cgraph->n_nodes ||
                        cgraph->nodes[sp.s1_first_idx] != sp.s1_first ||
                        cgraph->nodes[sp.s0_first_idx] != sp.s0_first ||
                        cgraph->nodes[sp.join_idx]     != sp.join_node) {
                    valid = false;
                    break;
                }
            }
            if (valid) {
                if (!it->second.ev_fork) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&it->second.ev_fork, cudaEventDisableTiming));
                    CUDA_CHECK(cudaEventCreateWithFlags(&it->second.ev_join, cudaEventDisableTiming));
                }
                // Pre-initialize stream 1, its pool, and its hipBLAS/cuBLAS handle BEFORE hipStreamBeginCapture!
                (void) cuda_ctx->stream(cuda_ctx->device, 1);
                const int saved_sno = cuda_ctx->curr_stream_no;
                cuda_ctx->curr_stream_no = 1;
                (void) cuda_ctx->pool(cuda_ctx->device);
                (void) cuda_ctx->cublas_handle();
                cuda_ctx->curr_stream_no = saved_sno;
                sm_spans   = it->second.spans;
                sm_ev_fork = it->second.ev_fork;
                sm_ev_join = it->second.ev_join;
            }
        }
    }

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            cuda_ctx->q8_1_reuse.valid = false;
            cuda_ctx->q8_1_out.valid = false;
            // a graph continuing the previous split may find the quantized activation its first mmq shares (gate and
            // up of a prefill, each split taking one prefetched weight) in the scratch the previous one filled
            if (!cuda_ctx->mmq_continues.count(cgraph)) {
                cuda_ctx->mmq_scratch_last = nullptr;
            }
            cuda_ctx->gdn_gathers.clear();
            cuda_ctx->absorbed.clear();
            {
                static const bool xn_count = getenv("GGML_CUDA_HC_XN_COUNT") != nullptr;
                if (xn_count && g_hc_xn_count.sites > 0) {
                    fprintf(stderr, "HC_XN_COUNT previous graph: %ld norm + inject kernels on a prompt batch, %ld left their streams unwritten\n",
                            g_hc_xn_count.sites, g_hc_xn_count.lazy);
                }
                g_hc_xn_count.sites = g_hc_xn_count.lazy = 0;
            }
            // a node (or a fused group, a hosted MoE block) computed nodes [first, last]: drop the
            // reused activation quantization if one of them wrote over it
            static const bool depchain = getenv("GGML_CUDA_DEPCHAIN") && atoi(getenv("GGML_CUDA_DEPCHAIN")) > 0;
            std::vector<std::pair<int, int>> units;
            static const bool mk_enabled = !getenv("GGML_CUDA_MK") || atoi(getenv("GGML_CUDA_MK")) > 0;   // GGML_CUDA_MK=0: off
            // a prompt's batch runs its nodes' own kernels: the chains bound their blocks to what stays resident (the
            // GDN's recurrence of 9536 tokens 8.5 -> 18 ms a layer), prefill 1505 - 1514 -> 1557 - 1563 t/s without them
            // at 19k; generation keeps them (a verification pass 20.6 -> 20.0 ms). GGML_CUDA_MK_MAX_TOKENS=N: the bound
            static const int64_t mk_max_tokens = getenv("GGML_CUDA_MK_MAX_TOKENS") ? atoll(getenv("GGML_CUDA_MK_MAX_TOKENS")) : 64;
            int64_t graph_tokens = 0;
            for (int i = 0; i < cgraph->n_nodes && graph_tokens == 0; i++) {
                const ggml_tensor * n = cgraph->nodes[i];
                if (n->op == GGML_OP_GATED_DELTA_NET) {
                    graph_tokens = n->src[2]->ne[2];
                } else if (n->op == GGML_OP_FLASH_ATTN_EXT) {
                    graph_tokens = n->src[0]->ne[1];
                }
            }
            cuda_ctx->mk = nullptr;
            if (mk_enabled && graph_tokens <= mk_max_tokens) {
                if (!cuda_ctx->mk_owned) {
                    cuda_ctx->mk_owned = new ggml_cuda_mk();
                }
                cuda_ctx->mk = cuda_ctx->mk_owned;
                ggml_cuda_mk_begin_graph(cuda_ctx->mk, cgraph);
            }
            const auto written = [&](int first, int last) {
                if (depchain) {
                    units.push_back({first, last});
                }
                if (cuda_ctx->mk && cuda_ctx->curr_stream_no == 0 && !ggml_cuda_mk_unit_done(cuda_ctx->mk, cgraph, first, last, cuda_ctx->stream())) {
                    GGML_ABORT("%s: the multi-task kernel's tasks and %s ran out of order (GGML_CUDA_MK)", __func__,
                        cgraph->nodes[first]->name);
                }
                // a group that produced the quantization of its output wrote that output only (its other nodes
                // are not computed, though their addresses may cover it)
                for (int k = first; k <= last && k < cgraph->n_nodes; k++) {
                    if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                        ggml_cuda_q8_1_reuse_written(*cuda_ctx, cgraph->nodes[k]);
                    }
                }
                cuda_ctx->q8_1_reuse.producer = nullptr;
                cuda_ctx->q8_1_out.producer = nullptr;
            };
            cuda_ctx->gdn_precommit = false;
            ggml_cuda_gdn_precommit(*cuda_ctx, cgraph);
            ggml_cuda_audit_begin(cuda_ctx, cgraph);
            int  sm_active_idx = -1;
            int  sm_next_idx   = 0;
            bool sm_in_s1      = false;
            int side_end = -1;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                ggml_cuda_audit_step(cuda_ctx, cgraph, i);
                // GGML_CUDA_SIDE (trial): the small products of a layer's input and what follows them up to its big
                // product run on a second stream, beside the big products (ggml_cuda_side_group)
                if (side_end >= 0 && i >= side_end) {
                    ggml_cuda_mk_flush(cuda_ctx->mk, cuda_ctx->stream());   // the side's pending tasks, on the side
                    ggml_cuda_mk_side_end(cuda_ctx->mk, cuda_ctx->stream());
                    cuda_ctx->curr_stream_no = 0;
                    side_end = -1;
                }
                if (cuda_ctx->mk && side_end < 0) {
                    ggml_cuda_mk_side_check(cuda_ctx->mk, cgraph, i, cuda_ctx->stream());
                }
                // a gather that the gated delta net, the cached ssm_conv or the indexer reads itself launches nothing (below)
                const bool absorbed_gather = node->op == GGML_OP_GET_ROWS && !ggml_cuda_fusion_disabled() &&
                    (ggml_cuda_gdn_absorbs_gather(cgraph, i) || ggml_cuda_conv_absorbs_gather(cgraph, i) ||
                     ggml_cuda_indexer_absorbs_gather(cgraph, i));
                // Phase C3.2 SIDE_MIXER state machine (strictly stream 0 + stream 1, joined before join_node)
                if (!sm_spans.empty()) {
                    // Check if we are entering a side_mixer span at s1_first_idx
                    if (sm_active_idx < 0 && sm_next_idx < (int) sm_spans.size() && i >= sm_spans[sm_next_idx].s1_first_idx) {
                        while (sm_next_idx < (int) sm_spans.size() && i > sm_spans[sm_next_idx].s1_first_idx) {
                            sm_next_idx++;
                        }
                        if (sm_next_idx < (int) sm_spans.size() && i == sm_spans[sm_next_idx].s1_first_idx) {
                            sm_active_idx = sm_next_idx++;
                            sm_in_s1 = true;
                            if (cuda_ctx->mk) {
                                ggml_cuda_mk_flush(cuda_ctx->mk, cuda_ctx->stream());
                            }
                            if (cuda_ctx->q8_1_reuse.valid && sm_spans[sm_active_idx].fork_root &&
                                    cuda_ctx->q8_1_reuse.x == (const float *) sm_spans[sm_active_idx].fork_root->data) {
                                cuda_ctx->q8_1_reuse.shared = true;
                            }
                            CUDA_CHECK(cudaEventRecord(sm_ev_fork, cuda_ctx->stream(cuda_ctx->device, 0)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(cuda_ctx->device, 1), sm_ev_fork, 0));
                            cuda_ctx->curr_stream_no = 1;
                        }
                    }
                    // Transition from stream 1 (indexer) back to stream 0 (Q/K/V) at s0_first_idx
                    if (sm_active_idx >= 0 && sm_in_s1 && i >= sm_spans[sm_active_idx].s0_first_idx) {
                        CUDA_CHECK(cudaEventRecord(sm_ev_join, cuda_ctx->stream(cuda_ctx->device, 1)));
                        cuda_ctx->curr_stream_no = 0;
                        sm_in_s1 = false;
                    }
                    // Join stream 1 into stream 0 strictly BEFORE join_node (QSA_DECODE / FLASH_ATTN_EXT)
                    if (sm_active_idx >= 0 && !sm_in_s1 && i >= sm_spans[sm_active_idx].join_idx) {
                        if (cuda_ctx->mk) {
                            ggml_cuda_mk_flush(cuda_ctx->mk, cuda_ctx->stream());
                        }
                        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(cuda_ctx->device, 0), sm_ev_join, 0));
                        cuda_ctx->q8_1_reuse.shared = false;
                        sm_active_idx = -1;
                    }
                }
                if (cuda_ctx->mk && cuda_ctx->curr_stream_no == 0 && !ggml_cuda_is_view_or_noop(node) && !absorbed_gather) {
                    // only a unit that can record its task joins the pending ones, and only if none of the nodes it
                    // will cover (the nodes after it that depend on it) conflicts with them; anything else runs after them
                    // the kind of unit it may start, and the operations its following nodes may have
                    enum { MK_NONE, MK_SELECT, MK_FWHT_SR, MK_ROPE, MK_CONV, MK_GATES, MK_GDN, MK_NORM_GATE, MK_GATHER, MK_FILL, MK_SR_PAD,
                           MK_GR_MEAN } kind = MK_NONE;
                    int mk_gr_mean_group = 0;
                    if (node->op == GGML_OP_QSA_SELECT) {
                        kind = MK_SELECT;
                    } else if (node->op == GGML_OP_FILL && ggml_cuda_set_rows_padded_match(cgraph, i) > 0) {
                        kind = MK_SR_PAD;
                    } else if (node->op == GGML_OP_GET_ROWS && ggml_cuda_get_rows_mean_match(cgraph, i, &mk_gr_mean_group) > 0) {
                        kind = MK_GR_MEAN;
                    } else if (node->op == GGML_OP_FILL && node->type == GGML_TYPE_F32 &&
                               (i + 1 >= cgraph->n_nodes || cgraph->nodes[i + 1]->op != GGML_OP_CONCAT)) {
                        kind = MK_FILL;   // not the zeros a concat fuses (ggml_cuda_try_fuse)
                    } else if (node->op == GGML_OP_GET_ROWS && node->type == GGML_TYPE_F32 && i + 1 < cgraph->n_nodes &&
                               cgraph->nodes[i + 1]->op == GGML_OP_CPY && cgraph->nodes[i + 1]->type == GGML_TYPE_F16 &&
                               (node->src[0]->type == GGML_TYPE_Q8_0 || node->src[0]->type == GGML_TYPE_Q4_0)) {
                        kind = MK_GATHER;
                    } else if (node->op == GGML_OP_MUL_MAT && node->ne[0] == 64 && ggml_cuda_op_mul_mat_use_fwht(node)) {
                        kind = MK_FWHT_SR;
                    } else if (node->op == GGML_OP_RMS_NORM && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                               cgraph->nodes[i + 2]->op == GGML_OP_ROPE) {
                        kind = MK_ROPE;
                    } else if (node->op == GGML_OP_CONCAT && i + 3 < cgraph->n_nodes &&
                               (cgraph->nodes[i + 1]->op == GGML_OP_SSM_CONV || cgraph->nodes[i + 2]->op == GGML_OP_SSM_CONV ||
                                cgraph->nodes[i + 3]->op == GGML_OP_SSM_CONV)) {
                        kind = MK_CONV;
                    } else if (node->op == GGML_OP_ADD && i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
                               ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SOFTPLUS) {
                        kind = MK_GATES;
                    } else if (node->op == GGML_OP_GATED_DELTA_NET && ggml_cuda_gdn_mk_recordable(node)) {
                        kind = MK_GDN;
                    } else if (node->op == GGML_OP_RMS_NORM && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL) {
                        for (int k = i + 2; k < cgraph->n_nodes && k <= i + 4; k++) {
                            if (cgraph->nodes[k]->op == GGML_OP_UNARY && ggml_get_unary_op(cgraph->nodes[k]) == GGML_UNARY_OP_SIGMOID) {
                                kind = MK_NORM_GATE;
                            }
                        }
                    }
                    const auto allowed = [&](const ggml_tensor * n) {
                        switch (kind) {
                            case MK_FWHT_SR: return n->op == GGML_OP_SET_ROWS;
                            case MK_ROPE:    return n->op == GGML_OP_MUL || n->op == GGML_OP_ROPE || n->op == GGML_OP_MUL_MAT ||
                                                    n->op == GGML_OP_SET_ROWS;
                            case MK_CONV:    return n->op == GGML_OP_CPY || n->op == GGML_OP_SSM_CONV || n->op == GGML_OP_UNARY ||
                                                    n->op == GGML_OP_RMS_NORM || n->op == GGML_OP_SCALE;
                            case MK_GATES:   return n->op == GGML_OP_UNARY || n->op == GGML_OP_MUL;
                            case MK_GDN:     return n->op == GGML_OP_CPY;
                            case MK_NORM_GATE: return n->op == GGML_OP_UNARY || n->op == GGML_OP_MUL;
                            case MK_GATHER:  return n->op == GGML_OP_CPY;
                            case MK_SR_PAD:  return n->op == GGML_OP_CONCAT || n->op == GGML_OP_SET_ROWS;
                            case MK_GR_MEAN: return n->op == GGML_OP_CONT || n->op == GGML_OP_ADD || n->op == GGML_OP_SCALE;
                            default:         return false;
                        }
                    };
                    bool flush = kind == MK_NONE;
                    // the nodes it will cover: the contiguous ones after it that depend on it with an allowed operation
                    // (views on the way); a unit covering more is checked once done (ggml_cuda_mk_unit_done)
                    int unit[13] = { i };
                    int n_unit = 1;
                    for (int k = i + 1; k < cgraph->n_nodes && k <= i + 12 && !flush; k++) {
                        const ggml_tensor * n = cgraph->nodes[k];
                        bool dep = false;
                        for (int j = 0; j < GGML_MAX_SRC && !dep; j++) {
                            for (const ggml_tensor * s = n->src[j]; s && !dep; s = s->view_src) {
                                for (int u = 0; u < n_unit && !dep; u++) {
                                    dep = s == cgraph->nodes[unit[u]];
                                }
                            }
                        }
                        if (!dep || (!ggml_cuda_is_view_or_noop(n) && !allowed(n))) {
                            break;
                        }
                        unit[n_unit++] = k;
                    }
                    // a unit that may chain behind a grid barrier after the pending ones conflicts with them freely
                    // a rope recorded for sure (float rows under 1024, no frequency factors) chains after the indexer key's
                    // tasks: the indexer key's rope into its Q8_0 cache (the attention's ropes follow a projection, which
                    // launched the pending tasks)
                    bool rope_q8 = kind == MK_ROPE && node->ne[0] < 1024;
                    for (int u = 0; u < n_unit && rope_q8; u++) {
                        const ggml_tensor * n = cgraph->nodes[unit[u]];
                        rope_q8 = !(n->op == GGML_OP_ROPE && (n->type != GGML_TYPE_F32 || n->src[2] != nullptr));
                    }
                    const bool chain = ((kind == MK_CONV || kind == MK_GATES || kind == MK_GDN || kind == MK_NORM_GATE) &&
                                        ggml_cuda_mk_chainable(cuda_ctx->mk)) ||
                                       ((kind == MK_SR_PAD || kind == MK_GR_MEAN || rope_q8 || kind == MK_FILL ||
                                         (kind == MK_SELECT && ggml_get_op_params_i32(node, 1) != GGML_QSA_SELECT_DENSE &&
                                          ggml_get_op_params_i32(node, 1) < GGML_QSA_SELECT_POOL_MEMBERS)) &&
                                        ggml_cuda_mk_chainable256(cuda_ctx->mk));
                    flush = flush || (!chain && ggml_cuda_mk_unit_conflicts(cuda_ctx->mk, cgraph, unit, n_unit));
                    if (flush) {
                        ggml_cuda_mk_flush(cuda_ctx->mk, cuda_ctx->stream());
                    }
                }
                if (cuda_ctx->mk && side_end < 0 && !is_concurrent_event_active && ggml_cuda_side_enabled()) {
                    const int q = ggml_cuda_side_group(cgraph, i);
                    if (q > i) {
                        ggml_cuda_mk_flush(cuda_ctx->mk, cuda_ctx->stream());
                        ggml_cuda_mk_side_join(cuda_ctx->mk, cuda_ctx->stream());
                        // stream 2, on a hardware queue of its own (Fred, 18 Dec.; Qwen4 only, see qwen4exp.cpp): with the shared queue
                        // (stream 1, GGML_CUDA_SIDE_OWNQ=0) a Qwen3.8 replay and a Qwen4 IQ4K server (expert cache, -ub 32768, no
                        // draft) hung at the first group (cause not found; not the GDN commit's stream); the step is the same on
                        // both (ISTA IQ3_XXS, DFlash2, 3 pairs: -0.06 to +0.006 ms)
                        static const bool side_ownq = !getenv("GGML_CUDA_SIDE_OWNQ") || atoi(getenv("GGML_CUDA_SIDE_OWNQ")) != 0;
                        const int side_no = side_ownq ? 2 : 1;
                        if (side_ownq && !cuda_ctx->streams[cuda_ctx->device][2]) {
                            ggml_cuda_set_device(cuda_ctx->device);
                            CUDA_CHECK(ggml_cuda_stream_create(&cuda_ctx->streams[cuda_ctx->device][2], cudaStreamNonBlocking, 0, true));
                        }
                        ggml_cuda_mk_side_begin(cuda_ctx->mk, cgraph, i, q, cuda_ctx->stream(), cuda_ctx->stream(cuda_ctx->device, side_no));
                        cuda_ctx->curr_stream_no = side_no;
                        side_end = q;
                    }
                }
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                // the deferred router, before anything but the top-k after it reads its logits
                if (cuda_ctx->router_pending && i != cuda_ctx->router_next && ggml_cuda_router_read(*cuda_ctx, node)) {
                    ggml_cuda_router_flush(*cuda_ctx);
                }
                // GGML_CUDA_MOE4: the whole MoE block in 4 kernels
                {
                    ggml_cuda_moe4_args m4;
                    const int end = cuda_ctx->router_pending ? -1 : ggml_cuda_moe4_match(*cuda_ctx, cgraph, i, m4);
                    if (end > i) {
                        if (cuda_ctx->mk) {
                            ggml_cuda_mk_flush(cuda_ctx->mk, cuda_ctx->stream());
                        }
                        ggml_cuda_moe4(*cuda_ctx, m4);
                        written(i, end);
                        i = end;
                        continue;
                    }
                }
                // a MoE router whose top-k the hosted block's entry kernel computes: computed by that kernel too
                if (!cuda_ctx->router_pending && ggml_cuda_router_defer_ok(cgraph, i)) {
                    if (cuda_ctx->mk) {
                        ggml_cuda_mk_flush(cuda_ctx->mk, cuda_ctx->stream());
                    }
                    cuda_ctx->router_pending = node;
                    cuda_ctx->router_next = i + 1;
                    written(i, i);
                    continue;
                }

                // a deferred top-k, before anything but its hosted block reads its ids or weights
                if (cuda_ctx->topk_pending.logits) {
                    const auto & tp = cuda_ctx->topk_pending;
                    const bool hosted = node->op == GGML_OP_MUL_MAT_ID && node->src[2] == tp.ids_t;
                    const auto root = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };
                    bool reads = false;
                    for (int j = 0; j < GGML_MAX_SRC && !reads && !hosted; j++) {
                        const ggml_tensor * src = node->src[j];
                        reads = src && (root(src) == root(tp.ids_t) || root(src) == root(tp.weights_t));
                    }
                    if (reads) {
                        ggml_cuda_topk_moe_pending_flush(*cuda_ctx);
                    }
                }

                // the CPU rows of a hosted MoE block, before a node (or a fusion starting here)
                // reads the block's output. Only the weighting reads it; the fusions that contain it
                // start at it or, with the shared expert's gate, two nodes earlier (sigmoid, gated
                // product, weighting): a window of 3. A wider one would also hold a node that runs
                // before such a fusion (the gate's product) behind the CPU rows.
                constexpr int hosted_read_window = 3;
                // Tried (Oct 22, removed): while the merge waits for the CPU rows, its blocks read into the device's
                // caches the weights of the MUL_MATs that follow (in device memory, not the compute buffer; up to 8
                // ranges, a 4-byte load per 128-byte line, the flag polled between two turns over the grid). On a
                // bench, K2 and K3 of qwen4exp's hc boundary that follows (3.5 MB each, cold): 10.4 -> 4.8 and
                // 12.3 -> 6.6 us at 3 tokens (tests/hcbench/hcwarm.hip); in the model they stay at 7.8 and 10.6 us,
                // even with all 8 MiB read every layer (not understood yet), and the replay is 0.3 - 0.5 % slower.
                for (int k = i; k < std::min(i + hosted_read_window, cgraph->n_nodes); k++) {
                    const ggml_tensor * nk = cgraph->nodes[k];
                    if (nk->op == GGML_OP_MUL && ggml_cuda_moe_hosted_pending_merge_fusable(nk)) {
                        ggml_cuda_moe_weighted_reduction_match rm;
                        if (ggml_cuda_match_moe_weighted_reduction(cgraph, k, rm)) {
                            const int out_idx = k + rm.node_count - 1;
                            if (ggml_cuda_check_fusion_memory_ranges(cgraph, k, rm.node_count, &out_idx, 1)) {
                                continue; // moe_weighted_reduction at k will consume hosted merge / resident mask directly
                            }
                        }
                    }
                    ggml_cuda_moe_hosted_flush(*cuda_ctx, nk);
                }
                // computed by another kernel (the shared expert's gate, by the hosted MoE block's merge)
                if (cuda_ctx->absorbed.count(node)) {
                    written(i, i);
                    continue;
                }

                // rows written by the host after the launch (qwen4exp's PLE rows): a kernel waits for them
                if (ggml_cuda_host_rows_node(*cuda_ctx, node)) {
                    written(i, i);
                    continue;
                }

                // GGML_CUDA_MOE_RING_PREFILL: a prompt's MoE block of host weights by groups of experts (the scheduler
                // hosts every MoE block of a prompt in that mode); a context without the ring (the MTP draft) keeps its
                // hosted blocks
                if (ggml_cuda_moe_ring_takes(*cuda_ctx, node)) {
                    if (i == cuda_ctx->router_next && cuda_ctx->router_pending) {
                        ggml_cuda_router_flush(*cuda_ctx);   // the block reads the routing
                    }
                    int covered = ggml_cuda_moe_ring_block(*cuda_ctx, cgraph, i);
                    if (covered <= 0) {
                        covered = ggml_cuda_moe_block_grouped_host(*cuda_ctx, cgraph, i);
                    }
                    if (covered > 0) {
                        written(i, i + covered);
                        i += covered;
                        continue;
                    }
                }

                // weights in host memory: the scheduler left a MoE block of the cache on the GPU
                if (node->op == GGML_OP_MUL_MAT_ID && node->src[0]->buffer &&
                        !ggml_backend_buft_is_cuda(node->src[0]->buffer->buft)) {
                    if (i == cuda_ctx->router_next && cuda_ctx->router_pending) {
                        ggml_cuda_router_flush(*cuda_ctx);
                    }
                    int covered = ggml_cuda_nemochonk_prefill_block(*cuda_ctx, cgraph, i);
                    if (covered <= 0) {
                        covered = ggml_cuda_moe_hosted_block(*cuda_ctx, cgraph, i);
                    }
                    if (covered <= 0) {
                        GGML_ABORT("%s: MUL_MAT_ID with host weights outside a hosted MoE block (%s)", __func__, node->name);
                    }
                    written(i, i + covered);
                    i += covered;
                    continue;
                }

                // a recurrent state's gather left to the gated delta net or the cached ssm_conv that reads it, the
                // pooled keys' gather left to the lightning indexer
                // (only with fusions on: the cached ssm_conv that reads the conv state's rows is a fusion)
                if (node->op == GGML_OP_GET_ROWS && !ggml_cuda_fusion_disabled() &&
                        (ggml_cuda_gdn_absorbs_gather(cgraph, i) || ggml_cuda_conv_absorbs_gather(cgraph, i) ||
                         ggml_cuda_indexer_absorbs_gather(cgraph, i))) {
                    cuda_ctx->gdn_gathers.insert(node);
                    continue;
                }

                static const bool moe_grouped = getenv("GGML_CUDA_MOE_GROUPED") && atoi(getenv("GGML_CUDA_MOE_GROUPED")) > 0;
                if (moe_grouped && node->op == GGML_OP_MUL_MAT_ID) {
                    if (i == cuda_ctx->router_next && cuda_ctx->router_pending) {
                        ggml_cuda_router_flush(*cuda_ctx);   // the block reads the routing
                    }
                    const int covered = ggml_cuda_moe_block_grouped(*cuda_ctx, cgraph, i);
                    if (covered > 0) {
                        written(i, i + covered);
                        i += covered;
                        continue;
                    }
                }

                if (node->op == GGML_OP_MUL_MAT_ID && !ggml_cuda_fusion_disabled()) {
                    if (i == cuda_ctx->router_next && cuda_ctx->router_pending) {
                        ggml_cuda_router_flush(*cuda_ctx);
                    }
                    const int covered = ggml_cuda_moe_ungated_f16(*cuda_ctx, cgraph, i);
                    if (covered > 0) {
                        written(i, i + covered);
                        i += covered;
                        continue;
                    }
                }

                int nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i);
                if (i == cuda_ctx->router_next && cuda_ctx->router_pending) {
                    // only the deferred top-k leaves the router pending past the node that reads its logits
                    GGML_ASSERT(nodes_to_skip == 0 || cuda_ctx->topk_pending.logits == cuda_ctx->router_pending->data);
                    if (nodes_to_skip == 0) {
                        ggml_cuda_router_flush(*cuda_ctx);
                    }
                }

                if (nodes_to_skip != 0) {
                    written(i, i + nodes_to_skip);
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       ggml_backend_buft_is_cuda_mapped(node->buffer->buft) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        const bool mapped_embed_ok = (j == 0 && node->op == GGML_OP_GET_ROWS &&
                                ggml_backend_buffer_is_host(node->src[j]->buffer) &&
                                ggml_cuda_mapped_host_is_registered(node->src[j]->data));
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               ggml_backend_buft_is_cuda_mapped(node->src[j]->buffer->buft) ||
                               mapped_embed_ok ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                // a producer that writes the F16 image of its result for the cuBLAS products after it
                bool imaged = false;
                if (node->op == GGML_OP_DSV4_HC_PRE && node->src[GGML_SCHED_SCRATCH_SRC] != nullptr) {
                    const ggml_tensor * img_mm = nullptr;
                    const ggml_cuda_img img = ggml_cuda_f16_image_target(*cuda_ctx, cgraph, i, node, &img_mm, node->ne[0] % 32 == 0);
                    if (img.p) {
                        ggml_cuda_op_dsv4_hc_pre(*cuda_ctx, node, img);
                        ggml_cuda_f16_image_written(*cuda_ctx, img_mm, img);
                        imaged = true;
                    }
                }
                GGML_ASSERT(!(node->op == GGML_OP_SSM_CONV && (node->flags & GGML_TENSOR_FLAG_ROW_TAIL)) &&
                            "a conv whose output has a row tail, outside the cached conv that writes it");
                if ((node->flags & (GGML_TENSOR_FLAG_ELIDED | GGML_TENSOR_FLAG_HALF)) && !ggml_cuda_elided_rescued(cuda_ctx, node)) {
                    ggml_cuda_elided_rescue(cuda_ctx, cgraph, i);
                }
                bool ok = imaged || ggml_cuda_compute_forward(*cuda_ctx, node);
                written(i, i);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
            if (sm_active_idx >= 0) {
                if (sm_in_s1) {
                    CUDA_CHECK(cudaEventRecord(sm_ev_join, cuda_ctx->stream(cuda_ctx->device, 1)));
                    cuda_ctx->curr_stream_no = 0;
                }
                if (cuda_ctx->mk) {
                    ggml_cuda_mk_flush(cuda_ctx->mk, cuda_ctx->stream());
                }
                CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(cuda_ctx->device, 0), sm_ev_join, 0));
                cuda_ctx->q8_1_reuse.shared = false;
                sm_active_idx = -1;
            }
            if (side_end >= 0) {
                ggml_cuda_mk_flush(cuda_ctx->mk, cuda_ctx->stream());
                ggml_cuda_mk_side_end(cuda_ctx->mk, cuda_ctx->stream());
                cuda_ctx->curr_stream_no = 0;
            }
            if (cuda_ctx->mk) {
                ggml_cuda_mk_side_join(cuda_ctx->mk, cuda_ctx->stream());
                ggml_cuda_mk_flush(cuda_ctx->mk, cuda_ctx->stream());
                cuda_ctx->mk = nullptr;
            }
            ggml_cuda_moe_hosted_flush(*cuda_ctx, nullptr);
            ggml_cuda_topk_moe_pending_flush(*cuda_ctx);
            ggml_cuda_router_flush(*cuda_ctx);
            ggml_cuda_audit_step(cuda_ctx, cgraph, cgraph->n_nodes);
            if (depchain) {
                ggml_cuda_depchain_report(cgraph, units);
            }
        }

#ifdef USE_CUDA_GRAPH
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            if (graph->graph != nullptr) {
                CUDA_CHECK(cudaGraphDestroy(graph->graph));
                graph->graph = nullptr;
            }

            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph->graph));
            graph->split_wait = cuda_ctx->split_wait_captured;
            graph->moe_gpu_fast = cuda_ctx->moe_gpu_fast_captured;
            graph->moe_guest_only = cuda_ctx->moe_gpu_fast_captured && cuda_ctx->moe_guest_only_captured;
            graph->moe_nosplit = cuda_ctx->moe_nosplit_captured;
            graph->moe_all_resident = cuda_ctx->moe_all_resident_captured;
            ggml_cuda_moe_split_capture_end(cuda_ctx->device, graph);
            ggml_cuda_moe_hosted_capture_end(graph);
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph) {
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (graph->instance == nullptr) { // Create executable graph from captured graph.
            CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
#if defined(GGML_USE_HIP)
            graph->ao_sig = g_ggml_cuda_ao_sig;
#endif // defined(GGML_USE_HIP)
        }
        if (cuda_graph_update_required) { // Update graph executable
            ggml_cuda_graph_update_executable(cuda_ctx, graph_key);
        }
        // Launch graph (EXPERT SPLIT: the other cards' graphs recorded with it first)
        ggml_cuda_moe_split_graph_launch(cuda_ctx->device, graph);
        // its hosted MoE blocks served by the server thread (before the launch: it may itself wait for the device)
        ggml_cuda_moe_hosted_graph_launch(graph);
        if (graph->moe_gpu_fast) {
            ggml_cuda_moe_hosted_prepare_graph(cuda_ctx->device, cuda_ctx->stream(), graph->moe_nosplit, graph->moe_guest_only);
        }
        cuda_ctx->used_for_graph.store(true, std::memory_order_relaxed);
        CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
        cuda_ctx->split_wait_queued |= graph->split_wait;
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->graph == nullptr) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA || ggml_cuda_tp_same_gpu()) {
            if (!graph->disable_due_to_gpu_arch) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs (%s)\n", __func__,
                               ggml_cuda_tp_same_gpu() ? "LLAMA_TP_SAME_GPU=1" : "GPU architecture");
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH


static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    const bool same_gpu_turn = ggml_cuda_tp_same_gpu();
    if (same_gpu_turn) {
        ggml_cuda_tp_same_gpu_lock();
    }

    ggml_cuda_set_device(cuda_ctx->device);
    // the inputs' scatter (GGML_CUDA_H2D_ASYNC), before anything of this graph is queued or captured
    ggml_cuda_h2d_wait_pending(cuda_ctx);

    // a graph with a gated delta net after the deferred commits made apart (ggml_cuda_gdn_commit_async): it waits for
    // them, outside any capture
    ggml_cuda_gdn_commit_join(cuda_ctx->device, cuda_ctx->stream(), cgraph);

    // the q8_1 reuse buffer (ggml_cuda_q8_1_reuse): allocated here, never inside a graph capture;
    // 1 MiB holds the activations of up to 64 rows of 10240 (larger ones are not reused)
    if (!cuda_ctx->q8_1_reuse.buf) {
        const size_t size = GGML_CUDA_Q8_1_REUSE_BYTES;
        if (cudaMalloc((void **) &cuda_ctx->q8_1_reuse.buf, size) == cudaSuccess &&
                cudaMalloc((void **) &cuda_ctx->q8_1_out.buf, size) == cudaSuccess &&
                cudaMalloc((void **) &cuda_ctx->q8_1_out.count, size / sizeof(block_q8_1) * sizeof(unsigned)) == cudaSuccess &&
                ggml_cuda_memset_now(cuda_ctx->q8_1_out.count, 0, size / sizeof(block_q8_1) * sizeof(unsigned)) == cudaSuccess) {
            cuda_ctx->q8_1_reuse.size = size;
        } else {
            (void) cudaGetLastError();
            cuda_ctx->q8_1_reuse.buf = nullptr;
        }
    }

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    cuda_ctx->moe_nosplit = ggml_cuda_moe_nosplit_variant(cuda_ctx->device);
    graph_key = ggml_cuda_graph_get_key(cgraph, cuda_ctx->moe_nosplit);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->is_enabled()) {
        // a graph llama.cpp reused (same uid as the one captured) was found compatible then: its ~7000 nodes are not
        // walked again (~150 us of host time per verification step on an EPYC 7542, the GPU idle meanwhile)
        const bool same_graph = cgraph->uid != 0 && cgraph->uid == graph->uid;
        const bool graph_compatible = same_graph || ggml_cuda_graph_check_compability(*cuda_ctx, cgraph);
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                } else {
                    use_cuda_graph = true;
                    const bool res_changed = graph->moe_all_resident && !ggml_cuda_moe_hosted_is_all_resident(cuda_ctx->device);
                    cuda_graph_update_required = graph->instance == nullptr || res_changed;
                }
            }
        }
    }
#endif // USE_CUDA_GRAPH

    // F2.2 + Tier 2A: run Qwen4 HC repack FIRST so any actual Qwen4 HC weights are registered in
    // ggml_cuda_hc_repack_lookup before q8-planar converts the remaining dense Q8_0 weights in-place.
    if (!use_cuda_graph || cuda_graph_update_required) {
        ggml_cuda_qwen4_hc_prepare_repack(*cuda_ctx, cgraph);
        ggml_cuda_q8_planar_prepare(*cuda_ctx, cgraph);
        ggml_cuda_q4k_planar_prepare(*cuda_ctx, cgraph);
        ggml_cuda_quant_wmma_prepare(*cuda_ctx, cgraph);
    }

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        cuda_ctx->used_for_graph.store(true, std::memory_order_relaxed);
        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
        ggml_cuda_moe_split_capture_begin(cuda_ctx->device, cuda_ctx->cuda_graph(graph_key));
        ggml_cuda_moe_hosted_capture_begin(cuda_ctx->cuda_graph(graph_key));
    }

    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);

    if (same_gpu_turn) {
        if (!ggml_cuda_moe_hosted_wait((void *) cuda_ctx->stream(), nullptr, cuda_ctx->device)) {
            CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        }
        ggml_cuda_tp_same_gpu_unlock();
    }

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

// the scratch ggml_cuda_mul_mat(_id) takes for dst instead of pool memory, 0 if none; key: what it then
// holds (equal keys: nodes that can share the content, mmq's quantized activation)
static size_t ggml_cuda_mul_mat_scratch_size(const ggml_tensor * dst, int device, int64_t key[GGML_CUDA_MMQ_SCRATCH_KEY]) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int cc = ggml_cuda_info().devices[device].cc;
    if (dst->op == GGML_OP_MUL_MAT_ID) {
        if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
            return 0;
        }
        if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE &&
                (ggml_is_quantized(src0->type) ? dst->ne[2] <= ggml_cuda_mmid_mmvq_max(src0->type, cc) : GGML_CUDA_CC_IS_AMD(cc))) {
            return 0;
        }
        if (!ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/ src0->ne[2])) {
            return 0;
        }
        return ggml_cuda_mmq_scratch_size(dst, cc, key);
    }
    if (src0->type == GGML_TYPE_Q8_0 &&
            (ggml_cuda_q8_planar_lookup(device, src0->data, nullptr) || ggml_cuda_head_prune_planar(src0))) {
        return 0;
    }
    if (src0->type == GGML_TYPE_Q4_K && ggml_cuda_q4k_planar_lookup(device, src0->data, nullptr)) {
        return 0;
    }
    if (ggml_cuda_quant_wmma_planar_lookup(device, src0->data, nullptr) ||
            ggml_cuda_quant_wmma_decode_applies(cc, device, src0, src1, dst) ||
            ggml_cuda_quant_wmma_prefill_applies(cc, device, src0, src1, dst)) {
        return 0;
    }
    switch (ggml_cuda_mul_mat_get_path(src0, src1, dst, device)) {
        case GGML_CUDA_MM_MMQ:
            return ggml_cuda_mmq_scratch_size(dst, cc, key);
        case GGML_CUDA_MM_MMVQ: {
            // the quantized activation, when the q8_1 reuse buffer cannot hold it (prompt batches of the
            // MTP draft's 3D products); nothing to share
            const size_t need = ggml_nrows(src1) * GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING) * sizeof(block_q8_1)/QK8_1;
            if (need <= GGML_CUDA_Q8_1_REUSE_BYTES) {
                return 0;
            }
            for (int i = 0; i < GGML_CUDA_MMQ_SCRATCH_KEY; i++) {
                key[i] = 0;
            }
            key[0] = -(int64_t) (intptr_t) dst;
            return need;
        }
        case GGML_CUDA_MM_CUBLAS: {
            // the products converting the same activation the same way share one scratch (its image at offset 0)
            const ggml_type compute_type = ggml_cuda_cublas_compute_type(src0, src1, dst, cc);
            ggml_cuda_cublas_src1_key(src1, dst, compute_type, key);
            // the FP16 product in its place (BF16 weights of a prompt batch: the MoE router, the indexer's keys) decodes
            // its weight into the scratch and converts nothing else: the weight's size (2.5 MiB for the router, against
            // 192 at 32 768 tokens). GGML_CUDA_DENSE_F16_SCRATCH_SMALL=0: the hipBLAS layout
            static const bool small = !getenv("GGML_CUDA_DENSE_F16_SCRATCH_SMALL") || atoi(getenv("GGML_CUDA_DENSE_F16_SCRATCH_SMALL")) != 0;
            if (small && ggml_cuda_dense_f16_applies(cc, src0, src1, dst)) {
                return GGML_PAD((size_t) src0->ne[0] * (size_t) src0->ne[1] * sizeof(uint16_t), 256);
            }
            return ggml_cuda_cublas_scratch_get_layout(src0, src1, dst, compute_type, cc).size;
        }
        default:
            return 0;
    }
}

// The temporary memory of the matrix products (mmq's and mmvq's quantized activation, mmq's expert ids,
// cuBLAS's conversions), of the radix top-k and of flash attention comes from the compute buffer: the scheduler counts it in the reservation, where the pool
// kept the largest request of each size for good (~380 MiB at 8192-token ubatches). Consecutive mmq
// nodes that quantize the same activation the same way (q/k/v, gate and up, hc down and inject) share
// one scratch, filled by the first: as long as no node in between writes over that activation. The sharing continues
// into a graph that continues the previous one (params->continues: the scheduler's next split on this backend).
size_t ggml_cuda_moe_down_rows_gate_scratch(const ggml_tensor * gate, const ggml_tensor * down, int cc);   // mmq.cu
bool ggml_cuda_moe_block_outputs_elided(const ggml_tensor * down, int cc);                                 // mmq.cu

// The nodes of a hyper-connection write and the next read's norm and inject from the SCALE at i, as the producer kernel
// takes them (ggml_cuda_hc_producer_match), without its tests on the placement, not known when the graph is planned
static bool ggml_cuda_hc_producer_pattern(const ggml_cgraph * cgraph, const int i, int * k_mm) {
    if (i < 0 || i + 6 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * post = cgraph->nodes[i + 3], * rms = cgraph->nodes[i + 4], * mul = cgraph->nodes[i + 5];
    if (cgraph->nodes[i]->op != GGML_OP_SCALE || cgraph->nodes[i + 1]->op != GGML_OP_UNARY || cgraph->nodes[i + 2]->op != GGML_OP_SCALE ||
            post->op != GGML_OP_DSV4_HC_POST || rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rms->src[0] != post ||
            mul->src[0] != rms || mul->src[1] == rms || !post->src[1] || post->src[1]->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(post->src[1], post)) {
        return false;
    }
    int k = i + 6;
    while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
        k++;
    }
    const ggml_tensor * mm = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
    if (!mm || mm->op != GGML_OP_MUL_MAT || mm->ne[1] <= 8 || mm->src[0]->ne[1] != 4 || ggml_get_op_params_i32(mm, 3) != GGML_PREC_DEFAULT ||
            !mm->src[1] || mm->src[1]->view_src != mul || !ggml_cuda_rms_norm_mul_inject_supported(rms, mul, mm) ||
            !ggml_cuda_dsv4_hc_post_norm_supported(post, mul)) {
        return false;
    }
    *k_mm = k;
    return true;
}

static ggml_tensor * ggml_cuda_hc_gate_planned(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i);

// whether the batched Q8_0 product `down` does without its activation in memory, as far as the plan can tell: MMQ reads
// the q8_1 image, except of a repacked weight (ggml_cuda_hc_down_repacked), which the FP16 down alone can take. That one
// needs its rows and a scratch for the whole weight in FP16, and the planned scratch is never grown past the q8_1 image
static bool ggml_cuda_hc_down_planned(const ggml_backend_cuda_context * cuda_ctx, const ggml_tensor * down) {
    if (!ggml_cuda_qwen4_hc_may_repack(down->src[0])) {
        return true;
    }
    static const bool down16 = !getenv("GGML_CUDA_HC_DOWN16") || atoi(getenv("GGML_CUDA_HC_DOWN16")) != 0;
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    int64_t key[GGML_CUDA_MMQ_SCRATCH_KEY];
    return down16 && ggml_cuda_dense_f16_image_applies(cc, down->src[0], down->src[1], down) &&
        ggml_cuda_mul_mat_scratch_size(down, cuda_ctx->device, key) >= (size_t) down->src[0]->ne[0]*down->src[0]->ne[1]*sizeof(half);
}

// whether the readers of the normalized streams `mul` from `first` on are, as far as the plan can tell, those that leave
// them unwritten (ggml_cuda_hc_xn_lazy_ok): the inject at k_inject, batched Q8_0 products, and one mix, which its gate's
// kernel takes
static bool ggml_cuda_hc_mix_planned(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int first,
        const int k_inject, const ggml_tensor * mul) {
    bool mixed = false;
    for (int j = first; j < cgraph->n_nodes; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        bool reads = false;
        for (int s = 0; s < GGML_SCHED_ALIAS_SRC; s++) {
            reads = reads || (n->src[s] && (n->src[s] == mul || n->src[s]->view_src == mul));
        }
        if (j == k_inject || ggml_cuda_is_view_or_noop(n) || !reads) {
            continue;
        }
        if (n->op == GGML_OP_MUL_MAT && n->src[0]->type == GGML_TYPE_Q8_0 && n->ne[1] > 8 && ggml_cuda_hc_down_planned(cuda_ctx, n)) {
            continue;
        }
        // a BF16 down that reads the FP16 image (the only product then, ggml_cuda_hc_bf16_down)
        if (n->op == GGML_OP_MUL_MAT && n->src[0]->type == GGML_TYPE_BF16 && n == ggml_cuda_hc_bf16_down(cuda_ctx, cgraph, first, mul, k_inject)) {
            continue;
        }
        if (n->op != GGML_OP_DSV4_HC_PRE || mixed) {
            return false;
        }
        const ggml_tensor * gate = n->src[1] ? n->src[1]->view_src : nullptr;
        bool found = false;
        for (int g = j - 1; g >= std::max(first, j - 4) && !found; g--) {
            found = cgraph->nodes[g] == gate && ggml_cuda_hc_gate_planned(cuda_ctx, cgraph, g) == n;
        }
        if (!found) {
            return false;
        }
        mixed = true;
    }
    return mixed;
}

// The normalized streams of a hyper-connection read (the RMS_NORM at i and the MUL in its place, 1 280 MiB at 32 768
// tokens) that their producer will leave unwritten: the norm's scales and the FP16 image of the down product are all
// their memory holds (ggml_cuda_hc_down16), half of it and the scales are reserved (GGML_TENSOR_FLAG_HALF on both).
// GGML_CUDA_HC_XN_HALF=0: all of it
static bool ggml_cuda_hc_xn_planned(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i,
        const bool with_scratch = true) {
    static const bool on = (!getenv("GGML_CUDA_HC_XN_HALF") || atoi(getenv("GGML_CUDA_HC_XN_HALF")) != 0) &&
                           (!getenv("GGML_CUDA_HC_XN_LAZY") || atoi(getenv("GGML_CUDA_HC_XN_LAZY")) != 0);
    if (!on || ggml_cuda_fusion_disabled() || i + 3 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * rms = cgraph->nodes[i], * mul = cgraph->nodes[i + 1];
    if (rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || mul->src[0] != rms || mul->src[1] == rms || rms->type != GGML_TYPE_F32 ||
            rms->ne[1] != 4 || rms->ne[2] <= 256 || rms->ne[3] != 1 || !ggml_are_same_shape(rms, mul) || !ggml_is_contiguous(mul) ||
            rms->view_src || mul->view_src || ((rms->flags | mul->flags) & (GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_ALIAS))) {
        return false;
    }
    int k = i + 2;
    while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
        k++;
    }
    // the q8_1 image is written in the norm's scratch; a BF16 down's FP16 image needs none
    if (with_scratch && rms->src[GGML_SCHED_SCRATCH_SRC] == nullptr && !ggml_cuda_hc_bf16_down(cuda_ctx, cgraph, i + 2, mul, k)) {
        return false;
    }
    const ggml_tensor * mm = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
    if (!mm || mm->op != GGML_OP_MUL_MAT || mm->ne[1] <= 8 || mm->src[0]->ne[1] != 4 || ggml_get_op_params_i32(mm, 3) != GGML_PREC_DEFAULT ||
            !mm->src[1] || mm->src[1]->view_src != mul || !ggml_cuda_rms_norm_mul_inject_supported(rms, mul, mm)) {
        return false;
    }
    // the norm's own readers: the MUL only
    for (int j = i + 2; j < cgraph->n_nodes; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->view_src == rms) {
            return false;
        }
        for (int s = 0; s < GGML_SCHED_ALIAS_SRC; s++) {
            if (n->src[s] == rms) {
                return false;
            }
        }
    }
    return ggml_cuda_hc_mix_planned(cuda_ctx, cgraph, i + 2, k, mul);
}

// The scratch of the products of such streams (the RMS_NORM at i): their one batched product (the down) will read the FP16
// image in the streams' memory and decode its weight into the scratch (ggml_cuda_hc_down16), the q8_1 image (360 MiB at
// 32 768 tokens) is not written: the FP16 weight only is reserved (6 MiB), 0 if not so. GGML_CUDA_HC_SCRATCH_SMALL=0: the
// q8_1 image's size
static size_t ggml_cuda_hc_down16_planned_scratch(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool on = (!getenv("GGML_CUDA_HC_SCRATCH_SMALL") || atoi(getenv("GGML_CUDA_HC_SCRATCH_SMALL")) != 0) &&
                           (!getenv("GGML_CUDA_HC_DOWN16") || atoi(getenv("GGML_CUDA_HC_DOWN16")) != 0);
    if (!on || i < 0 || !ggml_cuda_hc_xn_planned(cuda_ctx, cgraph, i, false)) {
        return 0;
    }
    const ggml_tensor * mul = cgraph->nodes[i + 1];
    int k_inject = i + 2;
    while (k_inject < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k_inject])) {
        k_inject++;
    }
    const ggml_tensor * down = nullptr;
    for (int k = i + 2; k < cgraph->n_nodes; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (k == k_inject || ggml_cuda_is_view_or_noop(n) || n->op != GGML_OP_MUL_MAT || !n->src[1] || n->src[1]->view_src != mul) {
            continue;
        }
        if (down) {
            return 0;
        }
        down = n;
    }
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (!down || !ggml_cuda_dense_f16_image_applies(cc, down->src[0], down->src[1], down) ||
            down->src[1]->view_offs != 0 || ggml_nelements(down->src[1]) != ggml_nelements(mul)) {
        return 0;
    }
    return GGML_PAD((size_t) down->src[0]->ne[0] * (size_t) down->src[0]->ne[1] * sizeof(uint16_t), 256);
}

// The combined streams of a hyper-connection write (DSV4_HC_POST at i + 3, 1 280 MiB at 32 768 tokens) that the producer
// kernel will write as FP16 in the first half of their memory (ggml_cuda_hc_res16_ok, as far as the plan can tell): that
// half only is reserved (GGML_TENSOR_FLAG_HALF). GGML_CUDA_HC_RES_HALF=0: all of it
static bool ggml_cuda_hc_res16_planned(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool on = (!getenv("GGML_CUDA_HC_RES_HALF") || atoi(getenv("GGML_CUDA_HC_RES_HALF")) != 0) &&
                           (!getenv("GGML_CUDA_HC_RES16") || atoi(getenv("GGML_CUDA_HC_RES16")) != 0) &&
                           (!getenv("GGML_CUDA_HC_XN_LAZY") || atoi(getenv("GGML_CUDA_HC_XN_LAZY")) != 0);
    int k = -1;
    if (!on || ggml_cuda_fusion_disabled() || !ggml_cuda_hc_producer_pattern(cgraph, i, &k)) {
        return false;
    }
    // GGML_CUDA_HC_RES_HALF_LOG=1: why a site's streams are reserved in full
    static const bool why = getenv("GGML_CUDA_HC_RES_HALF_LOG") != nullptr;
    const auto no = [&](const char * reason, const ggml_tensor * t) {
        if (why && cgraph->nodes[i + 3]->ne[2] > 256) {
            GGML_LOG_INFO("hc streams %s reserved in full: %s (%s %s)\n", cgraph->nodes[i + 3]->name, reason,
                    t ? ggml_op_name(t->op) : "-", t ? t->name : "-");
        }
        return false;
    };
    const ggml_tensor * post = cgraph->nodes[i + 3], * mul = cgraph->nodes[i + 5];
    if (post->ne[1] != 4 || post->ne[2] <= 256 || post->type != GGML_TYPE_F32 || !ggml_is_contiguous(post) || post->view_src ||
            (post->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            (cgraph->nodes[i + 4]->src[GGML_SCHED_SCRATCH_SRC] == nullptr && !ggml_cuda_hc_bf16_down(cuda_ctx, cgraph, i + 6, mul, k))) {
        return no("its shape, an output or no scratch", post);
    }
    const auto reads = [](const ggml_tensor * n, const ggml_tensor * t) {
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (j != GGML_SCHED_SCRATCH_SRC && n->src[j] && (n->src[j] == t || n->src[j]->view_src == t)) {
                return true;
            }
        }
        return false;
    };
    // the streams' readers: the norm, then the next write as its residual, which the same kernel takes
    bool next = false;
    for (int j = i + 5; j < cgraph->n_nodes; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->view_src == post) {
            return no("a view of them", n);
        }
        if (!reads(n, post)) {
            continue;
        }
        int k2 = -1;
        if (next || n->op != GGML_OP_DSV4_HC_POST || n->src[1] != post || n->src[0] == post || !ggml_cuda_hc_producer_pattern(cgraph, j - 3, &k2)) {
            return no("another reader", n);
        }
        next = true;
    }
    if (!ggml_cuda_hc_mix_planned(cuda_ctx, cgraph, i + 6, k, mul)) {
        return no("the normalized streams' readers", mul);
    }
    const bool mixed = true;
    return next && mixed ? true : no(next ? "no mix" : "no next write", nullptr);
}

// The gate product of a hyper-connection read (qwen4exp, W_up lo, [4 n_embd, T]: 1 280 MiB at 32 768 tokens) when the
// gate + mix kernel takes it (ggml_cuda_hc_upmix_match without its tests on the placement, which is not known yet): no
// kernel writes it, the gate stays in the accumulators. Its mix, or nullptr. GGML_CUDA_HC_GATE_ELIDE=0: allocated
static ggml_tensor * ggml_cuda_hc_gate_planned(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (ggml_cuda_fusion_disabled() || node->op != GGML_OP_MUL_MAT || (node->flags & GGML_TENSOR_FLAG_OUTPUT) || i + 2 >= cgraph->n_nodes) {
        return nullptr;
    }
    int k = i + 1;
    while (k < cgraph->n_nodes && k < i + 4 && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
        k++;
    }
    ggml_tensor * pre = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
    if (!pre || pre->op != GGML_OP_DSV4_HC_PRE || k == i + 1 || !pre->src[1] || pre->src[1]->view_src != node ||
            !ggml_cuda_hc_upmix_supported(ggml_cuda_info().devices[cuda_ctx->device].cc, node, pre)) {
        return nullptr;
    }
    int nodes[4];
    enum ggml_op ops[4];
    int n = 0;
    for (int j = i; j <= k; j++) {
        nodes[n] = j;
        ops[n++] = cgraph->nodes[j]->op;
    }
    return ggml_can_fuse_subgraph_ext(cgraph, nodes, n, ops, &k, 1) ? pre : nullptr;
}

static ggml_tensor * ggml_cuda_hc_gate_unwritten(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool on = !getenv("GGML_CUDA_HC_GATE_ELIDE") || atoi(getenv("GGML_CUDA_HC_GATE_ELIDE")) != 0;
    return on ? ggml_cuda_hc_gate_planned(cuda_ctx, cgraph, i) : nullptr;
}

static void ggml_cuda_add_mmq_scratch(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph,
        ggml_backend_graph_optimize_params * params) {
    if (params->add_scratch == nullptr) {
        return;
    }
    const auto root = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };

    std::vector<ggml_tensor *> group;
    int64_t group_key[GGML_CUDA_MMQ_SCRATCH_KEY];
    size_t  group_size = 0;
    const ggml_tensor * group_src1 = nullptr;
    // the previous graph's last group, still usable by this graph's first nodes
    bool carry = params->continues && cuda_ctx->mmq_carry_scratch != nullptr;
    if (params->continues) {
        cuda_ctx->mmq_continues.insert(cgraph);
    } else {
        cuda_ctx->mmq_continues.erase(cgraph);
    }
    // the producer of a cuBLAS group's activation that can write its F16 image (ggml_cuda_f16_image_target): a fused
    // RMS_NORM + MUL right before; it takes the group's scratch as its own source, so that ggml-alloc keeps it from it on
    std::unordered_map<const ggml_tensor *, int> node_pos;
    if (ggml_cuda_f16_image_enabled()) {
        for (int i = 0; i < cgraph->n_nodes; i++) {
            node_pos[cgraph->nodes[i]] = i;
        }
    }
    // or the hyper-connections' DSV4_HC_PRE; no further than the run-time search looks (ggml_cuda_f16_image_target),
    // and no MoE block or attention in between (the scratch would be live over their peak)
    const auto image_producer = [&](const ggml_tensor * first) -> ggml_tensor * {
        if (node_pos.empty() || group_src1 == nullptr || !ggml_cuda_f16_image_product(first, group_src1, cuda_ctx->device)) {
            return nullptr;
        }
        const auto it = node_pos.find(group_src1);
        const auto it_first = node_pos.find(first);
        if (it == node_pos.end() || it_first == node_pos.end() || it->second < 1) {
            return nullptr;
        }
        ggml_tensor * producer = nullptr;
        int           p_pos    = -1;
        if (group_src1->op == GGML_OP_MUL) {
            ggml_tensor * norm = cgraph->nodes[it->second - 1];
            if (norm->op == GGML_OP_RMS_NORM && (group_src1->src[0] == norm || group_src1->src[1] == norm)) {
                producer = norm;
                p_pos    = it->second - 1;
            }
            // rms_norm(x) * w * sigmoid(gate) (the GDN's gated norm, one kernel): the RMS_NORM under the MUL by w
            for (int k = 0; k < 2 && producer == nullptr; k++) {
                const ggml_tensor * mul_w = group_src1->src[k];
                const ggml_tensor * sig   = group_src1->src[1 - k];
                if (mul_w && sig && mul_w->op == GGML_OP_MUL && sig->op == GGML_OP_UNARY &&
                        ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID) {
                    for (int l = 0; l < 2 && producer == nullptr; l++) {
                        ggml_tensor * norm = mul_w->src[l];
                        const auto itn = norm ? node_pos.find(norm) : node_pos.end();
                        if (itn != node_pos.end() && norm->op == GGML_OP_RMS_NORM && it->second - itn->second <= 8) {
                            producer = norm;
                            p_pos    = itn->second;
                        }
                    }
                }
            }
        } else if (group_src1->op == GGML_OP_DSV4_HC_PRE) {
            producer = cgraph->nodes[it->second];
            p_pos    = it->second;
        }
        if (producer == nullptr || producer->src[GGML_SCHED_SCRATCH_SRC] != nullptr || it_first->second - p_pos > 16) {
            return nullptr;
        }
        for (int k = p_pos + 1; k < it_first->second; k++) {
            const ggml_op op = cgraph->nodes[k]->op;
            if (op == GGML_OP_MUL_MAT_ID || op == GGML_OP_FLASH_ATTN_EXT || op == GGML_OP_GATED_DELTA_NET) {
                return nullptr;
            }
        }
        return producer;
    };
    const auto flush = [&]() {
        if (!group.empty()) {
            if (ggml_tensor * producer = image_producer(group[0])) {
                group.push_back(producer);
            }
            params->add_scratch(params->user_data, group.data(), (int) group.size(), group_size);
            group.clear();
        }
    };

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        int64_t key[GGML_CUDA_MMQ_SCRATCH_KEY];
        size_t  need = 0;
        if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->src[GGML_SCHED_SCRATCH_SRC] == nullptr) {
            const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
            const bool ungated_f16_node = node->op == GGML_OP_MUL_MAT_ID && !ggml_cuda_fusion_disabled() && (
                    ggml_cuda_moe_ungated_f16_match(cgraph, i, cc) ||
                    ggml_cuda_moe_ungated_f16_host_match(cgraph, i, cc) ||
                    (i >= 6 && (ggml_cuda_moe_ungated_f16_match(cgraph, i - 6, cc) ||
                                ggml_cuda_moe_ungated_f16_host_match(cgraph, i - 6, cc))) ||
                    (i >= 3 && (ggml_cuda_moe_ungated_f16_match(cgraph, i - 3, cc) ||
                                ggml_cuda_moe_ungated_f16_host_match(cgraph, i - 3, cc))));
            // nothing for a product of no rows (the last layer's of a batch with no output: 6.2 and 12.5 MiB reserved)
            need = (ungated_f16_node || ggml_nelements(node) == 0) ? 0 : ggml_cuda_mul_mat_scratch_size(node, cuda_ctx->device, key);
            // the gate of a prompt's MoE block whose summed down computes its rows apart: its scratch holds some of them
            for (int k = i + 1; need > 0 && node->op == GGML_OP_MUL_MAT_ID && k < cgraph->n_nodes && k <= i + 8; k++) {
                need = std::max(need, ggml_cuda_moe_down_rows_gate_scratch(node, cgraph->nodes[k], ggml_cuda_info().devices[cuda_ctx->device].cc));
            }
            // the gate of a hyper-connection read its mix's kernel takes: not allocated (GGML_TENSOR_FLAG_ELIDED), and its
            // scratch is the kernel's (lo as FP16), not the quantized activation of a product that does not run
            // the products of hyper-connection streams left unwritten, whose down reads an FP16 image: its weight only
            if (node->op == GGML_OP_MUL_MAT && need > 0 && node->src[1] && node->src[1]->view_src &&
                    node->src[1]->view_src->op == GGML_OP_MUL) {
                for (int j = i - 1; j >= 1 && j >= i - 16; j--) {
                    if (cgraph->nodes[j] == node->src[1]->view_src) {
                        const size_t small = ggml_cuda_hc_down16_planned_scratch(cuda_ctx, cgraph, j - 1);
                        if (small > 0 && small < need) {
                            need = small;
                        }
                        break;
                    }
                }
            }
            if (node->op == GGML_OP_MUL_MAT) {
                if (const ggml_tensor * pre = ggml_cuda_hc_gate_unwritten(cuda_ctx, cgraph, i)) {
                    node->flags |= GGML_TENSOR_FLAG_ELIDED;
                    // lo as FP16 when the kernel reads it so, else none (2 MiB a layer never written at 4096 tokens)
                    const size_t lo16 = ggml_cuda_hc_upmix_scratch_size(node, pre);
                    need = lo16 > 0 ? GGML_PAD(lo16, 256) : 0;
                    for (int k = 0; k < GGML_CUDA_MMQ_SCRATCH_KEY; k++) {
                        key[k] = 0;
                    }
                    key[0] = -(int64_t) (intptr_t) node;
                } else {
                    node->flags &= ~GGML_TENSOR_FLAG_ELIDED;
                }
            }
        } else if (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[GGML_SCHED_SCRATCH_SRC] == nullptr) {
            ggml_cuda_set_device(cuda_ctx->device);
            need = ggml_cuda_flash_attn_ext_scratch_size(*cuda_ctx, node);
            for (int k = 0; k < GGML_CUDA_MMQ_SCRATCH_KEY; k++) {
                key[k] = 0;
            }
            key[0] = -(int64_t) (intptr_t) node;
        } else if (node->op == GGML_OP_QSA_DECODE && node->src[GGML_SCHED_SCRATCH_SRC] == nullptr) {
            ggml_cuda_set_device(cuda_ctx->device);
            need = ggml_cuda_qsa_decode_scratch_size(*cuda_ctx, node);
            for (int k = 0; k < GGML_CUDA_MMQ_SCRATCH_KEY; k++) {
                key[k] = 0;
            }
            key[0] = -(int64_t) (intptr_t) node;
        } else if (node->op == GGML_OP_TOP_K && node->src[GGML_SCHED_SCRATCH_SRC] == nullptr) {
            need = ggml_cuda_top_k_scratch_size(node);
            for (int k = 0; k < GGML_CUDA_MMQ_SCRATCH_KEY; k++) {
                key[k] = 0;
            }
            key[0] = -(int64_t) (intptr_t) node;
        } else if (node->op == GGML_OP_LIGHTNING_INDEXER && node->src[GGML_SCHED_SCRATCH_SRC] == nullptr &&
                   ggml_cuda_lightning_indexer_scratch_size(node) > 0) {
            // the fused top-k's candidates: its own, as the delta rule's below
            need = ggml_cuda_lightning_indexer_scratch_size(node);
            for (int k = 0; k < GGML_CUDA_MMQ_SCRATCH_KEY; k++) {
                key[k] = 0;
            }
            key[0] = -(int64_t) (intptr_t) node;
            if (!group.empty()) {
                params->add_scratch(params->user_data, &node, 1, need);
                continue;
            }
        } else if (node->op == GGML_OP_GATED_DELTA_NET && node->src[GGML_SCHED_SCRATCH_SRC] == nullptr &&
                   ggml_cuda_gdn_wmma_usable(node)) {
            need = ggml_cuda_gdn_wmma_scratch_size(node->src[2]->ne[2], node->src[2]->ne[1]);
            for (int k = 0; k < GGML_CUDA_MMQ_SCRATCH_KEY; k++) {
                key[k] = 0;
            }
            key[0] = -(int64_t) (intptr_t) node;
            // its scratch is its own and it writes no product's activation: the open group goes on past it (qwen4exp's
            // z, the gated norm's projection computed after the delta rule, reads the activation qkv quantized)
            if (need > 0 && !group.empty()) {
                params->add_scratch(params->user_data, &node, 1, need);
                continue;
            }
        }
        if (need > 0 && carry && group.empty() && need <= cuda_ctx->mmq_carry_size &&
                memcmp(key, cuda_ctx->mmq_carry_key, sizeof(key)) == 0) {
            node->src[GGML_SCHED_SCRATCH_SRC] = cuda_ctx->mmq_carry_scratch;
            continue;
        }
        if (need > 0) {
            carry = false;
        } else if (carry && cuda_ctx->mmq_carry_src1 && !ggml_cuda_is_view_or_noop(node) && root(node) == cuda_ctx->mmq_carry_src1) {
            carry = false;
        }
        if (need > 0) {
            if (!group.empty() && memcmp(key, group_key, sizeof(key)) == 0) {
                group.push_back(node);
                group_size = std::max(group_size, need);
                continue;
            }
            flush();
            group.push_back(node);
            memcpy(group_key, key, sizeof(key));
            group_size = need;
            group_src1 = node->src[1] ? root(node->src[1]) : nullptr;
            continue;
        }
        // a node that writes into the activation's memory (an op whose result is a view of it) ends the sharing
        if (!group.empty() && group_src1 && !ggml_cuda_is_view_or_noop(node) && root(node) == group_src1) {
            flush();
        }
    }
    if (!group.empty()) {
        ggml_tensor * first = group[0];
        flush();
        cuda_ctx->mmq_carry_scratch = first->src[GGML_SCHED_SCRATCH_SRC];
        memcpy(cuda_ctx->mmq_carry_key, group_key, sizeof(group_key));
        cuda_ctx->mmq_carry_size = group_size;
        cuda_ctx->mmq_carry_src1 = group_src1;
    } else if (!carry) {
        cuda_ctx->mmq_carry_scratch = nullptr;
    }
    // the scratch of an unwritten hc gate is read by the kernel while it writes the mix: alive until the mix
    // so is the gate's weight when it is not a resident weight: the copy of a weight left on the host (-ngl 0 or --fit
    // keeping layers on the CPU, the product offloaded) is a split input that ggml-alloc frees after the product, and the
    // mix was placed over it (#70: Qwen4-35B-A3B, -ngl 0, a ubatch of 9 212 tokens, the answer '3333...')
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_MUL_MAT) {
            continue;
        }
        if ((node->flags & GGML_TENSOR_FLAG_ELIDED) && node->src[GGML_SCHED_SCRATCH_SRC] != nullptr) {
            if (ggml_tensor * pre = ggml_cuda_hc_gate_unwritten(cuda_ctx, cgraph, i)) {
                params->add_alloc_dep(params->user_data, node->src[GGML_SCHED_SCRATCH_SRC], pre);
            }
        }
        // and so is lo when no node of this graph writes it (the down computed on the CPU, or in an earlier split): an input
        // of the split, dead after the product too (the run-time test refused the kernel at the last layer, and the gate
        // was computed after all outside the compute buffer)
        if (ggml_tensor * pre = ggml_cuda_hc_gate_planned(cuda_ctx, cgraph, i)) {
            ggml_tensor * w = node->src[0], * lo = node->src[1];
            if (!(w->buffer && ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) {
                params->add_alloc_dep(params->user_data, w, pre);
            }
            bool lo_in = false;
            for (int j = i - 1; !lo_in && j >= 0; j--) {
                lo_in = cgraph->nodes[j] == (lo->view_src ? lo->view_src : lo);
            }
            if (!lo_in) {
                params->add_alloc_dep(params->user_data, lo, pre);
            }
        }
    }
}

// The tensor whose memory a prompt batch's conv output takes (GGML_TENSOR_FLAG_ALIAS, GGML_CUDA_CONV_ALIAS=0: none), the
// conv's node and its output (the SiLU over it): the new tokens x of the window cc (a transposed view of it), 40 KiB a
// token for qwen4exp's gated delta net, when the window is its only reader. The cached conv then writes over the
// tokens it reads, and the input and the output no longer live side by side at the peak of a prompt's compute buffer.
// The outputs of the tokens another chunk still reads go to rows after the batch's (GGML_TENSOR_FLAG_ROW_TAIL, no
// copy): only when everything that reads the output knows those rows, decided here once for the conv and its readers
// - the conv's own l2 norm of q and k, and the chunked gated delta rule that reads v (RDNA3)
static ggml_tensor * ggml_cuda_conv_alias_root(const ggml_cgraph * cgraph, int ci, ggml_tensor ** ssm_out, ggml_tensor ** conv_out,
        ggml_tensor ** gdn_out) {
#ifdef GGML_USE_HIP
    static const bool on = (!getenv("GGML_CUDA_CONV_ALIAS") || atoi(getenv("GGML_CUDA_CONV_ALIAS")) != 0) &&
                           (!getenv("GGML_CUDA_CONV_WINDOW_ELIDE") || atoi(getenv("GGML_CUDA_CONV_WINDOW_ELIDE")) != 0);
    ggml_tensor * cc = cgraph->nodes[ci];
    if (!on || ggml_cuda_fusion_disabled() || cc->op != GGML_OP_CONCAT || (cc->flags & GGML_TENSOR_FLAG_OUTPUT) || !cc->src[1] ||
            cc->src[1]->ne[0] <= GGML_CUDA_SSM_CONV_CACHED_MAX_T || cc->src[1]->ne[2] != 1) {
        return nullptr;
    }
    ggml_cuda_conv_cached_match m;
    if (!ggml_cuda_match_conv_cached(cgraph, ci, m, true, true)) {
        return nullptr;
    }
    const int sc_idx = ggml_cuda_match_conv_l2_norm(cgraph, m.last, m.out);
    if (sc_idx < 0 || (m.out->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return nullptr;
    }
    const ggml_tensor * x = cc->src[1];
    ggml_tensor * root = x->view_src;
    const int64_t n_ch = x->ne[1], n_t = x->ne[0];
    if (root == nullptr || root->view_src != nullptr || root->type != GGML_TYPE_F32 || root->buffer != nullptr ||
            (root->flags & (GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_INPUT)) || x->view_offs != 0 ||
            x->nb[1] != sizeof(float) || x->nb[0] != (size_t) n_ch * sizeof(float) || ggml_nelements(root) != n_ch * n_t ||
            root->ne[0] != n_ch || root->ne[1] != n_t || m.out->ne[0] != n_ch || m.out->ne[1] != n_t) {
        return nullptr;
    }
    ggml_tensor * ssm = nullptr, * gdn = nullptr;
    bool root_in = false;
    for (int k = 0; k < cgraph->n_nodes; k++) {
        ggml_tensor * n = cgraph->nodes[k];
        root_in = root_in || n == root;
        if (n->op == GGML_OP_SSM_CONV && n->src[0] == cc) {
            ssm = n;
        }
        const bool x_view   = n == cc || n->view_src == root;                                  // the window, the views it reads x through
        const bool out_view = n->view_src == m.out && ggml_cuda_is_view_or_noop(n);            // q, k and v of the output
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            const ggml_tensor * src = n->src[s];
            if (src == nullptr || s == GGML_SCHED_SCRATCH_SRC || (s == GGML_SCHED_ALIAS_SRC && (n->flags & GGML_TENSOR_FLAG_ALIAS))) {
                continue;
            }
            if ((src == root || src->view_src == root) && !x_view) {
                return nullptr;   // another reader of x
            }
            if (k > m.last && (src == m.out || src->view_src == m.out) && !out_view) {
                // a reader of the output: the l2 norm the conv computes, or the chunked delta rule through its v
                if (k == sc_idx - 1) {
                    continue;
                }
                if (n->op != GGML_OP_GATED_DELTA_NET || s != 2 || !ggml_cuda_gdn_wmma_usable(n)) {
                    return nullptr;
                }
                gdn = n;
            }
        }
    }
    if (!root_in || !gdn || ssm == nullptr || ggml_nbytes(root) != ggml_nbytes(ssm) || ggml_nbytes(root) != ggml_nbytes(m.out) ||
            (ssm->src[GGML_SCHED_ALIAS_SRC] != nullptr && !(ssm->flags & GGML_TENSOR_FLAG_ALIAS))) {
        return nullptr;
    }
    *ssm_out  = ssm;
    *conv_out = m.out;
    *gdn_out  = gdn;
    return root;
#else
    GGML_UNUSED_VARS(cgraph, ci, ssm_out, conv_out, gdn_out);
    return nullptr;
#endif
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));

    // not with GGML_CUDA_GRAPH_OPT: it reorders the nodes onto concurrent streams below
    static const bool graph_opt = getenv("GGML_CUDA_GRAPH_OPT") != nullptr && atoi(getenv("GGML_CUDA_GRAPH_OPT")) == 1;
    static const bool no_mmq_scratch = getenv("GGML_CUDA_SCRATCH") != nullptr && atoi(getenv("GGML_CUDA_SCRATCH")) == 0;

    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    if (!disable_fusion) {
        // the gated hc_post + RMS_NORM + MUL (+ the inject product) kernel reads the block output, the residual and the
        // raw gate while writing the new residual, the normalized streams and the inject: kept alive until its last node,
        // so that ggml-alloc does not give their memory to those outputs (it did at most boundaries of the second prompt
        // batch with LLAMA_MOE_DOWN_SUM, refusing the fusion)
        // only tensors computed by this graph's nodes or by an earlier split's, not yet placed: an input (the first
        // boundary's residual, the MTP draft's states from the main model, a copy from another backend) is the
        // scheduler's to copy and keep. The graph is optimized split by split: the residual of a split's first boundary
        // is the previous split's last combine, placed by the same ggml-alloc, which gave its memory to the inject at the
        // 8k prompt of Qwen4 UD-Q3_K_XL (RTX 3090, 22 Dec.: hc_combine-38 under hc_inject-39, the fusion refused, the
        // normalized streams reserved at half computed whole outside the buffer, out of memory)
        std::unordered_set<const ggml_tensor *> computed;
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            computed.insert(cgraph->nodes[i]);
        }
        const auto keep = [&](ggml_tensor * t, ggml_tensor * until) {
            const ggml_tensor * base = t->view_src ? t->view_src : t;
            if (computed.count(base) || (base->op != GGML_OP_NONE && base->buffer == nullptr && base->data == nullptr &&
                                         !(base->flags & GGML_TENSOR_FLAG_INPUT))) {
                params->add_alloc_dep(params->user_data, t, until);
            }
        };
        // GGML_CUDA_MOE_SHEXP_STREAM=1: the nodes between a hosted MoE block and the first reader of its output
        // (the shared expert) run on a second stream from the block's publication (moe-cache.cu): what the block's kernels
        // read or write meanwhile (glu, the activations, the ids and the routing they come from) is kept alive until that
        // reader, ggml-alloc would give their memory to those nodes
        static const bool shexp_stream = getenv("GGML_CUDA_MOE_SHEXP_STREAM") && atoi(getenv("GGML_CUDA_MOE_SHEXP_STREAM")) != 0;
        for (int i = 0; shexp_stream && i + 4 < cgraph->n_nodes; ++i) {
            ggml_tensor * n0 = cgraph->nodes[i], * n1 = cgraph->nodes[i + 1], * glu = cgraph->nodes[i + 2], * down = cgraph->nodes[i + 3];
            int after = i + 4;
            bool matched = false;
            int ungated_skip = 6;
            if (n0->op == GGML_OP_MUL_MAT_ID && n1->op == GGML_OP_MUL_MAT_ID && glu->op == GGML_OP_GLU &&
                    down->op == GGML_OP_MUL_MAT_ID && down->src[1] == glu && n0->src[2] &&
                    n0->src[2]->ne[1] <= 32) {
                matched = true;
            } else if (ggml_cuda_nemochonk_match_ungated_moe(cgraph, i, &n0, &down, nullptr, &ungated_skip) &&
                    n0->src[2] && n0->src[2]->ne[1] <= 32) {
                glu = n0;
                after = i + 1 + ungated_skip;
                matched = true;
            }
            if (!matched) {
                continue;
            }
            for (int k = after; k < std::min(after + 48, cgraph->n_nodes); k++) {
                ggml_tensor * node = cgraph->nodes[k];
                bool reads = false;
                for (int j = 0; j < GGML_MAX_SRC && !reads; j++) {
                    const ggml_tensor * src = node->src[j];
                    reads = src && (src == down || src->view_src == down);
                }
                if (reads) {
                    if (k > after) {
                        keep(glu, node);
                        keep(n0->src[1], node);
                        if (after == i + 7 && after + 6 < k && cgraph->nodes[after]->op == GGML_OP_MUL_MAT) {
                            keep(cgraph->nodes[after]->src[1], node);
                            keep(cgraph->nodes[after], node);
                        }
                        // the ids and their ancestors (top-k, softmax, the router's logits), read by the publication
                        std::vector<ggml_tensor *> todo = { n0->src[2] };
                        for (int d = 0; d < 5 && !todo.empty(); d++) {
                            std::vector<ggml_tensor *> next;
                            for (ggml_tensor * t : todo) {
                                keep(t, node);
                                ggml_tensor * b = t->view_src ? t->view_src : t;
                                for (int j = 0; j < GGML_MAX_SRC; j++) {
                                    if (b->src[j] && b->src[j]->op != GGML_OP_NONE) {
                                        next.push_back(b->src[j]);
                                    }
                                }
                            }
                            todo.swap(next);
                        }
                    }
                    break;
                }
            }
        }
        for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
            ggml_tensor * post = cgraph->nodes[i + 3];
            ggml_tensor * rms  = cgraph->nodes[i + 4];
            ggml_tensor * mul  = cgraph->nodes[i + 5];
            if (cgraph->nodes[i]->op != GGML_OP_SCALE || cgraph->nodes[i + 1]->op != GGML_OP_UNARY ||
                    cgraph->nodes[i + 2]->op != GGML_OP_SCALE || post->op != GGML_OP_DSV4_HC_POST || rms->op != GGML_OP_RMS_NORM ||
                    mul->op != GGML_OP_MUL || rms->src[0] != post || mul->src[0] != rms) {
                continue;
            }
            int k = i + 6;
            while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                k++;
            }
            ggml_tensor * until = k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_MUL_MAT ? cgraph->nodes[k] : mul;
            keep(post->src[0], until);
            keep(post->src[1], until);   // the residual: otherwise partly under them
            keep(cgraph->nodes[i]->src[0], until);
        }
        // the gate + mix kernel (ggml_cuda_hc_upmix_match) reads the gate product's activation while it writes the mix:
        // kept alive until the mix. ggml-alloc, which sees it dead once the product has read it, placed the mix over it
        // in most layers of qwen4exp's prompt graph (and in the MTP draft's), and the kernel read rows already overwritten
        for (int i = 0; i + 2 < cgraph->n_nodes; ++i) {
            ggml_tensor * mm = cgraph->nodes[i];
            if (mm->op != GGML_OP_MUL_MAT) {
                continue;
            }
            int k = i + 1;
            while (k < cgraph->n_nodes && k < i + 4 && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                k++;
            }
            ggml_tensor * pre = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
            if (pre && pre->op == GGML_OP_DSV4_HC_PRE && k > i + 1 && pre->src[1] && pre->src[1]->view_src == mm && mm->src[1]) {
                keep(mm->src[1], pre);
            }
        }
    }
    if (ggml_cuda_side_enabled()) {
        // GGML_CUDA_SIDE (trial): the tiny products of a layer input (at most 64 rows: the GDN's beta and alpha) moved
        // before its big ones, so that they start the side group (ggml_cuda_side_group)
        const auto is_view = [](const ggml_tensor * t) {
            return t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
        };
        const auto prod = [](const ggml_tensor * t, const ggml_tensor * x) {
            return t->op == GGML_OP_MUL_MAT && t->src[1] == x;
        };
        const auto tiny = [&](const ggml_tensor * t, const ggml_tensor * x) {
            return prod(t, x) && t->ne[0] <= 64 &&
                   (t->src[0]->type == GGML_TYPE_BF16 || t->src[0]->type == GGML_TYPE_F16 || t->src[0]->type == GGML_TYPE_F32);
        };
        const auto view_of = [&](const ggml_tensor * t, int lo, int hi) {
            if (!is_view(t)) {
                return false;
            }
            for (int k = lo; k < hi; k++) {
                if (t->src[0] == cgraph->nodes[k]) {
                    return true;
                }
            }
            return false;
        };
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * p = cgraph->nodes[i];
            const ggml_tensor * x = p->src[1];
            if (p->op != GGML_OP_MUL_MAT || !x || x->type != GGML_TYPE_F32 || x->ne[1] > 8 || x->ne[2] != 1 || p->ne[0] < 2048) {
                continue;
            }
            int s = i + 1;
            while (s < cgraph->n_nodes && s < i + 12 && !tiny(cgraph->nodes[s], x) &&
                   ((prod(cgraph->nodes[s], x) && cgraph->nodes[s]->ne[0] >= 2048) || view_of(cgraph->nodes[s], i, s))) {
                s++;
            }
            if (s >= cgraph->n_nodes || !tiny(cgraph->nodes[s], x)) {
                continue;
            }
            int e = s + 1;
            while (e < cgraph->n_nodes && (tiny(cgraph->nodes[e], x) || view_of(cgraph->nodes[e], s, e))) {
                e++;
            }
            std::rotate(cgraph->nodes + i, cgraph->nodes + s, cgraph->nodes + e);
            i = e - 1;
        }
        // a side group's nodes and what they read kept alive until the first node that reads what it writes: ggml-alloc
        // would give their memory to the big products' nodes meanwhile, which would then wait for the side
        std::unordered_set<const ggml_tensor *> computed;
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            computed.insert(cgraph->nodes[i]);
        }
        const auto base = [](const ggml_tensor * t) {
            while (t->view_src) {
                t = t->view_src;
            }
            return t;
        };
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const int end = ggml_cuda_side_group(cgraph, i);
            if (end <= i) {
                continue;
            }
            std::unordered_set<const ggml_tensor *> bases;
            for (int k = i; k < end; k++) {
                bases.insert(base(cgraph->nodes[k]));
            }
            int j = end;
            for (; j < cgraph->n_nodes; j++) {
                const ggml_tensor * n = cgraph->nodes[j];
                if (is_view(n) || n->op == GGML_OP_NONE) {
                    continue;
                }
                bool reads = false;
                for (int k = 0; k < GGML_MAX_SRC && !reads; k++) {
                    reads = n->src[k] && bases.count(base(n->src[k]));
                }
                if (reads) {
                    break;
                }
            }
            if (j < cgraph->n_nodes) {
                for (int k = i; k < end; k++) {
                    ggml_tensor * n = cgraph->nodes[k];
                    if (computed.count(base(n))) {
                        params->add_alloc_dep(params->user_data, n, cgraph->nodes[j]);
                    }
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        if (n->src[s] && computed.count(base(n->src[s]))) {
                            params->add_alloc_dep(params->user_data, n->src[s], cgraph->nodes[j]);
                        }
                    }
                }
            }
            i = end - 1;
        }
    }
    if (!disable_fusion) {
        ggml_cuda_qwen4_hc_alloc_deps(cgraph, params->add_alloc_dep, params->user_data);
        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
        ggml_cuda_set_device(cuda_ctx->device);
        for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
                if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                    break;
                }
                if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                    continue;
                }
                // Group both outputs before allocation so the shared result cannot alias intervening nodes.
                std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
                ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
                params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
                params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
                i += 5;
                break;
            }
        }
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            // the l2 norm of q and k right after the cached conv (computed by the conv's kernel): the conv's inputs
            // (window, new tokens) live until the norm's last node, which is never placed over them. Not the window
            // (the CONCAT) itself: the cached conv reads its sources (the state rows, the new tokens), never it; kept, its
            // 373 MiB at a 9536-token ubatch were the peak of the GDN layers
            if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM && i + 1 < cgraph->n_nodes) {
                const ggml_tensor * v = cgraph->nodes[i]->src[0];
                const ggml_tensor * conv_out = v->view_src;
                const ggml_tensor * ssm = conv_out && conv_out->op == GGML_OP_UNARY ? conv_out->src[0] : conv_out;
                if (ssm && ssm->op == GGML_OP_SSM_CONV && cgraph->nodes[i + 1]->op == GGML_OP_SCALE &&
                        cgraph->nodes[i + 1]->src[0] == cgraph->nodes[i]) {
                    ggml_tensor * sc = cgraph->nodes[i + 1];
                    for (int a = 0; a < GGML_MAX_SRC; a++) {
                        ggml_tensor * in = ssm->src[a];
                        if (!in) {
                            continue;
                        }
                        if (in->op != GGML_OP_CONCAT) {
                            params->add_alloc_dep(params->user_data, in, sc);
                        }
                        // not the new tokens when the conv's output takes their memory (ggml_cuda_conv_alias_root): alive
                        // as that output then, and one reader more would keep the output off them
                        bool alias_x = false;
                        if (in->op == GGML_OP_CONCAT) {
                            for (int k = 0; k < cgraph->n_nodes && !alias_x; k++) {
                                ggml_tensor * alias_ssm = nullptr, * alias_out = nullptr, * alias_gdn = nullptr;
                                alias_x = cgraph->nodes[k] == in && params->add_scratch != nullptr &&
                                          ggml_cuda_conv_alias_root(cgraph, k, &alias_ssm, &alias_out, &alias_gdn) != nullptr;
                            }
                        }
                        for (int b = 0; b < GGML_MAX_SRC; b++) {
                            if (in->src[b] && !(alias_x && b == 1)) {
                                params->add_alloc_dep(params->user_data, in->src[b], sc);
                            }
                        }
                    }
                }
            }
            // a prompt batch's product read through a reshape by its norm alone (rms_norm * w in one kernel, each thread
            // reading its values before the row's sum and writing after: the PLE's key of qwen4exp): the norm takes the
            // product's memory (GGML_TENSOR_FLAG_ALIAS; ggml-alloc gives no op the memory behind a view parent, and an
            // in-place node in the graph is never fused). 40 KiB a token less alive there. GGML_CUDA_NORM_ALIAS=0: none
            {
                static const bool norm_alias = !getenv("GGML_CUDA_NORM_ALIAS") || atoi(getenv("GGML_CUDA_NORM_ALIAS")) != 0;
                ggml_tensor * rn = cgraph->nodes[i];
                ggml_tensor * rv = rn->src[0];
                ggml_tensor * mm = rv ? rv->view_src : nullptr;
                if (norm_alias && rn->op == GGML_OP_RMS_NORM && i + 1 < cgraph->n_nodes && mm != nullptr && rv->op == GGML_OP_RESHAPE &&
                        rv->view_offs == 0 && mm->op == GGML_OP_MUL_MAT && mm->view_src == nullptr && rn->ne[2] > 256 && rn->ne[3] == 1 &&
                        rn->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 && ggml_nbytes(mm) == ggml_nbytes(rn) &&
                        !(rn->flags & GGML_TENSOR_FLAG_ALIAS) && rn->src[GGML_SCHED_ALIAS_SRC] == nullptr &&
                        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {}) &&
                        !(i + 2 < cgraph->n_nodes && (cgraph->nodes[i + 2]->op == GGML_OP_ROPE || cgraph->nodes[i + 2]->op == GGML_OP_ADD))) {
                    rn->src[GGML_SCHED_ALIAS_SRC] = mm;
                    rn->flags |= GGML_TENSOR_FLAG_ALIAS;
                    static const bool norm_alias_log = getenv("GGML_CUDA_NORM_ALIAS_LOG") != nullptr;   // diagnostic
                    if (norm_alias_log) {
                        GGML_LOG_INFO("NORM_ALIAS %s takes %s (%lld x %lld x %lld)\n", rn->name, mm->name, (long long) rn->ne[0], (long long) rn->ne[1], (long long) rn->ne[2]);
                    }
                }
            }
            // rms_norm * w and its product by 4 or 8 Q8_0 rows in one kernel (ggml_cuda_op_rms_norm_mul_inject): the norm's
            // input lives until the product, never placed under the product's output (the kernel reads it while writing
            // it; the MTP draft's hc_norm-48 under the walk placement: 141 of 155 refused, 1 Dec.)
            if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL) {
                ggml_tensor * rms = cgraph->nodes[i];
                ggml_tensor * mul = cgraph->nodes[i + 1];
                int k = i + 2;
                while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                    k++;
                }
                ggml_tensor * mm = k < cgraph->n_nodes ? cgraph->nodes[k] : nullptr;
                if (mm && mm->op == GGML_OP_MUL_MAT && mm->ne[1] > 8 && (mul->src[0] == rms || mul->src[1] == rms) && mm->src[1] &&
                        ggml_cuda_rms_norm_mul_inject_supported(rms, mul, mm)) {
                    ggml_tensor * x = rms->src[0];
                    params->add_alloc_dep(params->user_data, x->view_src ? x->view_src : x, mm);
                }
            }
            // rms_norm * w, rope and the rotation of its rows in one kernel: the norm's input lives until the rotation,
            // never placed over it
            if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM && i + 3 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_ROPE) {
                ggml_tensor * rope = cgraph->nodes[i + 2];
                int k = i + 3;
                while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k]) && cgraph->nodes[k]->view_src == rope) {
                    k++;
                }
                if (k < cgraph->n_nodes && ggml_cuda_op_mul_mat_use_fwht(cgraph->nodes[k]) &&
                        (cgraph->nodes[k]->src[1] == rope || cgraph->nodes[k]->src[1]->view_src == rope)) {
                    ggml_tensor * x = cgraph->nodes[i]->src[0];
                    params->add_alloc_dep(params->user_data, x->view_src ? x->view_src : x, cgraph->nodes[k]);
                }
            }
            // the rotation back x sigmoid(gate) (ggml_cuda_try_fuse_fwht_gate): the rotated rows and the gate's source
            // live until the product, never placed over them
            {
                ggml_tensor * rows = nullptr, * gate_src = nullptr;
                if (ggml_tensor * mul = ggml_cuda_match_fwht_gate(cgraph, i, &rows, &gate_src)) {
                    params->add_alloc_dep(params->user_data, rows, mul);
                    params->add_alloc_dep(params->user_data, gate_src->view_src ? gate_src->view_src : gate_src, mul);
                }
            }
            // the hyper-connection combine + norm (K1): its inputs live until its last node, so that its outputs are
            // never placed over them and its fusion never depends on the layout (an unrelated change of the layout
            // once left a layer's second boundary unfused: 6 kernels instead of 1)
            if (ggml_cuda_qwen4_hc_k1_at(cgraph, i)) {
                ggml_tensor * post = cgraph->nodes[i + 3];
                ggml_tensor * mul  = cgraph->nodes[i + 5];
                for (ggml_tensor * in : { cgraph->nodes[i]->src[0], post->src[0], post->src[1], mul->src[1] }) {
                    params->add_alloc_dep(params->user_data, in, mul);
                }
            }
            if (ggml_cuda_match_wres_read_rms_norm(cgraph, i, /*check_data=*/ false)) {
                ggml_tensor * streams = cgraph->nodes[i]->src[1];
                params->add_alloc_dep(params->user_data, streams->view_src ? streams->view_src : streams, cgraph->nodes[i + 3]);
                if (ggml_cuda_match_wres_read_rms_norm(cgraph, i + 4, /*check_data=*/ false) &&
                        cgraph->nodes[i + 4]->src[1] == streams) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i + 3], cgraph->nodes[i + 7]);
                }
            }
            {
                ggml_cuda_wres_write_read_match wm;
                if (ggml_cuda_match_wres_write_read(cgraph, i, /*check_data=*/ false, &wm)) {
                    ggml_tensor * streams = cgraph->nodes[wm.w_idx + 1]->src[1];
                    ggml_tensor * add_s   = cgraph->nodes[wm.w_idx + 2];
                    ggml_tensor * mul0    = cgraph->nodes[wm.r0_idx + 3];
                    ggml_tensor * until   = cgraph->nodes[wm.last_idx];
                    ggml_tensor * u1_t    = const_cast<ggml_tensor *>(wm.u1);
                    ggml_tensor * u1_root = u1_t->view_src ? u1_t->view_src : u1_t;
                    params->add_alloc_dep(params->user_data, u1_root, until);
                    if (u1_root->op == GGML_OP_TP_ADD_PEER && u1_root->src[0]) {
                        ggml_tensor * s0 = u1_root->src[0];
                        params->add_alloc_dep(params->user_data, s0->view_src ? s0->view_src : s0, until);
                    }
                    if (wm.u2) {
                        ggml_tensor * u2_t    = const_cast<ggml_tensor *>(wm.u2);
                        ggml_tensor * u2_root = u2_t->view_src ? u2_t->view_src : u2_t;
                        params->add_alloc_dep(params->user_data, u2_root, until);
                        if (u2_root->op == GGML_OP_TP_ADD_PEER && u2_root->src[0]) {
                            ggml_tensor * s0 = u2_root->src[0];
                            params->add_alloc_dep(params->user_data, s0->view_src ? s0->view_src : s0, until);
                        }
                    }
                    params->add_alloc_dep(params->user_data, streams->view_src ? streams->view_src : streams, until);
                    params->add_alloc_dep(params->user_data, add_s, until);
                    if (wm.r1_idx >= 0) {
                        params->add_alloc_dep(params->user_data, mul0, until);
                    }
                }
            }
            if (cgraph->nodes[i]->op == GGML_OP_TP_ADD_PEER && cgraph->nodes[i]->src[0]) {
                // Pass 3F (TP -> RMS_NORM -> MUL -> ADD -> RMS_NORM -> MUL): keep self & res_in alive until mul2
                auto next_real = [&](int idx) {
                    while (idx < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[idx])) {
                        ++idx;
                    }
                    return idx;
                };
                const int i_rms1 = next_real(i + 1);
                const int i_mul1 = i_rms1 < cgraph->n_nodes ? next_real(i_rms1 + 1) : cgraph->n_nodes;
                const int i_add  = i_mul1 < cgraph->n_nodes ? next_real(i_mul1 + 1) : cgraph->n_nodes;
                const int i_rms2 = i_add  < cgraph->n_nodes ? next_real(i_add  + 1) : cgraph->n_nodes;
                const int i_mul2 = i_rms2 < cgraph->n_nodes ? next_real(i_rms2 + 1) : cgraph->n_nodes;
                if (i_mul2 < cgraph->n_nodes && i_mul2 - i < 16 &&
                        cgraph->nodes[i_rms1]->op == GGML_OP_RMS_NORM &&
                        cgraph->nodes[i_mul1]->op == GGML_OP_MUL &&
                        cgraph->nodes[i_add]->op  == GGML_OP_ADD &&
                        cgraph->nodes[i_rms2]->op == GGML_OP_RMS_NORM &&
                        cgraph->nodes[i_mul2]->op == GGML_OP_MUL) {
                    ggml_tensor * tp_n = cgraph->nodes[i];
                    ggml_tensor * mul1 = cgraph->nodes[i_mul1];
                    ggml_tensor * add  = cgraph->nodes[i_add];
                    ggml_tensor * mul2 = cgraph->nodes[i_mul2];
                    ggml_tensor * s0   = tp_n->src[0];
                    ggml_tensor * res  = (add->src[0] == mul1 || (add->src[0] && add->src[0]->view_src == mul1))
                                             ? add->src[1] : add->src[0];
                    if (s0)  { params->add_alloc_dep(params->user_data, s0->view_src  ? s0->view_src  : s0,  mul2); }
                    if (res) { params->add_alloc_dep(params->user_data, res->view_src ? res->view_src : res, mul2); }
                    params->add_alloc_dep(params->user_data, add, mul2);
                }
            }
            if (ggml_cuda_match_wres_write(cgraph, i, /*check_data=*/ false)) {
                ggml_tensor * u       = cgraph->nodes[i]->src[1];
                ggml_tensor * streams = cgraph->nodes[i + 1]->src[1];
                ggml_tensor * add     = cgraph->nodes[i + 2];
                params->add_alloc_dep(params->user_data, u->view_src ? u->view_src : u, add);
                params->add_alloc_dep(params->user_data, streams->view_src ? streams->view_src : streams, add);
            }
            ggml_cuda_moe_weighted_reduction_match match;
            if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
                // with the gated shared expert added next and the hyper-connection K1 reading that sum, K1 computes
                // the reduction (ggml_cuda_qwen4_hc_fuse_reduction_k1): its inputs live until K1's last node, so that
                // K1's outputs are never placed over them
                ggml_tensor * until = match.dst;
                const int last = i + match.node_count - 1;
                if (last + 7 < cgraph->n_nodes) {
                    ggml_tensor * add = cgraph->nodes[last + 1];
                    if (add->op == GGML_OP_ADD && (add->src[0] == match.dst || add->src[1] == match.dst) &&
                            ggml_cuda_qwen4_hc_k1_at(cgraph, last + 2) && cgraph->nodes[last + 2 + 3]->src[0] == add) {
                        until = cgraph->nodes[last + 2 + 5];
                        ggml_tensor * gated = add->src[0] == match.dst ? add->src[1] : add->src[0];
                        if (gated->op == GGML_OP_MUL) {
                            for (ggml_tensor * in : { gated->src[0], gated->src[1] }) {
                                params->add_alloc_dep(params->user_data, in, until);
                                if (in->op == GGML_OP_UNARY && in->src[0]) {
                                    params->add_alloc_dep(params->user_data, in->src[0], until);   // the gate's logit
                                }
                            }
                        }
                    }
                }
                // the experts kept through the product that weights them, not as a second reader: their only reader
                // then is that MUL, which ggml-alloc places in their memory (an elementwise op on its parent's last
                // use; the fused kernel never runs it) - a second reader gave the weighted products a block of their
                // own, n_embd x n_expert_used x n_ubatch F32 that nothing writes (931 MiB at -ub 9536, a third of the
                // prompt's compute buffer). Same bytes kept alive, until the same node
                params->add_alloc_dep(params->user_data, match.weighted, until);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), until);
                if (match.expert_scale != nullptr) {
                    params->add_alloc_dep(
                        params->user_data, const_cast<ggml_tensor *>(match.expert_scale), until);
                }
                i += match.node_count - 1;
            }

            if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                    cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
                ggml_cuda_topk_moe_args args;
                const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
                std::vector<ggml_op>    ops;
                ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

                const ggml_tensor * node = cgraph->nodes[i];

                if (can_fuse) {
                    const ggml_tensor * logits  = node->src[0];
                    ggml_tensor *       weights = nullptr;
                    ggml_tensor *       ids     = nullptr;

                    if (!args.delayed_softmax) {
                        int out_nodes[2];  // nodes which can't be elided

                        if (args.sigmoid) {
                            ops.insert(ops.end(), { GGML_OP_UNARY });
                        } else if (args.sqrt_softplus) {
                            ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                        } else {
                            ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                        }
                        const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                        if (args.prob_bias) {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                    GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 4;
                        } else {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 3;
                        }
                        ids = cgraph->nodes[out_nodes[0]];

                        if (args.norm) {
                            ops.insert(ops.end(),
                                       { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                        }
                        if (args.scale) {
                            ops.insert(ops.end(), { GGML_OP_SCALE });
                        }

                        weights      = cgraph->nodes[i + ops.size() - 1];
                        out_nodes[1] = i + ops.size() - 1;

                        if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                                ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                            add_alloc_deps(i, i + ops.size());
                            // the gating activation (the probabilities of all the experts, 64 MiB at 32 768 tokens) is
                            // never written by the fused kernel, which reads the logits: not allocated
                            // (GGML_TENSOR_FLAG_ELIDED; GGML_CUDA_MOE_PROBS_ELIDE=0: allocated)
                            static const bool probs_elide = !getenv("GGML_CUDA_MOE_PROBS_ELIDE") || atoi(getenv("GGML_CUDA_MOE_PROBS_ELIDE")) != 0;
                            for (int k = i; probs_elide && k <= i_probs; k++) {
                                ggml_tensor * t = cgraph->nodes[k];
                                if (t->view_src == nullptr && !(t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                                    t->flags |= GGML_TENSOR_FLAG_ELIDED;
                                }
                            }
                            i += ops.size() - 1;
                        }
                    }
                }
            }
        }
    }

    if (!graph_opt && !no_mmq_scratch) {
        ggml_cuda_add_mmq_scratch(cuda_ctx, cgraph, params);
    }
    // the combined streams of the hyper-connections their producer writes as FP16: half their bytes reserved
    for (int i = 0; i < cgraph->n_nodes; i++) {
        if (cgraph->nodes[i]->op == GGML_OP_DSV4_HC_POST) {
            cgraph->nodes[i]->flags &= ~GGML_TENSOR_FLAG_HALF;
        }
    }
    for (int i = 0; i + 6 < cgraph->n_nodes; i++) {
        if (cgraph->nodes[i]->op == GGML_OP_SCALE && ggml_cuda_hc_res16_planned(cuda_ctx, cgraph, i)) {
            cgraph->nodes[i + 3]->flags |= GGML_TENSOR_FLAG_HALF;
        }
    }
    // the sigmoid of a prompt batch's gated norm (768 MiB at 32 768 tokens for qwen4exp's GDN): the kernel reads the gate
    // and never writes it, not allocated (GGML_TENSOR_FLAG_ELIDED; computed after all if the placement refuses the
    // kernel). GGML_CUDA_NORM_GATE_SIG_ELIDE=0: allocated
    {
        static const bool sig_elide = !getenv("GGML_CUDA_NORM_GATE_SIG_ELIDE") || atoi(getenv("GGML_CUDA_NORM_GATE_SIG_ELIDE")) != 0;
        for (int i = 0; sig_elide && !disable_fusion && i + 3 < cgraph->n_nodes; i++) {
            int idx[3];
            if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM && ggml_cuda_norm_gate_match(cgraph, i, idx)) {
                ggml_tensor * sig = cgraph->nodes[idx[1]];
                if (sig->view_src == nullptr && !(sig->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_nbytes(sig) >= ((size_t) 8 << 20)) {
                    sig->flags |= GGML_TENSOR_FLAG_ELIDED;
                }
            }
        }
    }
    // what a kernel that reads its source itself leaves unwritten, 1 MiB or more (30 Nov., found by GGML_CUDA_BLOCK_AUDIT):
    // the zeros and the padded row of the SET_ROWS that quantizes zeros past the values (ggml_cuda_set_rows_padded_match:
    // qwen4exp's indexer keys), the gathered keys of the fused mean (ggml_cuda_get_rows_mean_match) and the recurrent
    // state the gated delta net reads in its cache rows (ggml_cuda_gdn_absorbs_gather). By the graph alone: a node the
    // run-time checks leave to its own kernel is computed after all (ggml_cuda_elided_rescue before any plain node).
    // GGML_CUDA_GATHER_ELIDE=0: allocated
    {
        static const bool gather_elide = !getenv("GGML_CUDA_GATHER_ELIDE") || atoi(getenv("GGML_CUDA_GATHER_ELIDE")) != 0;
        const auto elide = [](ggml_tensor * t) {
            if (t->view_src == nullptr && !(t->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_nbytes(t) >= ((size_t) 1 << 20)) {
                t->flags |= GGML_TENSOR_FLAG_ELIDED;
            }
        };
        for (int i = 0; gather_elide && !disable_fusion && i + 2 < cgraph->n_nodes; i++) {
            ggml_tensor * n0 = cgraph->nodes[i];
            int n_group = 0;
            if (n0->op == GGML_OP_FILL && ggml_cuda_set_rows_padded_match(cgraph, i) > 0) {
                elide(n0);
                elide(cgraph->nodes[i + 1]);
            } else if (n0->op == GGML_OP_GET_ROWS && (ggml_cuda_get_rows_mean_match(cgraph, i, &n_group, true) > 0 ||
                                                      ggml_cuda_gdn_absorbs_gather(cgraph, i, true))) {
                elide(n0);
            }
        }
    }
    // the q and k norms of a prompt batch before attention (rms_norm * w, rope, rotation: ggml_cuda_norm_rope_match): the
    // kernel writes the rotation alone, or the Q8_0 rows of the cache alone, so the norm, its product and the rope (and
    // the rotation then) are not allocated; nor is the rotation of v its SET_ROWS takes (ggml_cuda_fwht_set_rows_planned).
    // 96 + 64 + 64 MiB a layer at 32 768 tokens for qwen4exp. Computed after all if a kernel is refused at run time.
    // GGML_CUDA_QKV_ELIDE=0: allocated
    {
        static const bool qkv_elide = !getenv("GGML_CUDA_QKV_ELIDE") || atoi(getenv("GGML_CUDA_QKV_ELIDE")) != 0;
        const auto elide = [](ggml_tensor * t) {
            if (t->view_src == nullptr && !(t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                t->flags |= GGML_TENSOR_FLAG_ELIDED;
            }
        };
        for (int i = 0; qkv_elide && !disable_fusion && i + 2 < cgraph->n_nodes; i++) {
            ggml_tensor * n0 = cgraph->nodes[i];
            // from 1 MiB (8 before 30 Nov.): the norm of the indexer's pooled keys, 2.7 MiB at 22 260 tokens
            // DIAGNOSTIC GGML_CUDA_QKV_ELIDE_MIN_MB=N: from N MiB
            static const size_t qkv_min = (size_t) (getenv("GGML_CUDA_QKV_ELIDE_MIN_MB") ? atoi(getenv("GGML_CUDA_QKV_ELIDE_MIN_MB")) : 1) << 20;
            if (ggml_nbytes(n0) < qkv_min) {
                continue;
            }
            static const bool qkv_log = getenv("GGML_CUDA_QKV_ELIDE_LOG") != nullptr;   // DIAGNOSTIC: what the plan takes
            if (n0->op == GGML_OP_MUL_MAT && ggml_cuda_fwht_set_rows_planned(cgraph, i)) {
                if (qkv_log) {
                    fprintf(stderr, "QKV_ELIDE rotation %s %.1f MiB node %d (src1 %s)\n", n0->name, ggml_nbytes(n0) / 1048576.0, i, n0->src[1] ? n0->src[1]->name : "-");
                }
                elide(n0);
                continue;
            }
            ggml_tensor * mul = cgraph->nodes[i + 1], * rope = cgraph->nodes[i + 2];
            if (n0->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE ||
                    !ggml_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }) ||
                    !ggml_cuda_should_fuse_rms_norm_mul_rope(n0, mul, rope)) {
                continue;
            }
            ggml_cuda_norm_rope_nodes m;
            ggml_cuda_norm_rope_match(cgraph, i, m);
            const bool q8 = m.sr   && ggml_can_fuse_subgraph_ext(cgraph, m.nodes, m.nq, m.ops, &m.kq, 1);
            const bool fw = m.fwht && ggml_can_fuse_subgraph_ext(cgraph, m.nodes, m.n, m.ops, &m.nodes[m.n - 1], 1);
            if (qkv_log) {
                fprintf(stderr, "QKV_ELIDE norm %s %.1f MiB node %d, rope %s, q8 %d fwht %d (sr %s, rotation %s)\n", n0->name, ggml_nbytes(n0) / 1048576.0, i,
                    rope->name, (int) q8, (int) fw, m.sr ? m.sr->name : "-", m.fwht ? m.fwht->name : "-");
            }
            elide(n0);
            elide(mul);
            // the norm's input lives until the kernel's last node: with the norm and its product left as stubs, the next
            // output could be placed over it, and the run-time overlap check would then refuse the fusion (the indexer's
            // q of the last layer, 30 Nov.: its product computed after all)
            if (params->add_alloc_dep) {
                ggml_tensor * x = n0->src[0];
                params->add_alloc_dep(params->user_data, x->view_src ? x->view_src : x, q8 ? cgraph->nodes[m.kq] : fw ? m.fwht : rope);
            }
            if (q8 || fw) {
                elide(rope);
            }
            if (q8 && m.fwht) {
                elide(m.fwht);
            }
        }
    }
    // and their normalized streams, left unwritten: the scales and the FP16 image only
    for (int i = 0; i + 1 < cgraph->n_nodes; i++) {
        ggml_tensor * rms = cgraph->nodes[i], * mul = cgraph->nodes[i + 1];
        if (rms->op == GGML_OP_RMS_NORM && mul->op == GGML_OP_MUL) {
            const bool half = ggml_cuda_hc_xn_planned(cuda_ctx, cgraph, i);
            for (ggml_tensor * t : { rms, mul }) {
                t->flags = half ? t->flags | GGML_TENSOR_FLAG_HALF : t->flags & ~GGML_TENSOR_FLAG_HALF;
            }
        }
    }

    // a prompt's MoE block computed by groups (GGML_CUDA_MOE_RING_PREFILL, GGML_CUDA_MOE_GROUPED): gate's scratch (the
    // ids and the activation quantized once for gate and up, ~270 MiB at 9 536 tokens), gate and up are read by every
    // group until the last down product. The allocator sees them dead once the swiglu has read them: they live until
    // the down now (else the block took pool memory, which ggml-cuda's pool keeps, out of the cache)
    // the conv state's window of a prompt batch (CONCAT of the state and the new tokens, 40 KiB a token for the gated
    // delta net of qwen4exp): the cached conv reads its sources, never it (ggml_cuda_match_conv_cached). Not allocated
    // (GGML_TENSOR_FLAG_ELIDED): it was the peak of a prompt's compute buffer once the PLE's convolution was one node.
    // GGML_CUDA_CONV_WINDOW_ELIDE=0: allocated as before
    {
        static const bool elide = !getenv("GGML_CUDA_CONV_WINDOW_ELIDE") || atoi(getenv("GGML_CUDA_CONV_WINDOW_ELIDE")) != 0;
        for (int i = 0; i < cgraph->n_nodes; i++) {
            ggml_tensor * cc = cgraph->nodes[i];
            if (cc->op != GGML_OP_CONCAT) {
                continue;
            }
            ggml_cuda_conv_cached_match m;
            const bool matched_conv = !ggml_cuda_fusion_disabled() && !(cc->flags & GGML_TENSOR_FLAG_OUTPUT) && cc->src[1] &&
                ggml_cuda_match_conv_cached(cgraph, i, m, true, true);
            const bool take = elide && matched_conv && cc->src[1]->ne[0] > GGML_CUDA_SSM_CONV_CACHED_MAX_T;
            cc->flags = take ? cc->flags | GGML_TENSOR_FLAG_ELIDED : cc->flags & ~GGML_TENSOR_FLAG_ELIDED;
            if (matched_conv && m.cc1_idx >= 0 && m.cc2_idx >= 0) {
                if (take) {
                    cgraph->nodes[m.cc1_idx]->flags |= GGML_TENSOR_FLAG_ELIDED;
                    cgraph->nodes[m.cc2_idx]->flags |= GGML_TENSOR_FLAG_ELIDED;
                }
                // Keep q_proj (m.x0), k_proj (m.x1), v_proj (m.x2) alive until conv (+ fused qk_norm) finishes
                // so m.out and sc never alias them and zero-concat fusion fires 100% of the time (decode + prefill).
                if (params->add_alloc_dep) {
                    const int sc_idx_dep = ggml_cuda_match_conv_l2_norm(cgraph, m.last, m.out);
                    ggml_tensor * last_t = sc_idx_dep > 0 ? cgraph->nodes[sc_idx_dep] : m.out;
                    for (const ggml_tensor * src_t : { m.x0, m.x1, m.x2 }) {
                        if (src_t) {
                            ggml_tensor * dep_t = const_cast<ggml_tensor *>(src_t->view_src ? src_t->view_src : src_t);
                            params->add_alloc_dep(params->user_data, dep_t, last_t);
                        }
                    }
                }
            }
            // and the conv's output over the new tokens it reads, some of its rows after the batch's
            // (those rows: a block of their own, the window's scratch, kept until the delta rule has read them. Apart
            // from the tensor, the placement plan puts it where it fits: 1 280 + 241 MiB in one piece left a hole of
            // 241 MiB under the next 1 280 MiB tensors at 32 768 tokens)
            ggml_tensor * ssm = nullptr, * out = nullptr, * gdn = nullptr;
            if (take) {   // decided again for this graph: the scratch of a previous pass is gone
                m.out->flags &= ~GGML_TENSOR_FLAG_ROW_TAIL;
                if (m.out->op != GGML_OP_SSM_CONV && m.out->src[0] != nullptr) {
                    m.out->src[0]->flags &= ~GGML_TENSOR_FLAG_ROW_TAIL;
                }
            }
            ggml_tensor * root = take && m.cc2_idx < 0 && params->add_scratch != nullptr && cc->src[GGML_SCHED_SCRATCH_SRC] == nullptr
                ? ggml_cuda_conv_alias_root(cgraph, i, &ssm, &out, &gdn) : nullptr;
            if (root != nullptr) {
                ssm->src[GGML_SCHED_ALIAS_SRC] = root;
                ssm->flags |= GGML_TENSOR_FLAG_ALIAS;
                for (ggml_tensor * t : { ssm, out }) {
                    t->flags |= GGML_TENSOR_FLAG_ROW_TAIL;
                }
                params->add_scratch(params->user_data, &cc, 1,
                    (size_t) ggml_cuda_ssm_conv_tail_rows(root->ne[1], ggml_cuda_ssm_conv_long_t()) * (size_t) root->ne[0] * sizeof(float));
                params->add_alloc_dep(params->user_data, cc->src[GGML_SCHED_SCRATCH_SRC], gdn);
            }
            // the l2 norm of q and k of such a conv (RMS_NORM, SCALE in its place; 16 KiB a token, alive with the conv's
            // output until the delta rule): written by the conv in the q and k channels of its output, whose raw
            // values nothing reads, and not allocated. Only when the delta rule is its one reader.
            // GGML_CUDA_CONV_QK_INPLACE=0: allocated
            if (take) {
                static const bool qk_in = !getenv("GGML_CUDA_CONV_QK_INPLACE") || atoi(getenv("GGML_CUDA_CONV_QK_INPLACE")) != 0;
                const int sc_idx = ggml_cuda_match_conv_l2_norm(cgraph, m.last, m.out);
                if (sc_idx <= 0 && getenv("GGML_CUDA_CONV_QK_LOG") && cc->src[1]->ne[0] > 4096) {
                    GGML_LOG_INFO("conv qk in place: no l2 norm matched after node %d (%s)\n", m.last, m.out->name);
                }
                if (sc_idx > 0) {
                    ggml_tensor * rms = cgraph->nodes[sc_idx - 1], * sc = cgraph->nodes[sc_idx];
                    bool only = qk_in && root != nullptr && gdn != nullptr && gdn->src[0] && gdn->src[1] &&
                        gdn->src[0]->view_src == sc && gdn->src[1]->view_src == sc &&
                        !((rms->flags | sc->flags) & GGML_TENSOR_FLAG_OUTPUT) &&
                        ggml_cuda_conv_low_channels_unread(cgraph, sc_idx, m.out, rms->src[0]->ne[0] * rms->src[0]->ne[1]);
                    for (int k = sc_idx + 1; k < cgraph->n_nodes && only; k++) {
                        const ggml_tensor * n = cgraph->nodes[k];
                        if (n == gdn || ggml_cuda_is_view_or_noop(n)) {
                            only = n == gdn || n->view_src != rms;
                            continue;
                        }
                        for (int s = 0; s < GGML_SCHED_ALIAS_SRC && only; s++) {
                            only = !(n->src[s] && (n->src[s] == sc || n->src[s] == rms || n->src[s]->view_src == sc || n->src[s]->view_src == rms));
                        }
                    }
                    if (getenv("GGML_CUDA_CONV_QK_LOG") && cc->src[1]->ne[0] > 4096) {
                        GGML_LOG_INFO("conv qk in place %d: root %d gdn %s q.view_src %s k.view_src %s sc %s low unread %d\n", (int) only, root != nullptr,
                            gdn ? ggml_op_name(gdn->op) : "-", gdn && gdn->src[0] && gdn->src[0]->view_src ? gdn->src[0]->view_src->name : "-",
                            gdn && gdn->src[1] && gdn->src[1]->view_src ? gdn->src[1]->view_src->name : "-", sc->name,
                            (int) ggml_cuda_conv_low_channels_unread(cgraph, sc_idx, m.out, rms->src[0]->ne[0] * rms->src[0]->ne[1]));
                    }
                    if (root != nullptr || !(only)) {   // decided with the alias; a pass that keeps its scratch keeps the flags
                        for (ggml_tensor * t : { rms, sc }) {
                            t->flags = only ? t->flags | GGML_TENSOR_FLAG_ELIDED : t->flags & ~GGML_TENSOR_FLAG_ELIDED;
                        }
                    }
                }
            }
        }
    }

    static const bool moe_by_groups = (getenv("GGML_CUDA_MOE_RING_PREFILL") && atoi(getenv("GGML_CUDA_MOE_RING_PREFILL")) > 0) ||
                                      (getenv("GGML_CUDA_MOE_GROUPED") && atoi(getenv("GGML_CUDA_MOE_GROUPED")) > 0);
    if (moe_by_groups) {
        for (int i = 0; i + 3 < cgraph->n_nodes; i++) {
            ggml_tensor * gate = cgraph->nodes[i], * up = cgraph->nodes[i + 1], * glu = cgraph->nodes[i + 2], * down = cgraph->nodes[i + 3];
            if (gate->op != GGML_OP_MUL_MAT_ID || up->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU ||
                    down->op != GGML_OP_MUL_MAT_ID || glu->src[0] != gate || glu->src[1] != up || down->src[1] != glu ||
                    !gate->src[2] || gate->src[2]->ne[1] < 128) {
                continue;
            }
            for (ggml_tensor * t : { gate->src[GGML_SCHED_SCRATCH_SRC], up->src[GGML_SCHED_SCRATCH_SRC], gate, up }) {
                if (t) {
                    params->add_alloc_dep(params->user_data, t, down);
                }
            }
            // the three outputs the FP16 kernels never write: not allocated, when the block is their only reader
            // (ggml_cuda_moe_block_outputs_elided)
            {
                bool only = !((gate->flags | up->flags | glu->flags) & GGML_TENSOR_FLAG_OUTPUT) &&
                    ggml_cuda_moe_block_outputs_elided(down, ggml_cuda_info().devices[cuda_ctx->device].cc);
                for (int k = 0; k < cgraph->n_nodes && only; k++) {
                    const ggml_tensor * n = cgraph->nodes[k];
                    if (n == up || n == glu || n == down) {
                        continue;
                    }
                    only = n->view_src != gate && n->view_src != up && n->view_src != glu;
                    for (int s = 0; s < GGML_MAX_SRC && only; s++) {
                        only = n->src[s] != gate && n->src[s] != up && n->src[s] != glu;
                    }
                }
                for (ggml_tensor * t : { gate, up, glu }) {
                    t->flags = only ? t->flags | GGML_TENSOR_FLAG_ELIDED : t->flags & ~GGML_TENSOR_FLAG_ELIDED;
                }
            }
            i += 3;
        }
    }

    // Ungated ReLU^2-clamped MoE prefill (NemoChonk): keep x and ids alive until down so down never aliases them,
    // and elide the 6 intermediate [F, n_used, n_tok] F32 tensors (~320 MiB at -ub 1024, ~640 MiB at -ub 2048).
    {
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        if (!ggml_cuda_fusion_disabled()) {
            for (int i = 0; i + 3 < cgraph->n_nodes; i++) {
                if (!ggml_cuda_moe_ungated_f16_match(cgraph, i, cc) &&
                        !ggml_cuda_moe_ungated_f16_host_match(cgraph, i, cc)) {
                    continue;
                }
                ggml_tensor * up   = nullptr;
                ggml_tensor * down = nullptr;
                int skip = 0;
                if (!ggml_cuda_nemochonk_match_ungated_moe(cgraph, i, &up, &down, nullptr, &skip)) {
                    continue;
                }
                if (params->add_alloc_dep) {
                    ggml_tensor * x   = up->src[1];
                    ggml_tensor * ids = up->src[2];
                    params->add_alloc_dep(params->user_data, x->view_src ? x->view_src : x, down);
                    params->add_alloc_dep(params->user_data, ids->view_src ? ids->view_src : ids, down);
                }
                for (int k = 0; k < skip; k++) {
                    cgraph->nodes[i + k]->flags |= GGML_TENSOR_FLAG_ELIDED;
                }
                i += skip;
            }
            // Keep y, x, z_src alive until mul_norm for Mamba-2 post-SSM fusion so mul_norm never aliases them.
            if (params->add_alloc_dep) {
                const auto next_real_opt = [&](int from) {
                    while (from < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[from])) {
                        from++;
                    }
                    return from;
                };
                for (int i = 0; i + 5 < cgraph->n_nodes; i++) {
                    const ggml_tensor * n0 = cgraph->nodes[i];
                    if (n0->op != GGML_OP_CONT && n0->op != GGML_OP_MUL) {
                        continue;
                    }
                    const int i1 = next_real_opt(i + 1);
                    const int i2 = i1 < cgraph->n_nodes ? next_real_opt(i1 + 1) : cgraph->n_nodes;
                    const int i3 = i2 < cgraph->n_nodes ? next_real_opt(i2 + 1) : cgraph->n_nodes;
                    const int i4 = i3 < cgraph->n_nodes ? next_real_opt(i3 + 1) : cgraph->n_nodes;
                    const int i5 = i4 < cgraph->n_nodes ? next_real_opt(i4 + 1) : cgraph->n_nodes;
                    if (i5 >= cgraph->n_nodes || (i5 - i + 1) > 24) {
                        continue;
                    }
                    const ggml_tensor * cont_z = nullptr, * mul_d = nullptr, * add_d = nullptr;
                    if (n0->op == GGML_OP_CONT && cgraph->nodes[i1]->op == GGML_OP_MUL && cgraph->nodes[i2]->op == GGML_OP_ADD) {
                        cont_z = n0; mul_d = cgraph->nodes[i1]; add_d = cgraph->nodes[i2];
                    } else if (n0->op == GGML_OP_MUL && cgraph->nodes[i1]->op == GGML_OP_ADD && cgraph->nodes[i2]->op == GGML_OP_CONT) {
                        mul_d = n0; add_d = cgraph->nodes[i1]; cont_z = cgraph->nodes[i2];
                    }
                    const ggml_tensor * glu = cgraph->nodes[i3];
                    const ggml_tensor * rms = cgraph->nodes[i4];
                    ggml_tensor * mul_norm  = cgraph->nodes[i5];
                    if (cont_z && mul_d && add_d &&
                            glu->op == GGML_OP_GLU && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                            glu->src[0] == cont_z && glu->src[1] == add_d &&
                            (add_d->src[0] == mul_d || add_d->src[1] == mul_d) &&
                            rms->op == GGML_OP_RMS_NORM && ggml_cuda_view_root(rms->src[0]) == glu &&
                            mul_norm->op == GGML_OP_MUL && (mul_norm->src[0] == rms || mul_norm->src[1] == rms)) {
                        ggml_tensor * y     = (add_d->src[0] == mul_d) ? add_d->src[1] : add_d->src[0];
                        ggml_tensor * x     = (mul_d->src[0]->ne[0] > 1) ? mul_d->src[0] : mul_d->src[1];
                        ggml_tensor * z_src = cont_z->src[0];
                        auto root_t = [](ggml_tensor * t) { while (t && t->view_src) t = t->view_src; return t; };
                        params->add_alloc_dep(params->user_data, root_t(y), mul_norm);
                        params->add_alloc_dep(params->user_data, root_t(x), mul_norm);
                        params->add_alloc_dep(params->user_data, root_t(z_src), mul_norm);
                        i = i5;
                    }
                }
            }
            // Keep x alive until g_out for decode fused gdn-ab + 5-op gate epilogue (T < 512)
            // so sig and g_out never alias x and the 7-op Wave32 fusion fires 100% of the time.
            if (params->add_alloc_dep) {
                for (int i = 0; i + 5 < cgraph->n_nodes; i++) {
                    ggml_tensor * n0 = cgraph->nodes[i];
                    ggml_tensor * n1 = cgraph->nodes[i + 1];
                    if (n0->op != GGML_OP_MUL_MAT || n1->op != GGML_OP_MUL_MAT || n0->src[1] != n1->src[1] ||
                            n0->src[1]->ne[1] >= 512 ||
                            n0->src[0]->type != GGML_TYPE_BF16 || n1->src[0]->type != GGML_TYPE_BF16 ||
                            n0->src[0]->ne[1] > 64 || n1->src[0]->ne[1] > 64) {
                        continue;
                    }
                    ggml_tensor * sig = cgraph->nodes[i + 2];
                    ggml_tensor * add = cgraph->nodes[i + 3];
                    ggml_tensor * sp  = cgraph->nodes[i + 4];
                    ggml_tensor * mul = cgraph->nodes[i + 5];
                    if (sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID && sig->src[0] == n0 &&
                            add->op == GGML_OP_ADD && (add->src[0] == n1 || add->src[1] == n1) &&
                            sp->op == GGML_OP_UNARY && ggml_get_unary_op(sp) == GGML_UNARY_OP_SOFTPLUS && sp->src[0] == add &&
                            mul->op == GGML_OP_MUL && (mul->src[0] == sp || mul->src[1] == sp)) {
                        ggml_tensor * g_out = (i + 6 < cgraph->n_nodes && cgraph->nodes[i + 6]->op == GGML_OP_CLAMP &&
                                               cgraph->nodes[i + 6]->src[0] == mul) ? cgraph->nodes[i + 6] : mul;
                        ggml_tensor * x = n0->src[1];
                        params->add_alloc_dep(params->user_data, x->view_src ? x->view_src : x, g_out);
                        i += (g_out == mul ? 5 : 6);
                    }
                }
            }
            // Tier 2B (GGML_CUDA_GDP_FUSED_DECODE=1): keep q_proj/k_proj/v_proj/g_proj/beta/g alive until
            // the final mul(rms_norm, ssm_norm) so dst never aliases any input and single-kernel GDP fires 100%.
            if (params->add_alloc_dep && ggml_cuda_gdp_fused_decode_enabled()) {
                const auto next_real_opt = [&](int from) {
                    while (from < cgraph->n_nodes &&
                            (ggml_cuda_is_view_or_noop(cgraph->nodes[from]) || ggml_is_empty(cgraph->nodes[from]))) {
                        from++;
                    }
                    return from;
                };
                for (int i = 0; i + 6 < cgraph->n_nodes; ++i) {
                    ggml_tensor * cc1 = cgraph->nodes[i];
                    if (cc1->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc1, 0) != 0 ||
                            cc1->ne[1] < 1 || cc1->ne[1] > 8 ||
                            cgraph->nodes[i + 1]->op != GGML_OP_CONCAT || cgraph->nodes[i + 1]->src[0] != cc1) {
                        continue;
                    }
                    int ci = next_real_opt(i + 2);
                    if (ci < cgraph->n_nodes && cgraph->nodes[ci]->op == GGML_OP_GET_ROWS) {
                        ci = next_real_opt(ci + 1);
                    }
                    if (ci >= cgraph->n_nodes || cgraph->nodes[ci]->op != GGML_OP_CONCAT) {
                        continue;
                    }
                    ggml_cuda_conv_cached_match cm;
                    if (!ggml_cuda_match_conv_cached(cgraph, ci, cm, true, /*layout_only=*/ true) ||
                            cm.cc1_idx != i || !cm.x0 || !cm.x1 || !cm.x2) {
                        continue;
                    }
                    const int sc_idx = ggml_cuda_match_conv_l2_norm(cgraph, cm.last, cm.out);
                    if (sc_idx < 0) continue;
                    int i_gdn = next_real_opt(sc_idx + 1);
                    if (i_gdn < cgraph->n_nodes && cgraph->nodes[i_gdn]->op == GGML_OP_FILL) {
                        i_gdn = next_real_opt(i_gdn + 1);
                    }
                    if (i_gdn < cgraph->n_nodes && cgraph->nodes[i_gdn]->op == GGML_OP_GET_ROWS) {
                        i_gdn = next_real_opt(i_gdn + 1);
                    }
                    if (i_gdn >= cgraph->n_nodes || cgraph->nodes[i_gdn]->op != GGML_OP_GATED_DELTA_NET) {
                        continue;
                    }
                    ggml_tensor * gdn = cgraph->nodes[i_gdn];
                    if (ggml_get_op_params_i32(gdn, 2) != 3) continue;
                    int i_cpy = next_real_opt(i_gdn + 1);
                    if (i_cpy >= cgraph->n_nodes || cgraph->nodes[i_cpy]->op != GGML_OP_CPY) continue;
                    int i_silu = next_real_opt(i_cpy + 1);
                    int i_mul1 = i_silu < cgraph->n_nodes ? next_real_opt(i_silu + 1) : cgraph->n_nodes;
                    int i_rms  = i_mul1 < cgraph->n_nodes ? next_real_opt(i_mul1 + 1) : cgraph->n_nodes;
                    int i_mul2 = i_rms  < cgraph->n_nodes ? next_real_opt(i_rms  + 1) : cgraph->n_nodes;
                    if (i_mul2 < cgraph->n_nodes &&
                            cgraph->nodes[i_silu]->op == GGML_OP_UNARY &&
                            ggml_get_unary_op(cgraph->nodes[i_silu]) == GGML_UNARY_OP_SILU &&
                            cgraph->nodes[i_mul1]->op == GGML_OP_MUL &&
                            cgraph->nodes[i_rms]->op  == GGML_OP_RMS_NORM &&
                            cgraph->nodes[i_mul2]->op == GGML_OP_MUL) {
                        ggml_tensor * mul2 = cgraph->nodes[i_mul2];
                        auto pin = [&](ggml_tensor * t) {
                            if (t) {
                                params->add_alloc_dep(params->user_data, t->view_src ? t->view_src : t, mul2);
                            }
                        };
                        pin(const_cast<ggml_tensor *>(cm.x0));
                        pin(const_cast<ggml_tensor *>(cm.x1));
                        pin(const_cast<ggml_tensor *>(cm.x2));
                        pin(cgraph->nodes[i_silu]->src[0]);
                        pin(gdn->src[3]);
                        pin(gdn->src[4]);
                        i = i_mul2;
                    }
                }
            }
        }
    }

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph, cuda_ctx->moe_nosplit);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    // Phase C3.2 (Carnelian STRATA_SIDE_MIXER): Detect QSA mixer layers (indexer || Q/K/V) for 2-stream overlap
    if (ggml_cuda_side_mixer_enabled(cuda_ctx->device)) {
        std::vector<ggml_cuda_side_mixer_span> found;
        int64_t opt_tokens = 0;
        for (int i = 0; i < cgraph->n_nodes && opt_tokens == 0; ++i) {
            const ggml_tensor * n = cgraph->nodes[i];
            if (n->op == GGML_OP_GATED_DELTA_NET && n->src[2]) {
                opt_tokens = n->src[2]->ne[2];
            } else if (n->op == GGML_OP_FLASH_ATTN_EXT && n->src[0]) {
                opt_tokens = n->src[0]->ne[1];
            } else if (n->op == GGML_OP_QSA_DECODE && n->src[0]) {
                opt_tokens = n->src[0]->ne[2];
            }
        }
        if (use_cuda_graph && opt_tokens >= 1 && opt_tokens <= 32) {
            std::unordered_map<const ggml_tensor *, int> idx_of;
            idx_of.reserve(cgraph->n_nodes);
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                idx_of[cgraph->nodes[i]] = i;
            }
            const auto base_of = [](const ggml_tensor * t) -> const ggml_tensor * {
                while (t && t->view_src) {
                    t = t->view_src;
                }
                return t;
            };
            const auto is_forbidden = [](const ggml_tensor * n) -> bool {
                return n->op == GGML_OP_TP_ADD_PEER || n->op == GGML_OP_MUL_MAT_ID ||
                       n->op == GGML_OP_QSA_DECODE || n->op == GGML_OP_FLASH_ATTN_EXT || n->op == GGML_OP_GATED_DELTA_NET;
            };
            int last_join_idx = -1;
            for (int ji = 0; ji < cgraph->n_nodes; ++ji) {
                ggml_tensor * join_node = cgraph->nodes[ji];
                if (join_node->op != GGML_OP_QSA_DECODE && join_node->op != GGML_OP_FLASH_ATTN_EXT) {
                    continue;
                }
                // Find the preceding DSV4_HC_PRE (fork_root = cur) for this QSA layer (within 80 nodes back)
                int fork_idx = -1;
                for (int k = ji - 1; k > last_join_idx && k >= std::max(0, ji - 80); --k) {
                    if (cgraph->nodes[k]->op == GGML_OP_DSV4_HC_PRE) {
                        fork_idx = k;
                        break;
                    }
                    if (is_forbidden(cgraph->nodes[k])) {
                        break;
                    }
                }
                if (fork_idx < 0 || ji - fork_idx < 8) {
                    continue;
                }
                ggml_tensor * fork_root = cgraph->nodes[fork_idx];
                const ggml_tensor * fork_base = base_of(fork_root);
                // Find the split point s0_first_idx: first MUL_MAT of main Q projection (Qcur_full) reading fork_root
                // In qwen4exp.cpp build_layer_attn: build_qsa_sel comes first [fork_idx+1 .. s0_first-1], then Qcur_full..KV_cpy [s0_first .. ji-1]
                int s0_first = -1;
                for (int k = fork_idx + 1; k < ji; ++k) {
                    const ggml_tensor * n = cgraph->nodes[k];
                    if (n->op == GGML_OP_MUL_MAT && n->src[0] && n->src[1] && base_of(n->src[1]) == fork_base &&
                            (strstr(n->src[0]->name, ".attn_q.weight") != nullptr || strstr(n->name, "Qcur_full") != nullptr)) {
                        s0_first = k;
                        break;
                    }
                }
                if (s0_first <= fork_idx + 2 || s0_first >= ji - 2) {
                    continue;
                }
                const int s1_first = fork_idx + 1;
                const int s1_last  = s0_first - 1;
                if (cgraph->nodes[s1_last]->op == GGML_OP_MUL_MAT) {
                    continue;   // avoid mul_mat_vec_q_multi fusion crossing s1_last -> s0_first
                }
                // Strictly verify:
                // 1) No forbidden ops (TP/MoE/etc.) in [s1_first .. ji-1]
                // 2) No node in Branch 0 [s0_first .. ji-1] depends on ANY node in Branch 1 [s1_first .. s1_last]
                // 3) No node in Branch 1 depends on Branch 0 (impossible by topo order, double-check views)
                bool clean = true;
                std::unordered_set<const ggml_tensor *> s1_bases;
                s1_bases.reserve((size_t) (s1_last - s1_first + 1));
                for (int k = s1_first; k <= s1_last && clean; ++k) {
                    const ggml_tensor * n = cgraph->nodes[k];
                    if (is_forbidden(n)) {
                        clean = false;
                        break;
                    }
                    const ggml_tensor * b = base_of(n);
                    if (b != fork_base) {
                        s1_bases.insert(b);
                    }
                }
                for (int k = s0_first; k < ji && clean; ++k) {
                    const ggml_tensor * n = cgraph->nodes[k];
                    if (is_forbidden(n)) {
                        clean = false;
                        break;
                    }
                    if (n->view_src && s1_bases.count(base_of(n->view_src))) {
                        clean = false;
                        break;
                    }
                    for (int si = 0; si < GGML_MAX_SRC; ++si) {
                        if (n->src[si] && s1_bases.count(base_of(n->src[si]))) {
                            clean = false;
                            break;
                        }
                    }
                }
                if (!clean) {
                    continue;
                }
                // Guarantee 100% disjoint ggml-alloc lifetimes across stream 0 and stream 1 via add_alloc_dep!
                if (params && params->add_alloc_dep) {
                    params->add_alloc_dep(params->user_data, fork_root, join_node);
                    for (int k = s1_first; k < ji; ++k) {
                        ggml_tensor * n = cgraph->nodes[k];
                        params->add_alloc_dep(params->user_data, n, join_node);
                        if (n->src[GGML_SCHED_SCRATCH_SRC]) {
                            params->add_alloc_dep(params->user_data, n->src[GGML_SCHED_SCRATCH_SRC], join_node);
                        }
                    }
                } else {
                    continue;
                }
                ggml_cuda_side_mixer_span sp{};
                sp.fork_root    = fork_root;
                sp.s1_first     = cgraph->nodes[s1_first];
                sp.s0_first     = cgraph->nodes[s0_first];
                sp.join_node    = join_node;
                sp.s1_first_idx = s1_first;
                sp.s1_last_idx  = s1_last;
                sp.s0_first_idx = s0_first;
                sp.join_idx     = ji;
                found.push_back(sp);
                last_join_idx = ji;
            }
        }
        {
            std::lock_guard<std::mutex> sm_lock(g_side_mixer_mu);
            auto & st = g_side_mixer_map[cuda_ctx];
            st.cgraph = cgraph;
            st.spans  = std::move(found);
            if (!st.spans.empty()) {
                static std::atomic<bool> logged_sm{false};
                if (!logged_sm.exchange(true)) {
                    fprintf(stderr, "[ggml-cuda] C3.2 SIDE_MIXER active: %zu QSA layers overlapping indexer (stream 1) || Q/K/V (stream 0) (GGML_CUDA_SIDE_MIXER=0 to disable)\n",
                            st.spans.size());
                }
            }
        }
    }

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_reset_graphs(ggml_backend_t backend) {
    if (!ggml_backend_is_cuda(backend)) {
        return 0;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
    int n_cleared = 0;
#ifdef USE_CUDA_GRAPH
    for (const auto & [key, graph] : cuda_ctx->cuda_graphs) {
        if (graph && graph->instance != nullptr) {
            n_cleared++;
        }
    }
    cuda_ctx->cuda_graphs.clear();
#endif
    return n_cleared;
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU: each reports the memory of a card of its own of total/N
    ggml_cuda_virtual_memory(device, free, total);
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err == cudaErrorNotSupported) {
        // a platform without read-only registration (cudaDevAttrHostRegisterReadOnlySupported 0): registered read-write
        (void)cudaGetLastError();
        err = cudaHostRegister(buffer, size, cudaHostRegisterPortable);
    }
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}

// Read-in-place host memory (NemoChonk's cold experts, src/models/nemochonk.cpp): a range of a model's mapped weights
// registered with the runtime, for reading by the kernels of every device, and a buffer of one device's type over it so that
// the scheduler keeps the nodes that read it on that device. Nothing is allocated, copied or freed by the buffer. Tensors
// are placed in it by hand (tensor->buffer, tensor->data): init_tensor would pad a quantized tensor, which writes. The range
// is page aligned by the caller; the kernels reach it by the address it has on the host (unified addressing).
bool ggml_backend_cuda_register_host_range(void * ptr, size_t size) {
#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
#if defined(GGML_USE_MUSA)
    const unsigned mapped = 0;
#else
    const unsigned mapped = cudaHostRegisterMapped;
#endif
    cudaError_t err = cudaHostRegister(ptr, size, cudaHostRegisterPortable | mapped | cudaHostRegisterReadOnly);
    if (err == cudaErrorNotSupported) {
        (void)cudaGetLastError();
        err = cudaHostRegister(ptr, size, cudaHostRegisterPortable | mapped);
    }
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: failed to register %.2f MiB of host memory: %s\n", __func__, size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(ptr);
    GGML_UNUSED(size);
    return false;
#endif
}

void ggml_backend_cuda_unregister_host_range(void * ptr) {
    if (cudaHostUnregister(ptr) != cudaSuccess) {
        (void)cudaGetLastError();
    }
}

ggml_backend_buffer_t ggml_backend_cuda_buffer_from_host_range(ggml_backend_buffer_type_t buft, void * base, size_t size) {
    if (!buft || !ggml_backend_buft_is_cuda(buft)) {
        return nullptr;
    }
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;
    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, base, /*owned =*/ false);
    ctx->host_range = true;
    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

bool ggml_cuda_buffer_is_host_range(ggml_backend_buffer_t buffer) {
    return buffer && ggml_backend_buffer_is_cuda(buffer) && ((ggml_backend_cuda_buffer_context *) buffer->context)->host_range;
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

#if !defined(GGML_USE_MUSA)
static ggml_backend_buffer_t ggml_backend_cuda_dev_mapped_buffer_alloc(ggml_backend_dev_t dev, size_t size) {
    return ggml_backend_cuda_mapped_buffer_alloc(((ggml_backend_cuda_device_context *) dev->context)->device, size);
}
#endif

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system (read once at init: ggml_cuda_init)
    // Check if UMA is explicitly enabled via environment variable
    bool uma_env = getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr;
    bool is_uma = ggml_cuda_info().devices[ctx->device].prop_integrated || uma_env;

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU: each reports the memory of a card of its own of total/N
    ggml_cuda_virtual_memory(ctx->device, free, total);
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    // read once at init (ggml_cuda_init): the scheduler asks the device type for every hosted MoE node of every graph,
    // and a cudaGetDeviceProperties call costs ~1.3 ms on CUDA (2,698 calls in 15 s of MTP generation on an RTX 4090)
    return ggml_cuda_info().devices[ctx->device].prop_integrated
        ? GGML_BACKEND_DEVICE_TYPE_IGPU
        : GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    bool host_buffer = getenv("GGML_CUDA_NO_PINNED") == nullptr;
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    if (op->src[0]->type == GGML_TYPE_BF16 && ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU) {
                        return false;
                    }
                    return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F16 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 && !ggml_cuda_op_mul_mat_use_fwht(op)) {
                    return false;
                }
                if (op->op == GGML_OP_MUL_MAT_ID && ggml_get_op_params_i32(op, 3) == GGML_PREC_F32) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && b->type == GGML_TYPE_F32) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_K:
                    case GGML_TYPE_IQ3_KS:
                    case GGML_TYPE_IQ4_K:
                    case GGML_TYPE_IQ5_K:
                    case GGML_TYPE_IQ6_K:
                    case GGML_TYPE_IQ4_KS:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                // rows kept quantized (ggml_get_rows_raw): CPU only
                if (ggml_is_quantized(op->type)) {
                    return false;
                }
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_K:
                    case GGML_TYPE_IQ3_KS:
                    case GGML_TYPE_IQ4_K:
                    case GGML_TYPE_IQ5_K:
                    case GGML_TYPE_IQ6_K:
                    case GGML_TYPE_IQ4_KS:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               op->src[0]->type == GGML_TYPE_F32
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_Q8_0 || src0_type == GGML_TYPE_Q4_0) && src1_type == GGML_TYPE_F16 &&
                        ggml_is_contiguous(op->src[1]) && op->src[0]->nb[0] == ggml_type_size(src0_type)) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            }
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            return true;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16;
            }
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            }
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            }
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_SSM_CONV_DIL:
            return ggml_cuda_ssm_conv_dil_supported(op);
        case GGML_OP_PLE_MIX:
            return ggml_cuda_ple_mix_supported(op);
        case GGML_OP_DFLASH_CONV:
            return true;
        case GGML_OP_CONT:
            return true;
        case GGML_OP_DIAG_MASK_INF:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
            return (ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]));
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return true;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return ggml_is_contiguously_allocated(op->src[0]);
        case GGML_OP_TOP_K:
#if defined(GGML_USE_HIP) || defined(GGML_CUDA_USE_CUB)
            return true;
#else
            return op->src[0]->ne[0] <= 1024;
#endif // defined(GGML_USE_HIP) || defined(GGML_CUDA_USE_CUB)
        case GGML_OP_ARGSORT:
#ifndef GGML_CUDA_USE_CUB
            {
                // bitonic path: the padded row must fit in shared memory
                int64_t ncols_pad = 1;
                while (ncols_pad < op->src[0]->ne[0]) {
                    ncols_pad *= 2;
                }
                return ncols_pad * sizeof(int) <= ggml_cuda_info().devices[dev_ctx->device].smpb;
            }
#else
            return true;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            return true;
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && (op->src[3] == nullptr || op->src[3]->type == GGML_TYPE_F32) &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_DIAG:
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
        case GGML_OP_QSA_SELECT:
            return true;
        case GGML_OP_QSA_DECODE:
            return ggml_cuda_qsa_decode_supported(op);
        case GGML_OP_TP_ADD_PEER:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) ||
           (ggml_backend_buft_is_cuda_mapped(buft) && buft->device == dev) ||
           (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    if (!ggml_cuda_moe_hosted_wait(nullptr, event->context, -1)) {
        CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
    }
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        for (int id = 0; id < info.device_count; ++id) {
            if (blackwell_mma_available(info.devices[id].cc)) {
                features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
                break;
            }
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

// the gated delta nets' deferred commits made apart, from llama_memory_recurrent (gated_delta_net.cuh); ref: a tensor of
// the device's states
static bool ggml_backend_cuda_gdn_commit(const ggml_tensor * ref, float * const * states, float * const * stashes,
        int n_layers, int S_v, int H, int n_k_heads, int64_t row, int64_t w, int n_prefix, int half) {
    if (ref == nullptr || ref->buffer == nullptr || !ggml_backend_buffer_is_cuda(ref->buffer)) {
        return false;
    }
    const int device = ((const ggml_backend_cuda_buffer_context *) ref->buffer->context)->device;
    return ggml_cuda_gdn_commit_async(device, states, stashes, n_layers, S_v, H, n_k_heads, row, w, n_prefix, half);
}

static void ggml_backend_cuda_gdn_commit_wait(const ggml_tensor * ref) {
    if (ref != nullptr && ref->buffer != nullptr && ggml_backend_buffer_is_cuda(ref->buffer)) {
        ggml_cuda_gdn_commit_wait(((const ggml_backend_cuda_buffer_context *) ref->buffer->context)->device);
    }
}

// GGML_CUDA_DRAFT_HEAD_SCREEN: the 2-bit screening copy of an MTP draft's cut LM head, built when the model is loaded
// (llama, for a head with d2t); false when the variable is off or the head does not qualify (mmvq.cu)
static bool ggml_backend_cuda_head_screen_prepare(const ggml_tensor * w) {
    if (w == nullptr || w->buffer == nullptr || !ggml_backend_buffer_is_cuda(w->buffer)) {
        return false;
    }
    const ggml_backend_cuda_buffer_context * buf_ctx = (const ggml_backend_cuda_buffer_context *) w->buffer->context;
    return ggml_cuda_head_screen_prepare(w, buf_ctx->device);
}

// GGML_CUDA_HEAD_PRUNE: the 4-bit copy of a model's LM head (Q8_0), built when the model is loaded (llama, for a head
// without d2t on a CUDA / HIP device); false when the variable is off or the head does not qualify (mmvq.cu)
static bool ggml_backend_cuda_head_prune_prepare(const ggml_tensor * w) {
    if (w == nullptr || w->buffer == nullptr || !ggml_backend_buffer_is_cuda(w->buffer)) {
        return false;
    }
    const ggml_backend_cuda_buffer_context * buf_ctx = (const ggml_backend_cuda_buffer_context *) w->buffer->context;
    return ggml_cuda_head_prune_prepare(w, buf_ctx->device);
}

static bool ggml_backend_cuda_head_prune_is_planar(const ggml_tensor * w) {
    return w != nullptr && ggml_cuda_head_prune_planar(w);
}

// see ggml_backend_cuda_context::nt_weights; GGML_CUDA_NT_WEIGHTS=0: normal loads (with GGML_CUDA_MOE_MALL_PREFETCH: in
// case a non-temporal load, MALL NOALLOC on gfx11, does not hit what the merge's warm-up left in the infinity cache)
static void ggml_backend_cuda_set_weights_read_once(ggml_backend_t backend, bool read_once) {
    static const bool nt_on = !getenv("GGML_CUDA_NT_WEIGHTS") || atoi(getenv("GGML_CUDA_NT_WEIGHTS")) != 0;
    if (backend && ggml_backend_is_cuda(backend)) {
        ((ggml_backend_cuda_context *) backend->context)->nt_weights = read_once && nt_on;
    }
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_register_host_range") == 0) {
        return (void *)ggml_backend_cuda_register_host_range;
    }
    if (strcmp(name, "ggml_backend_unregister_host_range") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_range;
    }
    if (strcmp(name, "ggml_backend_buffer_from_host_range") == 0) {
        return (void *)ggml_backend_cuda_buffer_from_host_range;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    if (strcmp(name, "ggml_backend_set_weights_read_once") == 0) {
        return (void *)ggml_backend_cuda_set_weights_read_once;
    }
    if (strcmp(name, "ggml_backend_cuda_runtime_is_hrx") == 0) {
        return (void *)ggml_cuda_runtime_is_hrx;
    }
    if (strcmp(name, "ggml_backend_cuda_gdn_commit") == 0) {
        return (void *)ggml_backend_cuda_gdn_commit;
    }
    if (strcmp(name, "ggml_backend_cuda_gdn_commit_wait") == 0) {
        return (void *)ggml_backend_cuda_gdn_commit_wait;
    }
    if (strcmp(name, "ggml_backend_cuda_head_screen_prepare") == 0) {
        return (void *)ggml_backend_cuda_head_screen_prepare;
    }
    if (strcmp(name, "ggml_backend_cuda_head_prune_prepare") == 0) {
        return (void *)ggml_backend_cuda_head_prune_prepare;
    }
    if (strcmp(name, "ggml_backend_cuda_head_prune_is_planar") == 0) {
        return (void *)ggml_backend_cuda_head_prune_is_planar;
    }
    if (strcmp(name, "ggml_backend_set_tensors_async") == 0) {
        return (void *)ggml_backend_cuda_set_tensors_async;
    }
    if (strcmp(name, "ggml_backend_host_rows_buffer") == 0) {
        return (void *)ggml_cuda_host_rows_buffer;
    }
    if (strcmp(name, "ggml_backend_host_rows_task") == 0) {
        return (void *)ggml_cuda_host_rows_task;
    }
#if !defined(GGML_USE_MUSA)
    if (strcmp(name, "ggml_backend_dev_mapped_buffer_alloc") == 0) {
        return (void *)ggml_backend_cuda_dev_mapped_buffer_alloc;
    }
#endif
    // the DFlash2 drafter on the GPU (dflash2.cu, Strata's round); none under the HRX runtime: its drafts there have nothing
    // to do with the target's (13 Dec., 7900 XT, Qwen4-35B-A3B: acceptance 0, the first draft never the ggml drafter's, 0.1
    // of the top-16 in common, with or without its graph, the taps through the host or coherent mapped memory; cause not
    // found). Without these entry points LLAMA_DFLASH_PACK is ignored and the ggml drafter runs on the card.
    // GGML_CUDA_DFLASH2_HRX=1 (test, 15 Dec.): offered under HRX too (its kernel arguments at 8 mod 16 were read wrong,
    // ROCm/hrx-system#3846, fixed upstream by #3875)
    if (strcmp(name, "ggml_backend_cuda_transient_buffer_alloc") == 0) {
        return (void *) ggml_backend_cuda_transient_buffer_alloc;
    }
    static const bool df2_hrx = getenv("GGML_CUDA_DFLASH2_HRX") && atoi(getenv("GGML_CUDA_DFLASH2_HRX")) != 0;
    if (!ggml_cuda_runtime_is_hrx() || df2_hrx) {
        static const struct { const char * n; void * f; } df2[] = {
            { "ggml_backend_cuda_dflash2_init",            (void *) ggml_backend_cuda_dflash2_init },
            { "ggml_backend_cuda_dflash2_init_tensors",    (void *) ggml_backend_cuda_dflash2_init_tensors },
            { "ggml_backend_cuda_dflash2_bind_tok_embd",   (void *) ggml_backend_cuda_dflash2_bind_tok_embd },
            { "ggml_backend_cuda_dflash2_free",            (void *) ggml_backend_cuda_dflash2_free },
            { "ggml_backend_cuda_dflash2_taps",            (void *) ggml_backend_cuda_dflash2_taps },
            { "ggml_backend_cuda_dflash2_mask_token",      (void *) ggml_backend_cuda_dflash2_mask_token },
            { "ggml_backend_cuda_dflash2_reset",           (void *) ggml_backend_cuda_dflash2_reset },
            { "ggml_backend_cuda_dflash2_reset_slot",      (void *) ggml_backend_cuda_dflash2_reset_slot },
            { "ggml_backend_cuda_dflash2_truncate",        (void *) ggml_backend_cuda_dflash2_truncate },
            { "ggml_backend_cuda_dflash2_truncate_slot",   (void *) ggml_backend_cuda_dflash2_truncate_slot },
            { "ggml_backend_cuda_dflash2_set_max_drafts",  (void *) ggml_backend_cuda_dflash2_set_max_drafts },
            { "ggml_backend_cuda_dflash2_context_host",    (void *) ggml_backend_cuda_dflash2_context_host },
            { "ggml_backend_cuda_dflash2_context_host_slot", (void *) ggml_backend_cuda_dflash2_context_host_slot },
            { "ggml_backend_cuda_dflash2_ptrs_local",      (void *) ggml_backend_cuda_dflash2_ptrs_local },
            { "ggml_backend_cuda_dflash2_context_dev",     (void *) ggml_backend_cuda_dflash2_context_dev },
            { "ggml_backend_cuda_dflash2_context_dev_slot", (void *) ggml_backend_cuda_dflash2_context_dev_slot },
            { "ggml_backend_cuda_dflash2_context_dev_rows_slot", (void *) ggml_backend_cuda_dflash2_context_dev_rows_slot },
            { "ggml_backend_cuda_dflash2_draft",           (void *) ggml_backend_cuda_dflash2_draft },
            { "ggml_backend_cuda_dflash2_draft_batch",     (void *) ggml_backend_cuda_dflash2_draft_batch },
            { "ggml_backend_cuda_dflash2_read_dev_taps",   (void *) ggml_backend_cuda_dflash2_read_dev_taps },
            { "ggml_backend_cuda_dflash2_state_size",      (void *) ggml_backend_cuda_dflash2_state_size },
            { "ggml_backend_cuda_dflash2_get_state",       (void *) ggml_backend_cuda_dflash2_get_state },
            { "ggml_backend_cuda_dflash2_get_state_slot",  (void *) ggml_backend_cuda_dflash2_get_state_slot },
            { "ggml_backend_cuda_dflash2_set_state",       (void *) ggml_backend_cuda_dflash2_set_state },
            { "ggml_backend_cuda_dflash2_set_state_slot",  (void *) ggml_backend_cuda_dflash2_set_state_slot },
            { "ggml_backend_cuda_dflash2_set_init_moe_session", (void *) ggml_backend_cuda_dflash2_set_init_moe_session },
            { "ggml_backend_cuda_dflash2_prepare_evict",   (void *) ggml_backend_cuda_dflash2_prepare_evict },
            { "ggml_backend_cuda_dflash2_bind_moe_cache",  (void *) ggml_backend_cuda_dflash2_bind_moe_cache },
            { "ggml_backend_cuda_dflash2_evict_vram",      (void *) ggml_backend_cuda_dflash2_evict_vram },
            { "ggml_backend_cuda_dflash2_restore_vram",    (void *) ggml_backend_cuda_dflash2_restore_vram },
            { "ggml_backend_cuda_dflash2_is_evicted",      (void *) ggml_backend_cuda_dflash2_is_evicted },
            { "ggml_backend_cuda_dflash2_evictable_bytes", (void *) ggml_backend_cuda_dflash2_evictable_bytes },
            { "ggml_backend_cuda_dflash2_debug_top",       (void *) ggml_backend_cuda_dflash2_debug_top },
            { "ggml_backend_cuda_dflash2_debug_rows",      (void *) ggml_backend_cuda_dflash2_debug_rows },
            { "ggml_backend_cuda_dspine2_init_gguf",      (void *) ggml_backend_cuda_dspine2_init_gguf },
            { "ggml_backend_cuda_dspine2_free",           (void *) ggml_backend_cuda_dspine2_free },
            { "ggml_backend_cuda_dspine2_taps",           (void *) ggml_backend_cuda_dspine2_taps },
            { "ggml_backend_cuda_dspine2_mask_token",     (void *) ggml_backend_cuda_dspine2_mask_token },
            { "ggml_backend_cuda_dspine2_set_topk_cand",  (void *) ggml_backend_cuda_dspine2_set_topk_cand },
            { "ggml_backend_cuda_dspine2_draft",          (void *) ggml_backend_cuda_dspine2_draft },
            { "ggml_backend_cuda_dspine2_debug_dump",     (void *) ggml_backend_cuda_dspine2_debug_dump },
            { "ggml_backend_cuda_dspine2_last_timing_ms", (void *) ggml_backend_cuda_dspine2_last_timing_ms },
            { "ggml_backend_cuda_dspine2_state_buffers",  (void *) ggml_backend_cuda_dspine2_state_buffers },
            { "ggml_backend_cuda_dspine2_reset_state",    (void *) ggml_backend_cuda_dspine2_reset_state },
            { "ggml_backend_cuda_dspine2_commit_step",    (void *) ggml_backend_cuda_dspine2_commit_step },
            { "ggml_backend_cuda_dspine2_draft_state",    (void *) ggml_backend_cuda_dspine2_draft_state },
            { "ggml_backend_cuda_qsa_sel_sink_set",       (void *) ggml_backend_cuda_qsa_sel_sink_set },
        };
        for (const auto & e : df2) {
            if (strcmp(name, e.n) == 0) {
                return e.f;
            }
        }
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
#if !defined(GGML_USE_MUSA)
        ggml_moe_cache_register(&reg);
#endif
        ggml_moe_cache.mapped_host_register      = ggml_cuda_mapped_host_register;
        ggml_moe_cache.mapped_host_unregister    = ggml_cuda_mapped_host_unregister;
        ggml_moe_cache.mapped_host_is_registered = ggml_cuda_mapped_host_is_registered;
        ggml_moe_cache.down_set_col_mxfp4        = ggml_cuda_down_set_col_mxfp4;
        ggml_moe_cache.down_is_col_mxfp4         = ggml_cuda_down_is_col_mxfp4;
    }

    return &reg;
}

void ggml_cuda_qattn_i8_bench(int device);

ggml_backend_t ggml_backend_cuda_init(int device) {
    // the bench of the int8 QSA attention kernel (qattn-i8.cu), then nothing else
    if (getenv("GGML_CUDA_QATTN_BENCH")) {
        ggml_cuda_qattn_i8_bench(device);
        exit(0);
    }
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)

void * ggml_cuda_host_alloc_mapped(size_t size) {
    void * p = nullptr;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        if (cudaSetDevice(0) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
    }
    if (cudaHostAlloc(&p, size, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    return p;
}

// ---------------------------------------------------------------------------------------------------------------------
// WP 1.3 (GGML_CUDA_EMBED_MAPPED_HOST=1): Zero-copy mapped-host tensor registry
// ---------------------------------------------------------------------------------------------------------------------
namespace {
struct ggml_cuda_mapped_host_entry {
    uintptr_t host_begin;
    uintptr_t host_end;
    uintptr_t dev_base;
    bool      did_register;
};
std::mutex g_mapped_host_mu;
std::vector<ggml_cuda_mapped_host_entry> g_mapped_host_entries;
std::atomic<int> g_mapped_host_count{0};

std::mutex g_down_col_mu;
std::unordered_set<const void *> g_down_col_set;
std::unordered_set<const void *> g_down_vram_col_set;
std::atomic<int> g_down_col_count{0};
std::atomic<int> g_down_vram_col_count{0};
}

bool ggml_cuda_mapped_host_register(const void * ptr, size_t size) {
    if (!ptr || size == 0) {
        return false;
    }
    const uintptr_t addr = (uintptr_t) ptr;
    {
        std::lock_guard<std::mutex> lk(g_mapped_host_mu);
        for (const auto & e : g_mapped_host_entries) {
            if (addr >= e.host_begin && addr + size <= e.host_end) {
                return true;
            }
        }
    }
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        if (cudaSetDevice(0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    void * dev_ptr = nullptr;
    bool did_register = false;
    // First check if ptr is already mapped/pinned (e.g., allocated via CUDA_Host / hipHostMallocMapped).
    if (cudaHostGetDevicePointer(&dev_ptr, (void *) ptr, 0) != cudaSuccess || dev_ptr == nullptr) {
        (void) cudaGetLastError();
        // Otherwise try page-aligned host registration with Mapped | Portable (respects OS page-lock ceilings).
        const size_t page = 4096;
        const uintptr_t aligned_begin = addr & ~(page - 1);
        const uintptr_t aligned_end   = (addr + size + page - 1) & ~(page - 1);
        const size_t    reg_size      = (size_t) (aligned_end - aligned_begin);
        unsigned int flags = cudaHostRegisterMapped | cudaHostRegisterPortable;
#ifdef cudaHostRegisterReadOnly
        cudaError_t err = cudaHostRegister((void *) aligned_begin, reg_size, flags | cudaHostRegisterReadOnly);
        if (err == cudaErrorNotSupported || err == cudaErrorInvalidValue) {
            (void) cudaGetLastError();
            err = cudaHostRegister((void *) aligned_begin, reg_size, flags);
        }
#else
        cudaError_t err = cudaHostRegister((void *) aligned_begin, reg_size, flags);
#endif
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_INFO("%s: mapped host registration failed for %.1f MiB (err=%d); falling back to CPU GET_ROWS\n",
                    __func__, size / 1048576.0, (int) err);
            return false;
        }
        void * aligned_dev = nullptr;
        if (cudaHostGetDevicePointer(&aligned_dev, (void *) aligned_begin, 0) != cudaSuccess || aligned_dev == nullptr) {
            (void) cudaGetLastError();
            (void) cudaHostUnregister((void *) aligned_begin);
            GGML_LOG_INFO("%s: cudaHostGetDevicePointer failed for %.1f MiB; falling back to CPU GET_ROWS\n",
                    __func__, size / 1048576.0);
            return false;
        }
        did_register = true;
        std::lock_guard<std::mutex> lk(g_mapped_host_mu);
        g_mapped_host_entries.push_back({ aligned_begin, aligned_end, (uintptr_t) aligned_dev, true });
        g_mapped_host_count.store((int) g_mapped_host_entries.size(), std::memory_order_release);
        GGML_LOG_INFO("%s: registered mapped-host range %.1f MiB for zero-copy GPU GET_ROWS\n",
                __func__, reg_size / 1048576.0);
        return true;
    }
    std::lock_guard<std::mutex> lk(g_mapped_host_mu);
    g_mapped_host_entries.push_back({ addr, addr + size, (uintptr_t) dev_ptr, did_register });
    g_mapped_host_count.store((int) g_mapped_host_entries.size(), std::memory_order_release);
    GGML_LOG_INFO("%s: bound pre-mapped CUDA_Host range %.1f MiB for zero-copy GPU GET_ROWS\n",
            __func__, size / 1048576.0);
    return true;
}

void ggml_cuda_mapped_host_unregister(const void * ptr) {
    if (!ptr || g_mapped_host_count.load(std::memory_order_acquire) == 0) {
        return;
    }
    const uintptr_t addr = (uintptr_t) ptr;
    uintptr_t unreg_addr = 0;
    {
        std::lock_guard<std::mutex> lk(g_mapped_host_mu);
        for (auto it = g_mapped_host_entries.begin(); it != g_mapped_host_entries.end(); ++it) {
            if (addr >= it->host_begin && addr < it->host_end) {
                if (it->did_register) {
                    unreg_addr = it->host_begin;
                }
                g_mapped_host_entries.erase(it);
                g_mapped_host_count.store((int) g_mapped_host_entries.size(), std::memory_order_release);
                break;
            }
        }
    }
    if (unreg_addr != 0) {
        (void) cudaHostUnregister((void *) unreg_addr);
    }
}

bool ggml_cuda_mapped_host_is_registered(const void * ptr) {
    if (!ptr || g_mapped_host_count.load(std::memory_order_acquire) == 0) {
        return false;
    }
    const uintptr_t addr = (uintptr_t) ptr;
    std::lock_guard<std::mutex> lk(g_mapped_host_mu);
    for (const auto & e : g_mapped_host_entries) {
        if (addr >= e.host_begin && addr < e.host_end) {
            return true;
        }
    }
    return false;
}

const void * ggml_cuda_mapped_host_resolve(const void * host_ptr) {
    if (!host_ptr || g_mapped_host_count.load(std::memory_order_acquire) == 0) {
        return nullptr;
    }
    const uintptr_t addr = (uintptr_t) host_ptr;
    std::lock_guard<std::mutex> lk(g_mapped_host_mu);
    for (const auto & e : g_mapped_host_entries) {
        if (addr >= e.host_begin && addr < e.host_end) {
            return (const void *) (e.dev_base + (addr - e.host_begin));
        }
    }
    return nullptr;
}

// ---------------------------------------------------------------------------------------------------------------------
// WP 3.1 (GGML_MOE_SPARSE_W2=1): Column-major MXFP4 ffn_down_exps layout registry
// ---------------------------------------------------------------------------------------------------------------------
void ggml_cuda_down_set_col_mxfp4(const void * ptr, bool is_col) {
    if (!ptr) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_down_col_mu);
    if (is_col) {
        g_down_col_set.insert(ptr);
    } else {
        g_down_col_set.erase(ptr);
    }
    g_down_col_count.store((int) g_down_col_set.size(), std::memory_order_release);
}

bool ggml_cuda_down_is_col_mxfp4(const void * ptr) {
    if (!ptr || g_down_col_count.load(std::memory_order_acquire) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lk(g_down_col_mu);
    return g_down_col_set.find(ptr) != g_down_col_set.end();
}

void ggml_cuda_down_set_vram_col_mxfp4(const void * ptr, bool is_col) {
    if (!ptr) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_down_col_mu);
    if (is_col) {
        g_down_vram_col_set.insert(ptr);
    } else {
        g_down_vram_col_set.erase(ptr);
    }
    g_down_vram_col_count.store((int) g_down_vram_col_set.size(), std::memory_order_release);
}

bool ggml_cuda_down_is_vram_col_mxfp4(const void * ptr) {
    if (!ptr) {
        return false;
    }
    if (ggml_cuda_down_is_col_mxfp4(ptr)) {
        return true;
    }
    if (g_down_vram_col_count.load(std::memory_order_acquire) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lk(g_down_col_mu);
    return g_down_vram_col_set.find(ptr) != g_down_vram_col_set.end();
}
