#pragma once

// Clean-room LDS-only workgroup barrier for AMD RDNA3 (gfx11) and RDNA4 (gfx12) HIP kernels.
//
// Standard __syncthreads() emits global/L1 cache coherence fences on AMDGPU because the compiler
// cannot prove whether waves communicate only through LDS (__shared__) or also via global memory.
// At audited call sites where 100% of inter-wave communication before and after the barrier is
// strictly in LDS, scoping the release/acquire fences to the "local" address space with an explicit
// LDS wait avoids flushing L0/L1 caches on every tile iteration.
//
// STRICT AUDIT RULE: NEVER call ggml_lds_barrier() at sites that synchronize global-memory writes,
// host-coherent mailbox flags, or cross-GPU TP slots — keep __syncthreads() at all such sites.
//
// Compile-time A/B switch: define GGML_CUDA_LDS_BARRIER=0 to fall back to __syncthreads().

#ifndef GGML_CUDA_LDS_BARRIER
#define GGML_CUDA_LDS_BARRIER 1
#endif

static __device__ __forceinline__ void ggml_lds_barrier() {
#if GGML_CUDA_LDS_BARRIER && defined(GGML_USE_HIP) && defined(__HIP_DEVICE_COMPILE__) && defined(RDNA4)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#elif GGML_CUDA_LDS_BARRIER && defined(GGML_USE_HIP) && defined(__HIP_DEVICE_COMPILE__) && defined(RDNA3)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}
