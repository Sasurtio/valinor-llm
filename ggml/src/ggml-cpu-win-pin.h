#pragma once

// Windows physical-core affinity pinning, thread priority elevation, and active-spin helpers
// for MoE CPU worker pools and host dispatch threads (WP 1.1).
//
// Env var: GGML_CPU_WIN_PIN=1 (default 0 during staging; Linux OMP_PLACES/OMP_PROC_BIND untouched).
// Assigns each worker to a physical core's full SMT sibling mask via SetThreadGroupAffinity
// (supporting >64 logical CPUs and hybrid/multi-group topologies) and elevates priority to
// THREAD_PRIORITY_HIGHEST (+2), never THREAD_PRIORITY_TIME_CRITICAL (protects WDDM/UI).

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <immintrin.h>

typedef struct {
    int            initialized;
    int            enabled;
    int            n_cores;
    GROUP_AFFINITY cores[256];
} ggml_win_pin_topology_t;

static inline ggml_win_pin_topology_t * ggml_win_pin_topology_get(void) {
    static ggml_win_pin_topology_t topo;
    static volatile LONG init_state = 0; // 0 = uninit, 1 = initing, 2 = done

    if (InterlockedCompareExchange(&init_state, 0, 0) == 2) {
        return &topo;
    }
    if (InterlockedCompareExchange(&init_state, 1, 0) == 0) {
        const char * env = getenv("GGML_CPU_WIN_PIN");
        topo.enabled = (env != NULL && atoi(env) != 0) ? 1 : 0;
        topo.n_cores = 0;

        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
        if (len > 0 && GetLastError() == ERROR_INSUFFICIENT_BUFFER) {
            BYTE * buf = (BYTE *) malloc(len);
            if (buf != NULL) {
                if (GetLogicalProcessorInformationEx(RelationProcessorCore,
                        (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf, &len)) {
                    DWORD off = 0;
                    while (off < len && topo.n_cores < 256) {
                        PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX info =
                            (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (buf + off);
                        if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount > 0) {
                            // Keep full SMT sibling mask of the physical core so OS interrupts
                            // on one sibling do not hard-block the worker thread.
                            topo.cores[topo.n_cores++] = info->Processor.GroupMask[0];
                        }
                        if (info->Size == 0) {
                            break;
                        }
                        off += info->Size;
                    }
                }
                free(buf);
            }
        }
        topo.initialized = 1;
        InterlockedExchange(&init_state, 2);
    } else {
        while (InterlockedCompareExchange(&init_state, 0, 0) != 2) {
            _mm_pause();
        }
    }
    return &topo;
}

static inline bool ggml_win_pin_enabled(void) {
    return ggml_win_pin_topology_get()->enabled != 0;
}

static inline int ggml_win_pin_physical_core_count(void) {
    return ggml_win_pin_topology_get()->n_cores;
}

static inline void ggml_win_pin_current_thread(int core_idx, bool elevate_priority) {
    ggml_win_pin_topology_t * topo = ggml_win_pin_topology_get();
    if (!topo->enabled) {
        return;
    }
    HANDLE cur = GetCurrentThread();
    if (topo->n_cores > 0 && core_idx >= 0) {
        // Reserve physical cores 0..1 for Windows OS / WDDM / HIP / server main thread
        // when >= 6 physical cores exist. Never wrap excess threads onto already-pinned worker cores.
        const int base  = (topo->n_cores >= 6) ? 2 : 0;
        const int avail = topo->n_cores - base;
        if (core_idx < avail) {
            GROUP_AFFINITY ga = topo->cores[base + core_idx];
            SetThreadGroupAffinity(cur, &ga, NULL);
        }
    }
    if (elevate_priority) {
        // THREAD_PRIORITY_ABOVE_NORMAL (+1): reduces preemption jitter without starving
        // Windows WDDM, HIP runtime, or WIN_PAGE_CACHE paging threads (HIGHEST +2 starved WDDM!).
        SetThreadPriority(cur, THREAD_PRIORITY_ABOVE_NORMAL);
    }
}

static inline void ggml_win_pin_dispatch_thread(void) {
    ggml_win_pin_topology_t * topo = ggml_win_pin_topology_get();
    if (!topo->enabled) {
        return;
    }
    // Elevate priority slightly without pinning multiple dispatch/fin threads onto the same core;
    // leaving them unpinned lets Windows place them on the reserved OS/dispatch cores (0..1).
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
}

static inline void ggml_win_cpu_pause(void) {
    _mm_pause();
}

#else

static inline bool ggml_win_pin_enabled(void) { return false; }
static inline int  ggml_win_pin_physical_core_count(void) { return 0; }
static inline void ggml_win_pin_current_thread(int core_idx, bool elevate_priority) {
    (void) core_idx;
    (void) elevate_priority;
}
static inline void ggml_win_pin_dispatch_thread(void) {}
static inline void ggml_win_cpu_pause(void) {}

#endif
