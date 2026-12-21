#pragma once

// Zero-overhead epoch-cached environment variable readers for dev hot-reconfiguration (POST /dev/reconfigure).
// Fast path: one relaxed atomic uint64_t load + predicted-not-taken branch (~0.3 ns).
// When POST /dev/reconfigure updates process env vars and calls ggml_dev_config_bump_epoch(),
// every reader refreshes automatically on its next invocation.

#include "ggml.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>

// Boolean env var with explicit default:
//   - unset -> default_val
//   - set   -> atoi(val) != 0
#define GGML_DEV_ENV_BOOL(var_name, env_str, default_val)                                  \
    const bool var_name = []() -> bool {                                                   \
        static std::atomic<uint64_t> _ggml_dev_ep{UINT64_MAX};                             \
        static std::atomic<bool>     _ggml_dev_val{default_val};                           \
        const uint64_t _cur = ggml_dev_config_epoch();                                     \
        if (_ggml_dev_ep.load(std::memory_order_relaxed) != _cur) {                        \
            const char * _e = std::getenv(env_str);                                        \
            const bool _v = _e ? (std::atoi(_e) != 0) : (default_val);                     \
            _ggml_dev_val.store(_v, std::memory_order_relaxed);                            \
            _ggml_dev_ep.store(_cur, std::memory_order_release);                           \
            return _v;                                                                     \
        }                                                                                  \
        return _ggml_dev_val.load(std::memory_order_relaxed);                              \
    }()

// Presence-only env var (true when env is set and non-empty, or set to non-zero; unset -> false).
// Note: matches llama.cpp `getenv("GGML_CUDA_DISABLE_GRAPHS") != nullptr` semantics while also
// allowing explicit "0" to disable via /dev/reconfigure without needing unsetenv.
#define GGML_DEV_ENV_SET(var_name, env_str)                                                \
    const bool var_name = []() -> bool {                                                   \
        static std::atomic<uint64_t> _ggml_dev_ep{UINT64_MAX};                             \
        static std::atomic<bool>     _ggml_dev_val{false};                                 \
        const uint64_t _cur = ggml_dev_config_epoch();                                     \
        if (_ggml_dev_ep.load(std::memory_order_relaxed) != _cur) {                        \
            const char * _e = std::getenv(env_str);                                        \
            const bool _v = (_e != nullptr && _e[0] != '\0' &&                             \
                             !(_e[0] == '0' && _e[1] == '\0'));                            \
            _ggml_dev_val.store(_v, std::memory_order_relaxed);                            \
            _ggml_dev_ep.store(_cur, std::memory_order_release);                           \
            return _v;                                                                     \
        }                                                                                  \
        return _ggml_dev_val.load(std::memory_order_relaxed);                              \
    }()

// int64_t env var with explicit default.
#define GGML_DEV_ENV_INT64(var_name, env_str, default_val)                                 \
    const int64_t var_name = []() -> int64_t {                                             \
        static std::atomic<uint64_t> _ggml_dev_ep{UINT64_MAX};                             \
        static std::atomic<int64_t>  _ggml_dev_val{default_val};                           \
        const uint64_t _cur = ggml_dev_config_epoch();                                     \
        if (_ggml_dev_ep.load(std::memory_order_relaxed) != _cur) {                        \
            const char * _e = std::getenv(env_str);                                        \
            const int64_t _v = (_e && _e[0] != '\0') ? std::atoll(_e) : (default_val);     \
            _ggml_dev_val.store(_v, std::memory_order_relaxed);                            \
            _ggml_dev_ep.store(_cur, std::memory_order_release);                           \
            return _v;                                                                     \
        }                                                                                  \
        return _ggml_dev_val.load(std::memory_order_relaxed);                              \
    }()

// int env var with explicit default.
#define GGML_DEV_ENV_INT(var_name, env_str, default_val)                                   \
    const int var_name = []() -> int {                                                     \
        static std::atomic<uint64_t> _ggml_dev_ep{UINT64_MAX};                             \
        static std::atomic<int>      _ggml_dev_val{default_val};                           \
        const uint64_t _cur = ggml_dev_config_epoch();                                     \
        if (_ggml_dev_ep.load(std::memory_order_relaxed) != _cur) {                        \
            const char * _e = std::getenv(env_str);                                        \
            const int _v = (_e && _e[0] != '\0') ? std::atoi(_e) : (default_val);          \
            _ggml_dev_val.store(_v, std::memory_order_relaxed);                            \
            _ggml_dev_ep.store(_cur, std::memory_order_release);                           \
            return _v;                                                                     \
        }                                                                                  \
        return _ggml_dev_val.load(std::memory_order_relaxed);                              \
    }()
