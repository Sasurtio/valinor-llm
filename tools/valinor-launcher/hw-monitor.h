#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct ValinorGpuTelemetry {
    std::string name;
    uint32_t    vendor_id      = 0;
    uint32_t    device_id      = 0;
    int32_t     luid_high      = 0;
    uint32_t    luid_low       = 0;
    uint64_t    vram_used_mib  = 0;
    uint64_t    vram_total_mib = 0;
    double      vram_pct       = 0.0;
    double      gpu_util_pct   = 0.0;
    bool        is_discrete    = false;
    bool        is_amd         = false;
};

struct ValinorHwTelemetry {
    double   cpu_pct        = 0.0;
    uint64_t ram_used_mib   = 0;
    uint64_t ram_total_mib  = 0;
    uint64_t ram_avail_mib  = 0;
    double   ram_pct        = 0.0;

    // System disk read/write throughput (bytes/sec)
    bool        has_disk           = false;
    double      disk_read_bps      = 0.0;
    double      disk_write_bps     = 0.0;
    std::string disk_hot_write_dev;
    double      disk_hot_write_bps = 0.0;

    // Primary monitored GPU (first discrete AMD GPU, or largest free GPU)
    bool               has_gpu = false;
    ValinorGpuTelemetry primary_gpu;
    std::vector<ValinorGpuTelemetry> all_gpus;
};

class ValinorHwMonitor {
public:
    ValinorHwMonitor();
    ~ValinorHwMonitor();

    ValinorHwMonitor(const ValinorHwMonitor &) = delete;
    ValinorHwMonitor & operator=(const ValinorHwMonitor &) = delete;

    // Initialize DXGI/D3DKMT/PDH handles and take initial baseline sample.
    void init();

    // Collect a fresh sample (designed for 1 Hz polling).
    ValinorHwTelemetry sample();

    // Optionally prefer a specific AMD discrete GPU index (0-based among discrete AMD GPUs).
    void set_preferred_amd_index(int idx);

private:
    struct Impl;
    Impl * impl_ = nullptr;
};
