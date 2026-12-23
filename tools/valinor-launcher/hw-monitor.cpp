#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "hw-monitor.h"

#include <windows.h>
#include <winternl.h>
#include <d3dkmthk.h>
#include <dxgi1_4.h>
#include <pdh.h>
#include <pdhmsg.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cwctype>
#include <map>
#include <set>
#include <tuple>
#include <vector>

namespace {

constexpr uint64_t MIB_BYTES = 1024ull * 1024ull;

struct TrackedAdapter {
    std::string name;
    uint32_t    vendor_id      = 0;
    uint32_t    device_id      = 0;
    LUID        luid           = { 0, 0 };
    std::wstring luid_tag_low; // lowercase "luid_0x00000000_0x0000c827"
    uint64_t    ded_vram_mib   = 0;
    bool        is_amd         = false;
    bool        is_discrete    = false;
};

static uint64_t ft_to_u64(const FILETIME & ft) {
    return ((uint64_t) ft.dwHighDateTime << 32) | (uint64_t) ft.dwLowDateTime;
}

static std::string wide_to_utf8(const wchar_t * ws) {
    if (!ws || !ws[0]) {
        return "";
    }
    int n = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) {
        return "";
    }
    std::string out((size_t) n - 1, '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), n, nullptr, nullptr);
    return out;
}

static std::wstring to_lower_w(const wchar_t * s) {
    std::wstring out;
    if (!s) {
        return out;
    }
    out.reserve(std::wcslen(s));
    while (*s) {
        out.push_back((wchar_t) std::towlower(*s++));
    }
    return out;
}

static std::wstring make_luid_tag_low(const LUID & luid) {
    wchar_t buf[64];
    std::swprintf(buf, 64, L"luid_0x%08x_0x%08x",
                  (unsigned int) luid.HighPart,
                  (unsigned int) luid.LowPart);
    return buf;
}

} // namespace

struct ValinorHwMonitor::Impl {
    // CPU delta state
    bool     has_prev_cpu = false;
    uint64_t prev_idle    = 0;
    uint64_t prev_kernel  = 0;
    uint64_t prev_user    = 0;

    // D3DKMT function pointers (loaded from gdi32.dll)
    HMODULE h_gdi32 = nullptr;
    HMODULE h_dxgi  = nullptr;
    PFND3DKMT_OPENADAPTERFROMLUID fn_open_luid  = nullptr;
    PFND3DKMT_CLOSEADAPTER        fn_close_adp  = nullptr;
    PFND3DKMT_QUERYADAPTERINFO    fn_query_info = nullptr;
    PFND3DKMT_QUERYSTATISTICS     fn_query_stat = nullptr;

    // PDH query for GPU Engine Utilization Percentage & LogicalDisk Read/Write Bytes/sec
    PDH_HQUERY   pdh_query       = nullptr;
    PDH_HCOUNTER pdh_gpu_cnt     = nullptr;
    PDH_HCOUNTER pdh_disk_rd_cnt = nullptr;
    PDH_HCOUNTER pdh_disk_wr_cnt = nullptr;
    bool         pdh_primed      = false;
    bool         pdh_collected   = false;

    std::vector<TrackedAdapter> adapters;
    int preferred_amd_index = 0;

    ~Impl() {
        if (pdh_query) {
            PdhCloseQuery(pdh_query);
            pdh_query = nullptr;
        }
        if (h_dxgi) {
            FreeLibrary(h_dxgi);
            h_dxgi = nullptr;
        }
        if (h_gdi32) {
            FreeLibrary(h_gdi32);
            h_gdi32 = nullptr;
        }
    }

    void init_adapters() {
        adapters.clear();
        h_gdi32 = LoadLibraryW(L"gdi32.dll");
        if (h_gdi32) {
            fn_open_luid  = (PFND3DKMT_OPENADAPTERFROMLUID) GetProcAddress(h_gdi32, "D3DKMTOpenAdapterFromLuid");
            fn_close_adp  = (PFND3DKMT_CLOSEADAPTER)        GetProcAddress(h_gdi32, "D3DKMTCloseAdapter");
            fn_query_info = (PFND3DKMT_QUERYADAPTERINFO)    GetProcAddress(h_gdi32, "D3DKMTQueryAdapterInfo");
            fn_query_stat = (PFND3DKMT_QUERYSTATISTICS)     GetProcAddress(h_gdi32, "D3DKMTQueryStatistics");
        }

        h_dxgi = LoadLibraryW(L"dxgi.dll");
        if (!h_dxgi) {
            return;
        }
        using PFN_CreateDXGIFactory1 = HRESULT(WINAPI *)(REFIID, void **);
        auto fn_create = (PFN_CreateDXGIFactory1) GetProcAddress(h_dxgi, "CreateDXGIFactory1");
        if (!fn_create) {
            return;
        }
        static const GUID kIID_IDXGIFactory1 = {
            0x770aae78, 0xf26f, 0x4dba, { 0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87 }
        };
        IDXGIFactory1 * factory = nullptr;
        if (FAILED(fn_create(kIID_IDXGIFactory1, (void **) &factory)) || !factory) {
            return;
        }

        std::set<std::tuple<uint32_t, uint32_t, uint32_t>> seen_bdf;
        for (UINT idx = 0; ; ++idx) {
            IDXGIAdapter1 * adapter = nullptr;
            if (factory->EnumAdapters1(idx, &adapter) == DXGI_ERROR_NOT_FOUND) {
                break;
            }
            if (!adapter) {
                continue;
            }
            DXGI_ADAPTER_DESC1 desc = {};
            if (SUCCEEDED(adapter->GetDesc1(&desc))) {
                const bool is_sw = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
                if (!is_sw) {
                    bool skip = false;
                    bool hybrid_igpu = false;

                    if (fn_open_luid && fn_close_adp && fn_query_info) {
                        D3DKMT_OPENADAPTERFROMLUID open = {};
                        open.AdapterLuid = desc.AdapterLuid;
                        if (fn_open_luid(&open) == 0 && open.hAdapter != 0) {
                            D3DKMT_ADAPTERTYPE atype = {};
                            D3DKMT_QUERYADAPTERINFO qtype = {};
                            qtype.hAdapter              = open.hAdapter;
                            qtype.Type                  = KMTQAITYPE_ADAPTERTYPE;
                            qtype.pPrivateDriverData    = &atype;
                            qtype.PrivateDriverDataSize = sizeof(atype);
                            if (fn_query_info(&qtype) == 0) {
                                if (!atype.RenderSupported && !atype.ComputeOnly) {
                                    skip = true;
                                }
                                if (atype.HybridIntegrated) {
                                    hybrid_igpu = true;
                                }
                            }

                            D3DKMT_ADAPTERADDRESS addr = {};
                            D3DKMT_QUERYADAPTERINFO qaddr = {};
                            qaddr.hAdapter              = open.hAdapter;
                            qaddr.Type                  = KMTQAITYPE_ADAPTERADDRESS;
                            qaddr.pPrivateDriverData    = &addr;
                            qaddr.PrivateDriverDataSize = sizeof(addr);
                            if (!skip && fn_query_info(&qaddr) == 0) {
                                auto bdf = std::make_tuple(addr.BusNumber, addr.DeviceNumber, addr.FunctionNumber);
                                if (seen_bdf.count(bdf)) {
                                    skip = true;
                                } else {
                                    seen_bdf.insert(bdf);
                                }
                            }

                            D3DKMT_CLOSEADAPTER close_arg = {};
                            close_arg.hAdapter = open.hAdapter;
                            fn_close_adp(&close_arg);
                        }
                    }

                    if (!skip) {
                        TrackedAdapter ta;
                        ta.name         = wide_to_utf8(desc.Description);
                        ta.vendor_id    = desc.VendorId;
                        ta.device_id    = desc.DeviceId;
                        ta.luid         = desc.AdapterLuid;
                        ta.luid_tag_low = make_luid_tag_low(desc.AdapterLuid);
                        ta.ded_vram_mib = (uint64_t) desc.DedicatedVideoMemory / MIB_BYTES;
                        ta.is_amd       = (desc.VendorId == 0x1002);
                        ta.is_discrete  = !hybrid_igpu && (ta.ded_vram_mib >= 4096);
                        adapters.push_back(std::move(ta));
                    }
                }
            }
            adapter->Release();
        }
        factory->Release();
    }

    void init_pdh() {
        if (PdhOpenQueryW(nullptr, 0, &pdh_query) != ERROR_SUCCESS) {
            pdh_query = nullptr;
            return;
        }
        bool any_cnt = false;
        if (PdhAddEnglishCounterW(pdh_query, L"\\GPU Engine(*)\\Utilization Percentage", 0, &pdh_gpu_cnt) == ERROR_SUCCESS) {
            any_cnt = true;
        } else {
            pdh_gpu_cnt = nullptr;
        }
        if (PdhAddEnglishCounterW(pdh_query, L"\\LogicalDisk(*)\\Disk Read Bytes/sec", 0, &pdh_disk_rd_cnt) == ERROR_SUCCESS) {
            any_cnt = true;
        } else {
            pdh_disk_rd_cnt = nullptr;
        }
        if (PdhAddEnglishCounterW(pdh_query, L"\\LogicalDisk(*)\\Disk Write Bytes/sec", 0, &pdh_disk_wr_cnt) == ERROR_SUCCESS) {
            any_cnt = true;
        } else {
            pdh_disk_wr_cnt = nullptr;
        }
        if (!any_cnt) {
            PdhCloseQuery(pdh_query);
            pdh_query = nullptr;
            return;
        }
        if (PdhCollectQueryData(pdh_query) == ERROR_SUCCESS) {
            pdh_primed = true;
        }
    }

    void collect_pdh() {
        pdh_collected = false;
        if (!pdh_query) {
            return;
        }
        if (PdhCollectQueryData(pdh_query) != ERROR_SUCCESS) {
            return;
        }
        if (!pdh_primed) {
            pdh_primed = true;
            return;
        }
        pdh_collected = true;
    }

    std::map<std::string, double> read_pdh_disk_map(PDH_HCOUNTER cnt) const {
        std::map<std::string, double> out;
        if (!pdh_collected || !cnt) {
            return out;
        }
        DWORD buf_size = 0;
        DWORD item_cnt = 0;
        PDH_STATUS st = PdhGetFormattedCounterArrayW(
            cnt, PDH_FMT_DOUBLE, &buf_size, &item_cnt, nullptr);
        if (st != (PDH_STATUS) PDH_MORE_DATA || buf_size == 0 || item_cnt == 0) {
            return out;
        }
        std::vector<uint8_t> raw(buf_size);
        auto * items = (PDH_FMT_COUNTERVALUE_ITEM_W *) raw.data();
        st = PdhGetFormattedCounterArrayW(
            cnt, PDH_FMT_DOUBLE, &buf_size, &item_cnt, items);
        if (st != ERROR_SUCCESS) {
            return out;
        }
        for (DWORD i = 0; i < item_cnt; ++i) {
            if ((items[i].FmtValue.CStatus != ERROR_SUCCESS &&
                 items[i].FmtValue.CStatus != PDH_CSTATUS_NEW_DATA) || !items[i].szName) {
                continue;
            }
            std::string nm = wide_to_utf8(items[i].szName);
            for (char & ch : nm) ch = (char) std::toupper((unsigned char) ch);
            const double val = items[i].FmtValue.doubleValue;
            if (std::isfinite(val) && val >= 0.0) {
                out[nm] = val;
            }
        }
        return out;
    }

    void query_disk_io(bool & has_disk, double & read_bps, double & write_bps,
                       std::string & hot_dev, double & hot_bps) const {
        has_disk  = false;
        read_bps  = 0.0;
        write_bps = 0.0;
        hot_dev.clear();
        hot_bps   = 0.0;
        if (!pdh_collected) {
            return;
        }
        const auto rd_map = read_pdh_disk_map(pdh_disk_rd_cnt);
        const auto wr_map = read_pdh_disk_map(pdh_disk_wr_cnt);
        if (auto it = rd_map.find("_TOTAL"); it != rd_map.end()) {
            read_bps = it->second;
            has_disk = true;
        }
        if (auto it = wr_map.find("_TOTAL"); it != wr_map.end()) {
            write_bps = it->second;
            has_disk  = true;
        }
        double best_w = -1.0;
        for (const auto & kv : wr_map) {
            if (kv.first == "_TOTAL") continue;
            if (kv.first.size() == 2 && kv.first[1] == ':' && kv.second > best_w) {
                best_w  = kv.second;
                hot_dev = kv.first;
                hot_bps = kv.second;
            }
        }
    }

    bool query_vram_d3dkmt(const LUID & luid, uint64_t & used_mib, uint64_t & total_mib) const {
        if (!fn_query_stat) {
            return false;
        }
        D3DKMT_QUERYSTATISTICS qa = {};
        qa.Type        = D3DKMT_QUERYSTATISTICS_ADAPTER;
        qa.AdapterLuid = luid;
        if (fn_query_stat(&qa) != 0) {
            return false;
        }
        const ULONG nb_seg = qa.QueryResult.AdapterInformation.NbSegments;
        uint64_t local_commit = 0;
        uint64_t local_limit  = 0;
        for (ULONG s = 0; s < nb_seg; ++s) {
            D3DKMT_QUERYSTATISTICS qs = {};
            qs.Type                    = D3DKMT_QUERYSTATISTICS_SEGMENT;
            qs.AdapterLuid             = luid;
            qs.QuerySegment.SegmentId  = s;
            if (fn_query_stat(&qs) == 0) {
                const auto & seg = qs.QueryResult.SegmentInformation;
                if (!seg.Aperture && seg.CommitLimit > 0) {
                    local_commit += (uint64_t) seg.BytesResident;
                    local_limit  += (uint64_t) seg.CommitLimit;
                }
            }
        }
        if (local_limit == 0) {
            return false;
        }
        used_mib  = local_commit / MIB_BYTES;
        total_mib = local_limit  / MIB_BYTES;
        return true;
    }

    // Returns map: lowercase luid tag -> max utilization across 3D/Compute engines (0..100)
    std::map<std::wstring, double> query_gpu_util_by_luid() {
        std::map<std::wstring, double> result;
        if (!pdh_collected || !pdh_gpu_cnt) {
            return result;
        }

        DWORD buf_size = 0;
        DWORD item_cnt = 0;
        PDH_STATUS st = PdhGetFormattedCounterArrayW(
            pdh_gpu_cnt, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, &buf_size, &item_cnt, nullptr);
        if (st != (PDH_STATUS) PDH_MORE_DATA || buf_size == 0 || item_cnt == 0) {
            return result;
        }

        std::vector<uint8_t> raw(buf_size);
        auto * items = (PDH_FMT_COUNTERVALUE_ITEM_W *) raw.data();
        st = PdhGetFormattedCounterArrayW(
            pdh_gpu_cnt, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, &buf_size, &item_cnt, items);
        if (st != ERROR_SUCCESS) {
            return result;
        }

        // Sum utilization per (luid, engtype) across all processes, then take max per luid.
        std::map<std::pair<std::wstring, std::wstring>, double> per_engine;
        for (DWORD i = 0; i < item_cnt; ++i) {
            if (items[i].FmtValue.CStatus != ERROR_SUCCESS &&
                items[i].FmtValue.CStatus != PDH_CSTATUS_NEW_DATA) {
                continue;
            }
            const double val = items[i].FmtValue.doubleValue;
            if (val <= 0.0) {
                continue;
            }
            const std::wstring name = to_lower_w(items[i].szName);
            const size_t lp = name.find(L"luid_0x");
            if (lp == std::wstring::npos || lp + 26 > name.size()) {
                continue;
            }
            // "luid_0x00000000_0x0000c827" is 26 chars
            const std::wstring luid_tag = name.substr(lp, 26);

            const size_t ep = name.find(L"engtype_");
            if (ep == std::wstring::npos) {
                continue;
            }
            const std::wstring eng = name.substr(ep + 8);
            // Ignore background timer/security engines; track 3D, Compute*, High Priority Compute, Copy
            const bool is_compute_or_3d =
                eng == L"3d" ||
                eng.find(L"compute") != std::wstring::npos ||
                eng == L"copy";
            if (!is_compute_or_3d) {
                continue;
            }
            per_engine[{ luid_tag, eng }] += val;
        }

        for (const auto & kv : per_engine) {
            const double clamped = std::min(100.0, std::max(0.0, kv.second));
            auto it = result.find(kv.first.first);
            if (it == result.end() || clamped > it->second) {
                result[kv.first.first] = clamped;
            }
        }
        return result;
    }

    double sample_cpu_pct() {
        FILETIME idle_ft = {}, kernel_ft = {}, user_ft = {};
        if (!GetSystemTimes(&idle_ft, &kernel_ft, &user_ft)) {
            return 0.0;
        }
        const uint64_t idle   = ft_to_u64(idle_ft);
        const uint64_t kernel = ft_to_u64(kernel_ft);
        const uint64_t user   = ft_to_u64(user_ft);

        double pct = 0.0;
        if (has_prev_cpu) {
            const uint64_t d_idle   = idle   - prev_idle;
            const uint64_t d_kernel = kernel - prev_kernel;
            const uint64_t d_user   = user   - prev_user;
            const uint64_t d_total  = d_kernel + d_user;
            if (d_total > 0) {
                const uint64_t d_active = (d_total > d_idle) ? (d_total - d_idle) : 0;
                pct = std::min(100.0, std::max(0.0, 100.0 * (double) d_active / (double) d_total));
            }
        }
        prev_idle    = idle;
        prev_kernel  = kernel;
        prev_user    = user;
        has_prev_cpu = true;
        return pct;
    }
};

ValinorHwMonitor::ValinorHwMonitor()
    : impl_(new Impl()) {
}

ValinorHwMonitor::~ValinorHwMonitor() {
    delete impl_;
    impl_ = nullptr;
}

void ValinorHwMonitor::init() {
    impl_->init_adapters();
    impl_->init_pdh();
    impl_->sample_cpu_pct(); // prime baseline
}

void ValinorHwMonitor::set_preferred_amd_index(int idx) {
    impl_->preferred_amd_index = idx;
}

ValinorHwTelemetry ValinorHwMonitor::sample() {
    ValinorHwTelemetry out;

    // 1. CPU %
    out.cpu_pct = impl_->sample_cpu_pct();

    // 2. RAM
    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        out.ram_total_mib = (uint64_t) ms.ullTotalPhys / MIB_BYTES;
        out.ram_avail_mib = (uint64_t) ms.ullAvailPhys / MIB_BYTES;
        out.ram_used_mib  = (out.ram_total_mib > out.ram_avail_mib)
            ? (out.ram_total_mib - out.ram_avail_mib)
            : 0;
        if (out.ram_total_mib > 0) {
            out.ram_pct = 100.0 * (double) out.ram_used_mib / (double) out.ram_total_mib;
        }
    }

    // 3. Collect PDH snapshot once for GPU utilization + LogicalDisk Read/Write
    impl_->collect_pdh();
    impl_->query_disk_io(out.has_disk, out.disk_read_bps, out.disk_write_bps,
                         out.disk_hot_write_dev, out.disk_hot_write_bps);

    // 4. GPU VRAM & Utilization
    const auto gpu_utils = impl_->query_gpu_util_by_luid();

    int best_idx = -1;
    int discrete_amd_seen = 0;

    for (size_t i = 0; i < impl_->adapters.size(); ++i) {
        const auto & adp = impl_->adapters[i];
        ValinorGpuTelemetry gt;
        gt.name        = adp.name;
        gt.vendor_id   = adp.vendor_id;
        gt.device_id   = adp.device_id;
        gt.luid_high   = adp.luid.HighPart;
        gt.luid_low    = adp.luid.LowPart;
        gt.is_amd      = adp.is_amd;
        gt.is_discrete = adp.is_discrete;

        uint64_t used_mib = 0, total_mib = 0;
        if (impl_->query_vram_d3dkmt(adp.luid, used_mib, total_mib)) {
            gt.vram_used_mib  = used_mib;
            gt.vram_total_mib = total_mib;
        } else {
            gt.vram_total_mib = adp.ded_vram_mib;
            gt.vram_used_mib  = 0;
        }
        if (gt.vram_total_mib > 0) {
            gt.vram_pct = std::min(100.0, 100.0 * (double) gt.vram_used_mib / (double) gt.vram_total_mib);
        }

        auto uit = gpu_utils.find(adp.luid_tag_low);
        if (uit != gpu_utils.end()) {
            gt.gpu_util_pct = uit->second;
        }

        if (gt.is_amd && gt.is_discrete) {
            if (discrete_amd_seen == impl_->preferred_amd_index) {
                best_idx = (int) out.all_gpus.size();
            }
            ++discrete_amd_seen;
        }

        out.all_gpus.push_back(std::move(gt));
    }

    // Fallback selection if preferred discrete AMD index wasn't hit:
    // pick discrete AMD with largest VRAM, else any AMD with largest VRAM, else any GPU with largest VRAM.
    if (best_idx < 0 && !out.all_gpus.empty()) {
        uint64_t best_score = 0;
        for (size_t i = 0; i < out.all_gpus.size(); ++i) {
            const auto & g = out.all_gpus[i];
            const uint64_t score = g.vram_total_mib + (g.is_amd ? 1000000ull : 0ull) + (g.is_discrete ? 500000ull : 0ull);
            if (best_idx < 0 || score > best_score) {
                best_idx   = (int) i;
                best_score = score;
            }
        }
    }

    if (best_idx >= 0) {
        out.has_gpu     = true;
        out.primary_gpu = out.all_gpus[(size_t) best_idx];
    }

    return out;
}
