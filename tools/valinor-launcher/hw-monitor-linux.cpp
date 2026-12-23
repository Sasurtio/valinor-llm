#if !defined(_WIN32)

#include "hw-monitor.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

static std::string read_trimmed_file(const fs::path & p) {
    std::ifstream ifs(p);
    if (!ifs.is_open()) {
        return "";
    }
    std::string line;
    std::getline(ifs, line);
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
        line.pop_back();
    }
    return line;
}

static uint64_t read_u64_file(const fs::path & p, uint64_t fallback = 0) {
    const std::string s = read_trimmed_file(p);
    if (s.empty()) {
        return fallback;
    }
    try {
        size_t pos = 0;
        int base = (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) ? 16 : 10;
        return std::stoull(s, &pos, base);
    } catch (...) {
        return fallback;
    }
}

static std::string amd_device_friendly_name(uint32_t dev_id, uint64_t vram_total_mib) {
    switch (dev_id) {
        case 0x744C: return vram_total_mib >= 22000 ? "AMD Radeon RX 7900 XTX" : "AMD Radeon RX 7900 XT";
        case 0x7448: return "AMD Radeon RX 7900 GRE / PRO W7900";
        case 0x747E: return "AMD Radeon RX 7800 XT / 7700 XT";
        case 0x7480: return "AMD Radeon RX 7600";
        case 0x7550: return "AMD Radeon RX 9070 XT / 9070";
        case 0x7590: return "AMD Radeon RX 9060 XT";
        case 0x73AF: return "AMD Radeon RX 6900 XT / 6950 XT";
        case 0x73BF: return "AMD Radeon RX 6800 / 6800 XT / 6900 XT";
        case 0x73DF: return "AMD Radeon RX 6700 XT / 6750 XT";
        case 0x73EF: return "AMD Radeon RX 6650 XT";
        case 0x73FF: return "AMD Radeon RX 6600 / 6600 XT";
        case 0x1586: return "AMD Radeon 8060S (Strix Halo)";
        default: {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "AMD Radeon GPU (0x%04X)", dev_id);
            return buf;
        }
    }
}

static bool read_cpu_times(uint64_t & idle_out, uint64_t & total_out) {
    std::ifstream ifs("/proc/stat");
    if (!ifs.is_open()) {
        return false;
    }
    std::string tag;
    uint64_t user = 0, nice = 0, sys = 0, idle = 0, iowait = 0, irq = 0, softirq = 0, steal = 0;
    if (!(ifs >> tag >> user >> nice >> sys >> idle >> iowait >> irq >> softirq >> steal)) {
        return false;
    }
    if (tag != "cpu") {
        return false;
    }
    idle_out  = idle + iowait;
    total_out = user + nice + sys + idle + iowait + irq + softirq + steal;
    return true;
}

static void read_mem_info(uint64_t & total_mib, uint64_t & avail_mib, uint64_t & used_mib, double & pct) {
    total_mib = avail_mib = used_mib = 0;
    pct = 0.0;
    std::ifstream ifs("/proc/meminfo");
    if (!ifs.is_open()) {
        return;
    }
    uint64_t mem_total_kb = 0;
    uint64_t mem_avail_kb = 0;
    uint64_t mem_free_kb  = 0;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("MemTotal:", 0) == 0) {
            std::sscanf(line.c_str() + 9, "%llu", (unsigned long long *) &mem_total_kb);
        } else if (line.rfind("MemAvailable:", 0) == 0) {
            std::sscanf(line.c_str() + 13, "%llu", (unsigned long long *) &mem_avail_kb);
        } else if (line.rfind("MemFree:", 0) == 0) {
            std::sscanf(line.c_str() + 8, "%llu", (unsigned long long *) &mem_free_kb);
        }
    }
    if (mem_avail_kb == 0) {
        mem_avail_kb = mem_free_kb;
    }
    total_mib = mem_total_kb / 1024ULL;
    avail_mib = mem_avail_kb / 1024ULL;
    used_mib  = (total_mib > avail_mib) ? (total_mib - avail_mib) : 0;
    if (total_mib > 0) {
        pct = 100.0 * (double) used_mib / (double) total_mib;
    }
}

struct LinuxDrmCard {
    std::string card_name;
    fs::path    dev_dir;
    uint32_t    vendor_id = 0;
    uint32_t    device_id = 0;
    int         card_num  = 0;
};

static std::vector<LinuxDrmCard> discover_drm_cards() {
    std::vector<LinuxDrmCard> cards;
    std::error_code ec;
    fs::path drm("/sys/class/drm");
    if (!fs::is_directory(drm, ec)) {
        return cards;
    }
    for (const auto & entry : fs::directory_iterator(drm, ec)) {
        const std::string name = entry.path().filename().string();
        if (name.rfind("card", 0) != 0 || name.find('-') != std::string::npos) {
            continue;
        }
        int num = -1;
        try {
            num = std::stoi(name.substr(4));
        } catch (...) {
            continue;
        }
        fs::path dev_dir = entry.path() / "device";
        if (!fs::is_directory(dev_dir, ec)) {
            continue;
        }
        uint32_t vendor = (uint32_t) read_u64_file(dev_dir / "vendor", 0);
        uint32_t device = (uint32_t) read_u64_file(dev_dir / "device", 0);
        if (vendor == 0) {
            continue;
        }
        LinuxDrmCard c;
        c.card_name = name;
        c.dev_dir   = dev_dir;
        c.vendor_id = vendor;
        c.device_id = device;
        c.card_num  = num;
        cards.push_back(std::move(c));
    }
    std::sort(cards.begin(), cards.end(), [](const LinuxDrmCard & a, const LinuxDrmCard & b) {
        return a.card_num < b.card_num;
    });
    return cards;
}

} // namespace

struct ValinorHwMonitor::Impl {
    bool                      initialized       = false;
    bool                      has_prev_cpu      = false;
    uint64_t                  prev_cpu_idle     = 0;
    uint64_t                  prev_cpu_total    = 0;
    bool                      has_prev_disk     = false;
    std::chrono::steady_clock::time_point prev_disk_tp;
    std::map<std::string, std::pair<uint64_t, uint64_t>> prev_disk_secs;
    int                       preferred_amd_idx = -1;
    std::vector<LinuxDrmCard> cards;
};

ValinorHwMonitor::ValinorHwMonitor() : impl_(new Impl()) {}

ValinorHwMonitor::~ValinorHwMonitor() {
    delete impl_;
    impl_ = nullptr;
}

void ValinorHwMonitor::set_preferred_amd_index(int idx) {
    if (impl_) {
        impl_->preferred_amd_idx = idx;
    }
}

static void sample_linux_disk_io(
        bool & has_prev,
        std::chrono::steady_clock::time_point & prev_tp,
        std::map<std::string, std::pair<uint64_t, uint64_t>> & prev_secs,
        bool & has_disk,
        double & read_bps,
        double & write_bps,
        std::string & hot_dev,
        double & hot_bps) {
    has_disk  = false;
    read_bps  = 0.0;
    write_bps = 0.0;
    hot_dev.clear();
    hot_bps   = 0.0;

    std::ifstream ifs("/proc/diskstats");
    if (!ifs.is_open()) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    const double dt = has_prev
        ? std::chrono::duration<double>(now - prev_tp).count()
        : 0.0;

    std::map<std::string, std::pair<uint64_t, uint64_t>> cur;
    std::string line;
    double sum_r = 0.0, sum_w = 0.0;
    double best_w = -1.0;
    std::string best_dev;
    bool any = false;

    while (std::getline(ifs, line)) {
        std::istringstream iss(line);
        uint64_t maj = 0, min = 0;
        std::string name;
        if (!(iss >> maj >> min >> name)) continue;
        if (name.rfind("loop", 0) == 0 || name.rfind("ram", 0) == 0 ||
            name.rfind("zram", 0) == 0 || name.rfind("dm-", 0) == 0 ||
            name.rfind("sr", 0) == 0   || name.rfind("fd", 0) == 0) {
            continue;
        }
        std::error_code ec;
        if (!fs::exists(fs::path("/sys/block") / name, ec)) {
            continue;
        }
        uint64_t f3 = 0, f4 = 0, sec_r = 0, f6 = 0, f7 = 0, f8 = 0, sec_w = 0;
        if (!(iss >> f3 >> f4 >> sec_r >> f6 >> f7 >> f8 >> sec_w)) continue;
        cur[name] = { sec_r, sec_w };

        if (dt > 0.0) {
            auto pit = prev_secs.find(name);
            if (pit != prev_secs.end()) {
                const double r = (sec_r >= pit->second.first)
                    ? (double) (sec_r - pit->second.first) * 512.0 / dt : 0.0;
                const double w = (sec_w >= pit->second.second)
                    ? (double) (sec_w - pit->second.second) * 512.0 / dt : 0.0;
                sum_r += r;
                sum_w += w;
                any = true;
                if (w > best_w) {
                    best_w = w;
                    best_dev = name;
                }
            }
        }
    }

    if (!cur.empty()) {
        prev_secs.swap(cur);
        prev_tp  = now;
        has_prev = true;
    }
    if (any) {
        has_disk  = true;
        read_bps  = sum_r;
        write_bps = sum_w;
        if (!best_dev.empty()) {
            hot_dev = best_dev;
            hot_bps = best_w;
        }
    }
}

void ValinorHwMonitor::init() {
    if (!impl_ || impl_->initialized) {
        return;
    }
    impl_->initialized = true;
    impl_->has_prev_cpu = read_cpu_times(impl_->prev_cpu_idle, impl_->prev_cpu_total);
    bool dummy_has = false;
    double dr = 0.0, dw = 0.0, dhb = 0.0;
    std::string dhd;
    sample_linux_disk_io(impl_->has_prev_disk, impl_->prev_disk_tp, impl_->prev_disk_secs,
                         dummy_has, dr, dw, dhd, dhb);
    impl_->cards = discover_drm_cards();
}

ValinorHwTelemetry ValinorHwMonitor::sample() {
    ValinorHwTelemetry out;
    if (!impl_) {
        return out;
    }
    if (!impl_->initialized) {
        init();
    }

    // 1. CPU %
    uint64_t cur_idle = 0, cur_total = 0;
    if (read_cpu_times(cur_idle, cur_total)) {
        if (impl_->has_prev_cpu && cur_total > impl_->prev_cpu_total) {
            const uint64_t d_idle  = (cur_idle  >= impl_->prev_cpu_idle)  ? (cur_idle  - impl_->prev_cpu_idle)  : 0;
            const uint64_t d_total = cur_total - impl_->prev_cpu_total;
            const double busy = (d_total > d_idle) ? (double) (d_total - d_idle) : 0.0;
            out.cpu_pct = std::clamp(100.0 * busy / (double) d_total, 0.0, 100.0);
        }
        impl_->prev_cpu_idle  = cur_idle;
        impl_->prev_cpu_total = cur_total;
        impl_->has_prev_cpu   = true;
    }

    // 2. Host RAM
    read_mem_info(out.ram_total_mib, out.ram_avail_mib, out.ram_used_mib, out.ram_pct);

    // 2b. Disk Read/Write I/O
    sample_linux_disk_io(impl_->has_prev_disk, impl_->prev_disk_tp, impl_->prev_disk_secs,
                         out.has_disk, out.disk_read_bps, out.disk_write_bps,
                         out.disk_hot_write_dev, out.disk_hot_write_bps);

    // 3. AMD GPUs via DRM sysfs
    if (impl_->cards.empty()) {
        impl_->cards = discover_drm_cards();
    }
    for (const auto & card : impl_->cards) {
        ValinorGpuTelemetry g;
        g.vendor_id = card.vendor_id;
        g.device_id = card.device_id;
        g.is_amd    = (card.vendor_id == 0x1002);

        const uint64_t vram_total_b = read_u64_file(card.dev_dir / "mem_info_vram_total", 0);
        const uint64_t vram_used_b  = read_u64_file(card.dev_dir / "mem_info_vram_used", 0);
        g.vram_total_mib = vram_total_b / (1024ULL * 1024ULL);
        g.vram_used_mib  = vram_used_b  / (1024ULL * 1024ULL);
        if (g.vram_total_mib > 0) {
            g.vram_pct = std::clamp(100.0 * (double) g.vram_used_mib / (double) g.vram_total_mib, 0.0, 100.0);
        }
        g.gpu_util_pct = std::clamp((double) read_u64_file(card.dev_dir / "gpu_busy_percent", 0), 0.0, 100.0);
        g.is_discrete  = (g.vram_total_mib >= 2048);

        std::string pname = read_trimmed_file(card.dev_dir / "product_name");
        if (!pname.empty()) {
            g.name = pname;
        } else if (g.is_amd) {
            g.name = amd_device_friendly_name(g.device_id, g.vram_total_mib);
        } else {
            g.name = card.card_name;
        }
        out.all_gpus.push_back(std::move(g));
    }

    // Select primary GPU (prefer discrete AMD, then largest VRAM)
    int best_idx = -1;
    int amd_discrete_seen = 0;
    for (size_t i = 0; i < out.all_gpus.size(); ++i) {
        const auto & g = out.all_gpus[i];
        if (g.is_amd && g.is_discrete) {
            if (impl_->preferred_amd_idx >= 0 && amd_discrete_seen == impl_->preferred_amd_idx) {
                best_idx = (int) i;
                break;
            }
            if (best_idx < 0 || g.vram_total_mib > out.all_gpus[(size_t) best_idx].vram_total_mib) {
                best_idx = (int) i;
            }
            ++amd_discrete_seen;
        }
    }
    if (best_idx < 0 && !out.all_gpus.empty()) {
        best_idx = 0;
    }
    if (best_idx >= 0) {
        out.has_gpu     = true;
        out.primary_gpu = out.all_gpus[(size_t) best_idx];
    }

    return out;
}

#endif // !defined(_WIN32)
