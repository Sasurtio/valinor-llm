// valinor-memd: standalone persistent RAM-backed GGUF holder for fast engine iteration on Linux.
//
// Reads GGUF shards once from SSD (parallel O_DIRECT into sealed memfd_create RAM — 1x RAM usage,
// never double-cached in the page cache) and passes memfd descriptors to llama-server / llama-bench
// over a local Unix domain socket via SCM_RIGHTS.
//
// Survives GPU kernel crashes, hangs, segfaults, and full engine rebuilds. Zero dependency on
// ggml, llama, HIP, or ROCm — compiles in <1s and never needs rebuilding during engine iteration.

#if !defined(__linux__)
#include <cstdio>
int main() {
    std::fprintf(stderr, "valinor-memd is only supported on Linux (uses memfd_create + SCM_RIGHTS)\n");
    return 1;
}
#else

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "../../src/llama-memd-proto.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

static std::atomic<bool> g_stop_requested{false};
static int g_listen_fd = -1;

static void handle_signal(int) {
    g_stop_requested.store(true, std::memory_order_release);
    if (g_listen_fd >= 0) {
        shutdown(g_listen_fd, SHUT_RDWR);
    }
}

static std::string canonical_path(const std::string & p) {
    char buf[PATH_MAX];
    if (realpath(p.c_str(), buf) != nullptr) {
        return std::string(buf);
    }
    return p;
}

static std::string base_name(const std::string & p) {
    const size_t pos = p.find_last_of('/');
    return pos == std::string::npos ? p : p.substr(pos + 1);
}

// Expand GGUF split shard pattern `...-NNNNN-of-MMMMM.gguf` into all existing shards 00001..MMMMM.
static std::vector<std::string> expand_gguf_shards(const std::string & input_path, bool auto_shards) {
    std::vector<std::string> out;
    const std::string canon = canonical_path(input_path);
    if (!auto_shards) {
        out.push_back(canon);
        return out;
    }

    // Check suffix `-NNNNN-of-MMMMM.gguf` (19 chars before `.gguf` -> total 24 chars)
    const std::string ext = ".gguf";
    if (canon.size() > 24 && canon.compare(canon.size() - ext.size(), ext.size(), ext) == 0) {
        const size_t stem_end = canon.size() - ext.size();
        // Expect `-NNNNN-of-MMMMM` = 15 chars
        const size_t pat_pos = stem_end - 15;
        auto is5digits = [&](size_t off) {
            for (size_t i = 0; i < 5; ++i) {
                if (!std::isdigit(static_cast<unsigned char>(canon[off + i]))) {
                    return false;
                }
            }
            return true;
        };
        if (canon[pat_pos] == '-' && is5digits(pat_pos + 1) &&
            canon.compare(pat_pos + 6, 4, "-of-") == 0 && is5digits(pat_pos + 10)) {
            const int total = std::atoi(canon.substr(pat_pos + 10, 5).c_str());
            if (total >= 2 && total <= 9999) {
                const std::string prefix = canon.substr(0, pat_pos + 1);
                std::vector<std::string> found;
                for (int i = 1; i <= total; ++i) {
                    char tail[32];
                    std::snprintf(tail, sizeof(tail), "%05d-of-%05d.gguf", i, total);
                    const std::string cand = prefix + tail;
                    struct stat st{};
                    if (stat(cand.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
                        found.push_back(canonical_path(cand));
                    }
                }
                if (!found.empty()) {
                    return found;
                }
            }
        }
    }

    out.push_back(canon);
    return out;
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

struct cached_file {
    std::string path;
    int         memfd       = -1;
    void *      mlock_addr  = nullptr;
    size_t      file_size   = 0;
    uint64_t    dev         = 0;
    uint64_t    ino         = 0;
    int64_t     mtime_sec   = 0;
    int64_t     mtime_nsec  = 0;
    bool        mlocked     = false;
    uint64_t    hits        = 0;
    double      load_sec    = 0.0;

    ~cached_file() {
        if (mlock_addr != nullptr && mlock_addr != MAP_FAILED) {
            if (mlocked) {
                munlock(mlock_addr, file_size);
            }
            munmap(mlock_addr, file_size);
        }
        if (memfd >= 0) {
            close(memfd);
        }
    }
};

struct memd_server {
    int  n_threads    = 8;
    bool default_lock = false;

    std::mutex mu;
    std::condition_variable cv;
    std::map<std::string, std::shared_ptr<cached_file>> files;
    std::set<std::string> loading;
    std::atomic<uint64_t> total_hits{0};
    std::atomic<uint64_t> total_misses{0};

    static bool metadata_matches(const cached_file & e, const struct stat & st) {
        return e.file_size == static_cast<size_t>(st.st_size) &&
               e.dev == static_cast<uint64_t>(st.st_dev) &&
               e.ino == static_cast<uint64_t>(st.st_ino) &&
               e.mtime_sec == static_cast<int64_t>(st.st_mtim.tv_sec) &&
               e.mtime_nsec == static_cast<int64_t>(st.st_mtim.tv_nsec);
    }

    // Load a single file into a sealed memfd using parallel O_DIRECT reads (1x RAM usage).
    std::shared_ptr<cached_file> load_single_file(const std::string & canon, bool want_mlock, std::string & err) {
        struct stat st{};
        if (stat(canon.c_str(), &st) != 0) {
            err = "stat failed: " + std::string(strerror(errno));
            return nullptr;
        }
        if (!S_ISREG(st.st_mode)) {
            err = "not a regular file";
            return nullptr;
        }
        if (st.st_size <= 0) {
            err = "empty file";
            return nullptr;
        }

        const size_t file_size = static_cast<size_t>(st.st_size);
        const auto t0 = std::chrono::steady_clock::now();

        // Name starts with `valinor-gguf:` so /proc/self/maps clearly identifies memfd-backed shards
        std::string mname = "valinor-gguf:" + base_name(canon);
        if (mname.size() > 240) {
            mname.resize(240);
        }
        int mfd = memfd_create(mname.c_str(), MFD_CLOEXEC | MFD_ALLOW_SEALING);
        if (mfd < 0) {
            err = "memfd_create failed: " + std::string(strerror(errno));
            return nullptr;
        }
        if (ftruncate(mfd, static_cast<off_t>(file_size)) != 0) {
            err = "ftruncate(memfd) failed: " + std::string(strerror(errno));
            close(mfd);
            return nullptr;
        }

        void * rw_map = mmap(nullptr, file_size, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
        if (rw_map == MAP_FAILED) {
            err = "mmap(memfd) failed: " + std::string(strerror(errno));
            close(mfd);
            return nullptr;
        }

        // Prefer O_DIRECT to avoid polluting Linux page cache (prevents 2x RAM usage on 120 GiB CT121).
        const size_t align = std::max<size_t>(4096, static_cast<size_t>(st.st_blksize > 0 ? st.st_blksize : 4096));
        bool use_direct = (file_size >= align);
        int rfd = use_direct ? open(canon.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC) : -1;
        if (rfd >= 0) {
            // Probe first aligned block: some bind/overlay/FUSE mounts accept open(O_DIRECT) but fail pread(EINVAL).
            const ssize_t probe = pread(rfd, rw_map, align, 0);
            if (probe != static_cast<ssize_t>(align)) {
                close(rfd);
                rfd = -1;
                use_direct = false;
            }
        } else {
            use_direct = false;
        }
        if (rfd < 0) {
            rfd = open(canon.c_str(), O_RDONLY | O_CLOEXEC);
        }
        if (rfd < 0) {
            err = "open failed: " + std::string(strerror(errno));
            munmap(rw_map, file_size);
            close(mfd);
            return nullptr;
        }

        const size_t direct_end = use_direct ? (file_size & ~(align - 1)) : file_size;
        const size_t piece_bytes = (size_t(16) << 20); // 16 MiB chunks (aligned)
        const size_t n_pieces = (direct_end + piece_bytes - 1) / piece_bytes;

        std::atomic<size_t> next_piece{0};
        std::atomic<bool> failed{false};
        std::atomic<int> fail_errno{0};

        auto worker = [&]() {
            char * base = static_cast<char *>(rw_map);
            for (;;) {
                const size_t k = next_piece.fetch_add(1, std::memory_order_relaxed);
                if (k >= n_pieces || failed.load(std::memory_order_acquire)) {
                    break;
                }
                const size_t off = k * piece_bytes;
                const size_t len = std::min(piece_bytes, direct_end - off);
                size_t got = 0;
                while (got < len) {
                    const ssize_t n = pread(rfd, base + off + got, len - got, static_cast<off_t>(off + got));
                    if (n < 0) {
                        if (errno == EINTR) {
                            continue;
                        }
                        fail_errno.store(errno, std::memory_order_relaxed);
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                    if (n == 0) {
                        fail_errno.store(EIO, std::memory_order_relaxed);
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                    got += static_cast<size_t>(n);
                }
                if (!use_direct) {
                    (void) posix_fadvise(rfd, static_cast<off_t>(off), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
                }
            }
        };

        const int nt = std::max(1, std::min(n_threads, static_cast<int>(std::max<size_t>(1, n_pieces))));
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(nt - 1));
        for (int t = 1; t < nt; ++t) {
            pool.emplace_back(worker);
        }
        worker();
        for (auto & th : pool) {
            th.join();
        }
        close(rfd);

        // Read trailing unaligned bytes (if any) via buffered pread + DONTNEED
        if (!failed.load(std::memory_order_acquire) && direct_end < file_size) {
            int bfd = open(canon.c_str(), O_RDONLY | O_CLOEXEC);
            if (bfd < 0) {
                fail_errno.store(errno, std::memory_order_relaxed);
                failed.store(true, std::memory_order_release);
            } else {
                char * base = static_cast<char *>(rw_map);
                size_t off = direct_end;
                while (off < file_size) {
                    const ssize_t n = pread(bfd, base + off, file_size - off, static_cast<off_t>(off));
                    if (n < 0) {
                        if (errno == EINTR) {
                            continue;
                        }
                        fail_errno.store(errno, std::memory_order_relaxed);
                        failed.store(true, std::memory_order_release);
                        break;
                    }
                    if (n == 0) {
                        fail_errno.store(EIO, std::memory_order_relaxed);
                        failed.store(true, std::memory_order_release);
                        break;
                    }
                    off += static_cast<size_t>(n);
                }
                (void) posix_fadvise(bfd, static_cast<off_t>(direct_end), static_cast<off_t>(file_size - direct_end), POSIX_FADV_DONTNEED);
                close(bfd);
            }
        }

        // Unmap the RW view before sealing F_SEAL_WRITE (Linux requires zero active writable mappings to add F_SEAL_WRITE!)
        munmap(rw_map, file_size);

        if (failed.load(std::memory_order_acquire)) {
            err = "read failed: " + std::string(strerror(fail_errno.load()));
            close(mfd);
            return nullptr;
        }

        if (fcntl(mfd, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE | F_SEAL_SEAL) != 0) {
            std::fprintf(stderr, "[valinor-memd] warn: F_ADD_SEALS failed on %s: %s\n", canon.c_str(), strerror(errno));
        }

        auto entry = std::make_shared<cached_file>();
        entry->path       = canon;
        entry->memfd      = mfd;
        entry->file_size  = file_size;
        entry->dev        = static_cast<uint64_t>(st.st_dev);
        entry->ino        = static_cast<uint64_t>(st.st_ino);
        entry->mtime_sec  = static_cast<int64_t>(st.st_mtim.tv_sec);
        entry->mtime_nsec = static_cast<int64_t>(st.st_mtim.tv_nsec);

        if (want_mlock) {
            void * ro_map = mmap(nullptr, file_size, PROT_READ, MAP_SHARED, mfd, 0);
            if (ro_map != MAP_FAILED) {
                if (mlock(ro_map, file_size) == 0) {
                    entry->mlock_addr = ro_map;
                    entry->mlocked    = true;
                } else {
                    std::fprintf(stderr, "[valinor-memd] warn: mlock(%.1f MiB) refused for %s (%s) — keeping unlocked in RAM\n",
                                 file_size / 1048576.0, base_name(canon).c_str(), strerror(errno));
                    munmap(ro_map, file_size);
                }
            }
        }

        const auto t1 = std::chrono::steady_clock::now();
        entry->load_sec = std::chrono::duration<double>(t1 - t0).count();
        return entry;
    }

    // Lookup or load a canonical path (thread-safe deduplication when multiple clients request the same file).
    std::shared_ptr<cached_file> get_or_load(const std::string & raw_path, bool autoload, bool want_mlock, bool & was_hit, std::string & err) {
        was_hit = false;
        const std::string canon = canonical_path(raw_path);
        struct stat st{};
        const bool have_stat = (stat(canon.c_str(), &st) == 0 && S_ISREG(st.st_mode));

        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&]() { return loading.count(canon) == 0; });

            auto it = files.find(canon);
            if (it != files.end()) {
                if (!have_stat || metadata_matches(*it->second, st)) {
                    it->second->hits++;
                    total_hits.fetch_add(1, std::memory_order_relaxed);
                    was_hit = true;
                    return it->second;
                }
                std::fprintf(stderr, "[valinor-memd] evicting stale entry %s (file changed on disk)\n", canon.c_str());
                files.erase(it);
            }

            if (!autoload) {
                total_misses.fetch_add(1, std::memory_order_relaxed);
                err = "not cached";
                return nullptr;
            }
            loading.insert(canon);
        }

        auto loaded = load_single_file(canon, want_mlock, err);
        {
            std::lock_guard<std::mutex> lk(mu);
            loading.erase(canon);
            if (loaded) {
                files[canon] = loaded;
            }
        }
        cv.notify_all();
        return loaded;
    }

    size_t preload_paths(const std::vector<std::string> & raw_paths, bool auto_shards, bool want_mlock, std::string & summary) {
        std::vector<std::string> targets;
        std::set<std::string> seen;
        for (const auto & p : raw_paths) {
            for (const auto & s : expand_gguf_shards(p, auto_shards)) {
                if (seen.insert(s).second) {
                    targets.push_back(s);
                }
            }
        }

        const auto t0 = std::chrono::steady_clock::now();
        size_t n_loaded = 0, n_already = 0, n_failed = 0;
        uint64_t bytes_read = 0;
        std::string last_err;

        for (size_t i = 0; i < targets.size(); ++i) {
            if (g_stop_requested.load(std::memory_order_acquire)) {
                break;
            }
            bool was_hit = false;
            std::string err;
            auto entry = get_or_load(targets[i], /*autoload=*/true, want_mlock, was_hit, err);
            if (!entry) {
                n_failed++;
                last_err = err;
                std::fprintf(stderr, "[valinor-memd] FAILED [%zu/%zu] %s: %s\n",
                             i + 1, targets.size(), targets[i].c_str(), err.c_str());
                continue;
            }
            if (was_hit) {
                n_already++;
            } else {
                n_loaded++;
                bytes_read += entry->file_size;
                const double mib = entry->file_size / 1048576.0;
                const double mibs = entry->load_sec > 1e-6 ? (mib / entry->load_sec) : 0.0;
                std::fprintf(stderr, "[valinor-memd] loaded [%zu/%zu] %s (%.1f MiB in %.2f s, %.0f MiB/s%s)\n",
                             i + 1, targets.size(), base_name(entry->path).c_str(),
                             mib, entry->load_sec, mibs, entry->mlocked ? ", mlocked" : "");
            }
        }

        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "loaded=%zu already_cached=%zu failed=%zu bytes_read=%.2f GiB elapsed=%.2fs (%.0f MiB/s)%s%s",
                      n_loaded, n_already, n_failed,
                      bytes_read / 1073741824.0, dt,
                      dt > 1e-6 ? (bytes_read / 1048576.0) / dt : 0.0,
                      last_err.empty() ? "" : " last_err=",
                      last_err.c_str());
        summary = buf;
        std::fprintf(stderr, "[valinor-memd] %s\n", buf);
        return n_loaded + n_already;
    }

    size_t unload_paths(const std::string & raw_path, bool auto_shards) {
        size_t removed = 0;
        const auto targets = expand_gguf_shards(raw_path, auto_shards);
        std::lock_guard<std::mutex> lk(mu);
        for (const auto & t : targets) {
            auto it = files.find(t);
            if (it != files.end()) {
                files.erase(it);
                removed++;
            }
        }
        return removed;
    }

    size_t clear_all() {
        std::lock_guard<std::mutex> lk(mu);
        const size_t n = files.size();
        files.clear();
        return n;
    }

    std::string status_json(uint64_t & out_total_bytes) {
        std::lock_guard<std::mutex> lk(mu);
        uint64_t total_b = 0;
        uint64_t locked_b = 0;
        std::ostringstream oss;
        oss << "{\"files\":[";
        bool first = true;
        for (const auto & [path, e] : files) {
            if (!first) oss << ",";
            first = false;
            total_b += e->file_size;
            if (e->mlocked) locked_b += e->file_size;
            oss << "{\"path\":\"" << json_escape(path)
                << "\",\"bytes\":" << e->file_size
                << ",\"mlocked\":" << (e->mlocked ? "true" : "false")
                << ",\"hits\":" << e->hits << "}";
        }
        oss << "],\"count\":" << files.size()
            << ",\"total_bytes\":" << total_b
            << ",\"mlocked_bytes\":" << locked_b
            << ",\"hits\":" << total_hits.load(std::memory_order_relaxed)
            << ",\"misses\":" << total_misses.load(std::memory_order_relaxed)
            << "}";
        out_total_bytes = total_b;
        return oss.str();
    }

    void handle_client(int client_fd) {
        valinor_memd_req req{};
        if (!valinor_memd_recv_all(client_fd, &req, sizeof(req))) {
            close(client_fd);
            return;
        }
        if (req.magic != VALINOR_MEMD_MAGIC || req.version != VALINOR_MEMD_VERSION || req.path_len > 65536) {
            valinor_memd_resp resp{};
            resp.status = VALINOR_MEMD_ERR;
            valinor_memd_send_resp(client_fd, resp, "bad request header");
            close(client_fd);
            return;
        }
        std::string path;
        if (req.path_len > 0) {
            path.resize(req.path_len);
            if (!valinor_memd_recv_all(client_fd, path.data(), req.path_len)) {
                close(client_fd);
                return;
            }
        }

        valinor_memd_resp resp{};
        if (req.cmd == VALINOR_MEMD_CMD_GET) {
            const bool autoload = (req.flags & VALINOR_MEMD_FLAG_AUTOLOAD) != 0;
            const bool want_lock = default_lock || ((req.flags & VALINOR_MEMD_FLAG_MLOCK) != 0);
            bool was_hit = false;
            std::string err;
            auto entry = get_or_load(path, autoload, want_lock, was_hit, err);
            if (!entry) {
                resp.status = autoload ? VALINOR_MEMD_ERR : VALINOR_MEMD_MISS;
                valinor_memd_send_resp(client_fd, resp, err);
            } else {
                resp.status     = VALINOR_MEMD_OK;
                resp.file_size  = entry->file_size;
                resp.mtime_sec  = entry->mtime_sec;
                resp.mtime_nsec = entry->mtime_nsec;
                resp.dev        = entry->dev;
                resp.ino        = entry->ino;
                valinor_memd_send_resp(client_fd, resp, was_hit ? "hit" : "loaded", entry->memfd);
            }
        } else if (req.cmd == VALINOR_MEMD_CMD_LOAD) {
            const bool auto_shards = (req.flags & VALINOR_MEMD_FLAG_AUTO_SHARDS) != 0;
            const bool want_lock   = default_lock || ((req.flags & VALINOR_MEMD_FLAG_MLOCK) != 0);
            std::string summary;
            const size_t n = preload_paths({path}, auto_shards, want_lock, summary);
            resp.status = n > 0 ? VALINOR_MEMD_OK : VALINOR_MEMD_ERR;
            uint64_t tot = 0;
            (void) status_json(tot);
            resp.file_size = tot;
            valinor_memd_send_resp(client_fd, resp, summary);
        } else if (req.cmd == VALINOR_MEMD_CMD_UNLOAD) {
            const bool auto_shards = (req.flags & VALINOR_MEMD_FLAG_AUTO_SHARDS) != 0;
            const size_t n = unload_paths(path, auto_shards);
            resp.status = VALINOR_MEMD_OK;
            valinor_memd_send_resp(client_fd, resp, "unloaded=" + std::to_string(n));
        } else if (req.cmd == VALINOR_MEMD_CMD_CLEAR) {
            const size_t n = clear_all();
            resp.status = VALINOR_MEMD_OK;
            valinor_memd_send_resp(client_fd, resp, "cleared=" + std::to_string(n));
        } else if (req.cmd == VALINOR_MEMD_CMD_STATUS) {
            uint64_t tot = 0;
            std::string body = status_json(tot);
            resp.status    = VALINOR_MEMD_OK;
            resp.file_size = tot;
            valinor_memd_send_resp(client_fd, resp, body);
        } else if (req.cmd == VALINOR_MEMD_CMD_STOP) {
            resp.status = VALINOR_MEMD_OK;
            valinor_memd_send_resp(client_fd, resp, "stopping");
            g_stop_requested.store(true, std::memory_order_release);
            if (g_listen_fd >= 0) {
                shutdown(g_listen_fd, SHUT_RDWR);
            }
        } else {
            resp.status = VALINOR_MEMD_ERR;
            valinor_memd_send_resp(client_fd, resp, "unknown command");
        }

        close(client_fd);
    }
};

static void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage:\n"
        "  Daemon mode (preload files into RAM and listen for llama-server):\n"
        "    %s [--socket /run/valinor-memd.sock] [--threads 8] [--mlock] [--no-auto-shards] [model.gguf ...]\n\n"
        "  Client control commands (connect to running daemon):\n"
        "    %s [--socket /run/valinor-memd.sock] load <path> [--mlock] [--no-auto-shards]\n"
        "    %s [--socket /run/valinor-memd.sock] unload <path> [--no-auto-shards]\n"
        "    %s [--socket /run/valinor-memd.sock] clear\n"
        "    %s [--socket /run/valinor-memd.sock] status\n"
        "    %s [--socket /run/valinor-memd.sock] stop\n\n"
        "  Engine opt-in (default OFF):\n"
        "    VALINOR_MEMD_SOCK=/run/valinor-memd.sock llama-server -m /path/to/model.gguf ...\n"
        "    VALINOR_MEMD_AUTOLOAD=1  (optional: cache uncached shards automatically on first load)\n",
        prog, prog, prog, prog, prog, prog);
}

int main(int argc, char ** argv) {
    std::string sock_path = "/run/valinor-memd.sock";
    int n_threads = 8;
    bool want_mlock = false;
    bool auto_shards = true;
    std::string subcmd;
    std::vector<std::string> positional;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if ((a == "--socket" || a == "-s") && i + 1 < argc) {
            sock_path = argv[++i];
        } else if ((a == "--threads" || a == "-t") && i + 1 < argc) {
            n_threads = std::max(1, std::atoi(argv[++i]));
        } else if (a == "--mlock") {
            want_mlock = true;
        } else if (a == "--no-auto-shards") {
            auto_shards = false;
        } else if (a == "--daemon") {
            // Explicit daemon mode (default when no client subcommand is given)
        } else if (subcmd.empty() && (a == "load" || a == "unload" || a == "clear" || a == "status" || a == "stop")) {
            subcmd = a;
        } else {
            positional.push_back(a);
        }
    }

    // Client subcommand mode
    if (!subcmd.empty()) {
        uint32_t cmd = 0;
        uint32_t flags = (auto_shards ? VALINOR_MEMD_FLAG_AUTO_SHARDS : 0u) |
                         (want_mlock  ? VALINOR_MEMD_FLAG_MLOCK       : 0u);
        int timeout_sec = 10;
        if (subcmd == "load") {
            cmd = VALINOR_MEMD_CMD_LOAD;
            timeout_sec = 0; // loading 50-100 GiB from SSD may take minutes
            if (positional.empty()) {
                std::fprintf(stderr, "error: load requires at least one file path\n");
                return 2;
            }
            for (const auto & p : positional) {
                valinor_memd_resp resp{};
                std::string msg;
                int fd = -1;
                if (!valinor_memd_rpc(sock_path.c_str(), cmd, flags, canonical_path(p), resp, msg, fd, timeout_sec)) {
                    std::fprintf(stderr, "error: failed to connect to %s\n", sock_path.c_str());
                    return 1;
                }
                if (fd >= 0) close(fd);
                std::printf("%s\n", msg.c_str());
                if (resp.status != VALINOR_MEMD_OK) {
                    return 1;
                }
            }
            return 0;
        } else if (subcmd == "unload") {
            cmd = VALINOR_MEMD_CMD_UNLOAD;
            if (positional.empty()) {
                std::fprintf(stderr, "error: unload requires a file path\n");
                return 2;
            }
            for (const auto & p : positional) {
                valinor_memd_resp resp{};
                std::string msg;
                int fd = -1;
                if (!valinor_memd_rpc(sock_path.c_str(), cmd, flags, canonical_path(p), resp, msg, fd, timeout_sec)) {
                    std::fprintf(stderr, "error: failed to connect to %s\n", sock_path.c_str());
                    return 1;
                }
                if (fd >= 0) close(fd);
                std::printf("%s\n", msg.c_str());
            }
            return 0;
        } else if (subcmd == "clear") {
            cmd = VALINOR_MEMD_CMD_CLEAR;
        } else if (subcmd == "status") {
            cmd = VALINOR_MEMD_CMD_STATUS;
        } else if (subcmd == "stop") {
            cmd = VALINOR_MEMD_CMD_STOP;
        }

        valinor_memd_resp resp{};
        std::string msg;
        int fd = -1;
        if (!valinor_memd_rpc(sock_path.c_str(), cmd, flags, "", resp, msg, fd, timeout_sec)) {
            std::fprintf(stderr, "error: failed to connect to %s\n", sock_path.c_str());
            return 1;
        }
        if (fd >= 0) close(fd);
        std::printf("%s\n", msg.c_str());
        return resp.status == VALINOR_MEMD_OK ? 0 : 1;
    }

    // Daemon mode
    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa{};
    sa.sa_handler = handle_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);

    memd_server srv;
    srv.n_threads    = n_threads;
    srv.default_lock = want_mlock;

    if (!positional.empty()) {
        std::string summary;
        srv.preload_paths(positional, auto_shards, want_mlock, summary);
    }

    struct sockaddr_un addr{};
    if (sock_path.size() >= sizeof(addr.sun_path)) {
        std::fprintf(stderr, "[valinor-memd] socket path too long: %s\n", sock_path.c_str());
        return 1;
    }

    // Remove stale socket file if no daemon is listening on it
    {
        int probe = valinor_memd_connect(sock_path.c_str(), 1);
        if (probe >= 0) {
            close(probe);
            std::fprintf(stderr, "[valinor-memd] error: another daemon is already listening on %s\n", sock_path.c_str());
            return 1;
        }
        unlink(sock_path.c_str());
    }

    int lfd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (lfd < 0) {
        std::fprintf(stderr, "[valinor-memd] socket() failed: %s\n", strerror(errno));
        return 1;
    }
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
    if (bind(lfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
        std::fprintf(stderr, "[valinor-memd] bind(%s) failed: %s\n", sock_path.c_str(), strerror(errno));
        close(lfd);
        return 1;
    }
    (void) chmod(sock_path.c_str(), 0600);
    if (listen(lfd, 64) != 0) {
        std::fprintf(stderr, "[valinor-memd] listen() failed: %s\n", strerror(errno));
        close(lfd);
        unlink(sock_path.c_str());
        return 1;
    }
    g_listen_fd = lfd;

    std::fprintf(stderr, "[valinor-memd] listening on %s (threads=%d, mlock=%s)\n",
                 sock_path.c_str(), n_threads, want_mlock ? "on" : "off");
    std::fflush(stderr);

    while (!g_stop_requested.load(std::memory_order_acquire)) {
        int cfd = accept4(lfd, nullptr, nullptr, SOCK_CLOEXEC);
        if (cfd < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (g_stop_requested.load(std::memory_order_acquire)) {
                break;
            }
            std::fprintf(stderr, "[valinor-memd] accept4 failed: %s\n", strerror(errno));
            continue;
        }
        std::thread([&srv, cfd]() { srv.handle_client(cfd); }).detach();
    }

    close(lfd);
    g_listen_fd = -1;
    unlink(sock_path.c_str());
    std::fprintf(stderr, "[valinor-memd] stopped cleanly\n");
    return 0;
}

#endif // defined(__linux__)
