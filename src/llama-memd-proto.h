#pragma once

// Wire protocol and client helpers for valinor-memd (Linux memfd-backed GGUF RAM holder).
// Opt-in feature (default OFF): active only when VALINOR_MEMD_SOCK is set to a running daemon's Unix socket.
// Zero external dependencies (POSIX/Linux syscalls only); cleanly compiles as no-op on non-Linux platforms.

#include <cstdint>
#include <cstring>
#include <string>

static constexpr uint32_t VALINOR_MEMD_MAGIC   = 0x4D454D56u; // "VMEM"
static constexpr uint32_t VALINOR_MEMD_VERSION = 1u;

enum valinor_memd_cmd : uint32_t {
    VALINOR_MEMD_CMD_GET    = 1,
    VALINOR_MEMD_CMD_LOAD   = 2,
    VALINOR_MEMD_CMD_UNLOAD = 3,
    VALINOR_MEMD_CMD_CLEAR  = 4,
    VALINOR_MEMD_CMD_STATUS = 5,
    VALINOR_MEMD_CMD_STOP   = 6,
};

enum valinor_memd_flags : uint32_t {
    VALINOR_MEMD_FLAG_NONE        = 0u,
    VALINOR_MEMD_FLAG_AUTOLOAD    = 1u << 0,
    VALINOR_MEMD_FLAG_AUTO_SHARDS = 1u << 1,
    VALINOR_MEMD_FLAG_MLOCK       = 1u << 2,
};

enum valinor_memd_status : uint32_t {
    VALINOR_MEMD_OK   = 0,
    VALINOR_MEMD_MISS = 1,
    VALINOR_MEMD_ERR  = 2,
};

struct valinor_memd_req {
    uint32_t magic    = VALINOR_MEMD_MAGIC;
    uint32_t version  = VALINOR_MEMD_VERSION;
    uint32_t cmd      = 0;
    uint32_t flags    = 0;
    uint32_t path_len = 0;
    uint32_t reserved = 0;
};

struct valinor_memd_resp {
    uint32_t magic      = VALINOR_MEMD_MAGIC;
    uint32_t version    = VALINOR_MEMD_VERSION;
    uint32_t status     = VALINOR_MEMD_ERR;
    uint32_t has_fd     = 0;
    uint64_t file_size  = 0;
    int64_t  mtime_sec  = 0;
    int64_t  mtime_nsec = 0;
    uint64_t dev        = 0;
    uint64_t ino        = 0;
    uint32_t msg_len    = 0;
    uint32_t reserved   = 0;
};

#if defined(__linux__)

#include <cerrno>
#include <cstdio>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

static inline bool valinor_memd_send_all(int fd, const void * buf, size_t len) {
    const char * p = static_cast<const char *>(buf);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

static inline bool valinor_memd_recv_all(int fd, void * buf, size_t len) {
    char * p = static_cast<char *>(buf);
    size_t got = 0;
    while (got < len) {
        ssize_t n = recv(fd, p + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        got += static_cast<size_t>(n);
    }
    return true;
}

static inline bool valinor_memd_send_resp(int sock, const valinor_memd_resp & resp, const std::string & msg, int pass_fd = -1) {
    valinor_memd_resp hdr = resp;
    hdr.magic   = VALINOR_MEMD_MAGIC;
    hdr.version = VALINOR_MEMD_VERSION;
    hdr.has_fd  = (pass_fd >= 0) ? 1u : 0u;
    hdr.msg_len = static_cast<uint32_t>(msg.size());

    struct iovec iov{};
    iov.iov_base = &hdr;
    iov.iov_len  = sizeof(hdr);

    struct msghdr mh{};
    mh.msg_iov    = &iov;
    mh.msg_iovlen = 1;

    alignas(struct cmsghdr) char cbuf[CMSG_SPACE(sizeof(int))] = {};
    if (pass_fd >= 0) {
        mh.msg_control    = cbuf;
        mh.msg_controllen = sizeof(cbuf);
        struct cmsghdr * cm = CMSG_FIRSTHDR(&mh);
        cm->cmsg_level = SOL_SOCKET;
        cm->cmsg_type  = SCM_RIGHTS;
        cm->cmsg_len   = CMSG_LEN(sizeof(int));
        std::memcpy(CMSG_DATA(cm), &pass_fd, sizeof(int));
    }

    for (;;) {
        ssize_t n = sendmsg(sock, &mh, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (static_cast<size_t>(n) < sizeof(hdr)) {
            if (!valinor_memd_send_all(sock, reinterpret_cast<const char *>(&hdr) + n, sizeof(hdr) - static_cast<size_t>(n))) {
                return false;
            }
        }
        break;
    }

    if (!msg.empty()) {
        return valinor_memd_send_all(sock, msg.data(), msg.size());
    }
    return true;
}

static inline bool valinor_memd_recv_resp(int sock, valinor_memd_resp & resp, std::string & msg, int & out_fd) {
    out_fd = -1;
    msg.clear();

    struct iovec iov{};
    iov.iov_base = &resp;
    iov.iov_len  = sizeof(resp);

    alignas(struct cmsghdr) char cbuf[CMSG_SPACE(sizeof(int))] = {};
    struct msghdr mh{};
    mh.msg_iov        = &iov;
    mh.msg_iovlen     = 1;
    mh.msg_control    = cbuf;
    mh.msg_controllen = sizeof(cbuf);

    ssize_t n = -1;
    for (;;) {
        n = recvmsg(sock, &mh, MSG_CMSG_CLOEXEC);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        break;
    }
    if (n <= 0) {
        return false;
    }
    if (static_cast<size_t>(n) < sizeof(resp)) {
        if (!valinor_memd_recv_all(sock, reinterpret_cast<char *>(&resp) + n, sizeof(resp) - static_cast<size_t>(n))) {
            return false;
        }
    }

    for (struct cmsghdr * cm = CMSG_FIRSTHDR(&mh); cm != nullptr; cm = CMSG_NXTHDR(&mh, cm)) {
        if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS && cm->cmsg_len >= CMSG_LEN(sizeof(int))) {
            int rfd = -1;
            std::memcpy(&rfd, CMSG_DATA(cm), sizeof(int));
            if (out_fd < 0) {
                out_fd = rfd;
            } else if (rfd >= 0) {
                close(rfd);
            }
        }
    }

    if (resp.magic != VALINOR_MEMD_MAGIC || resp.version != VALINOR_MEMD_VERSION) {
        if (out_fd >= 0) {
            close(out_fd);
            out_fd = -1;
        }
        return false;
    }

    if (resp.msg_len > 0) {
        if (resp.msg_len > (16u << 20)) {
            if (out_fd >= 0) {
                close(out_fd);
                out_fd = -1;
            }
            return false;
        }
        msg.resize(resp.msg_len);
        if (!valinor_memd_recv_all(sock, msg.data(), resp.msg_len)) {
            if (out_fd >= 0) {
                close(out_fd);
                out_fd = -1;
            }
            return false;
        }
    }

    return true;
}

static inline int valinor_memd_connect(const char * sock_path, int timeout_sec = 5) {
    if (!sock_path || sock_path[0] == '\0') {
        return -1;
    }
    struct sockaddr_un addr{};
    if (std::strlen(sock_path) >= sizeof(addr.sun_path)) {
        return -1;
    }
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        return -1;
    }
    if (timeout_sec > 0) {
        struct timeval tv{};
        tv.tv_sec = timeout_sec;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    }
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1);
    for (;;) {
        if (connect(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0) {
            return fd;
        }
        if (errno == EINTR) {
            continue;
        }
        close(fd);
        return -1;
    }
}

static inline bool valinor_memd_rpc(
        const char * sock_path,
        uint32_t cmd,
        uint32_t flags,
        const std::string & path,
        valinor_memd_resp & resp,
        std::string & msg,
        int & out_fd,
        int timeout_sec = 5) {
    out_fd = -1;
    int s = valinor_memd_connect(sock_path, timeout_sec);
    if (s < 0) {
        return false;
    }
    valinor_memd_req req{};
    req.cmd      = cmd;
    req.flags    = flags;
    req.path_len = static_cast<uint32_t>(path.size());

    bool ok = valinor_memd_send_all(s, &req, sizeof(req));
    if (ok && !path.empty()) {
        ok = valinor_memd_send_all(s, path.data(), path.size());
    }
    if (ok) {
        ok = valinor_memd_recv_resp(s, resp, msg, out_fd);
    }
    close(s);
    return ok;
}

// Request a cached memfd for an already-opened file descriptor (verifies size/dev/ino/mtime).
// Returns >= 0 memfd on cache hit (caller must close after mmap), or -1 on miss/error.
static inline int valinor_memd_get_for_fd(
        const char * sock_path,
        int file_fd,
        bool autoload,
        std::string * out_err = nullptr) {
    if (!sock_path || sock_path[0] == '\0' || file_fd < 0) {
        return -1;
    }
    struct stat st{};
    if (fstat(file_fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        return -1;
    }
    char link_path[64];
    std::snprintf(link_path, sizeof(link_path), "/proc/self/fd/%d", file_fd);
    char resolved[4096];
    ssize_t rlen = readlink(link_path, resolved, sizeof(resolved) - 1);
    if (rlen <= 0) {
        return -1;
    }
    resolved[rlen] = '\0';
    // Skip deleted or already-memfd paths
    if (resolved[0] != '/' || std::strncmp(resolved, "/memfd:", 7) == 0) {
        return -1;
    }

    const uint32_t flags = autoload ? VALINOR_MEMD_FLAG_AUTOLOAD : VALINOR_MEMD_FLAG_NONE;
    const int timeout_sec = autoload ? 0 : 10; // autoload may read multi-GB from slow SSD
    valinor_memd_resp resp{};
    std::string msg;
    int memfd = -1;
    if (!valinor_memd_rpc(sock_path, VALINOR_MEMD_CMD_GET, flags, resolved, resp, msg, memfd, timeout_sec)) {
        if (out_err) {
            *out_err = "daemon unreachable";
        }
        return -1;
    }
    if (resp.status != VALINOR_MEMD_OK || memfd < 0) {
        if (memfd >= 0) {
            close(memfd);
        }
        if (out_err && !msg.empty()) {
            *out_err = msg;
        }
        return -1;
    }
    if (resp.file_size != static_cast<uint64_t>(st.st_size) ||
        resp.dev != static_cast<uint64_t>(st.st_dev) ||
        resp.ino != static_cast<uint64_t>(st.st_ino) ||
        resp.mtime_sec != static_cast<int64_t>(st.st_mtim.tv_sec) ||
        resp.mtime_nsec != static_cast<int64_t>(st.st_mtim.tv_nsec)) {
        close(memfd);
        if (out_err) {
            *out_err = "cached file metadata mismatch";
        }
        return -1;
    }
    return memfd;
}

// Query total bytes currently held in RAM by valinor-memd (0 if unreachable or empty).
static inline uint64_t valinor_memd_query_resident_bytes(const char * sock_path) {
    if (!sock_path || sock_path[0] == '\0') {
        return 0;
    }
    valinor_memd_resp resp{};
    std::string msg;
    int fd = -1;
    if (!valinor_memd_rpc(sock_path, VALINOR_MEMD_CMD_STATUS, 0, "", resp, msg, fd, 2)) {
        return 0;
    }
    if (fd >= 0) {
        close(fd);
    }
    return resp.status == VALINOR_MEMD_OK ? resp.file_size : 0;
}

#endif // defined(__linux__)
