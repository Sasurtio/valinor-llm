#include "ggml.h"
#include "../ggml/src/ggml-dev-config.h"
#include "../src/llama-ext.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#define TEST_CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

#if defined(__linux__)
#include "../src/llama-memd-proto.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

static void set_env_var(const char * key, const char * val) {
#if defined(_WIN32)
    _putenv_s(key, val ? val : "");
#else
    if (val) {
        setenv(key, val, 1);
    } else {
        unsetenv(key);
    }
#endif
}

static bool read_test_bool() {
    GGML_DEV_ENV_BOOL(v, "VALINOR_TEST_DEV_BOOL", true);
    return v;
}

static bool read_test_set() {
    GGML_DEV_ENV_SET(v, "VALINOR_TEST_DEV_SET");
    return v;
}

static int read_test_int() {
    GGML_DEV_ENV_INT(v, "VALINOR_TEST_DEV_INT", 42);
    return v;
}

static int64_t read_test_int64() {
    GGML_DEV_ENV_INT64(v, "VALINOR_TEST_DEV_I64", 1024);
    return v;
}

static void test_epoch_env_reload() {
    set_env_var("VALINOR_TEST_DEV_BOOL", nullptr);
    set_env_var("VALINOR_TEST_DEV_SET", nullptr);
    set_env_var("VALINOR_TEST_DEV_INT", nullptr);
    set_env_var("VALINOR_TEST_DEV_I64", nullptr);

    const uint64_t ep0 = ggml_dev_config_epoch();
    TEST_CHECK(read_test_bool() == true);
    TEST_CHECK(read_test_set() == false);
    TEST_CHECK(read_test_int() == 42);
    TEST_CHECK(read_test_int64() == 1024);

    // Mutating env WITHOUT bumping epoch keeps cached values (zero-overhead fast path)
    set_env_var("VALINOR_TEST_DEV_BOOL", "0");
    set_env_var("VALINOR_TEST_DEV_SET", "1");
    set_env_var("VALINOR_TEST_DEV_INT", "7");
    set_env_var("VALINOR_TEST_DEV_I64", "9999");
    TEST_CHECK(read_test_bool() == true);
    TEST_CHECK(read_test_set() == false);
    TEST_CHECK(read_test_int() == 42);
    TEST_CHECK(read_test_int64() == 1024);

    // Bumping epoch immediately refreshes every reader
    const uint64_t ep1 = ggml_dev_config_bump_epoch();
    TEST_CHECK(ep1 == ep0 + 1);
    TEST_CHECK(read_test_bool() == false);
    TEST_CHECK(read_test_set() == true);
    TEST_CHECK(read_test_int() == 7);
    TEST_CHECK(read_test_int64() == 9999);

    // Explicitly setting GGML_DEV_ENV_SET var to "0" disables it
    set_env_var("VALINOR_TEST_DEV_SET", "0");
    set_env_var("VALINOR_TEST_DEV_BOOL", "1");
    const uint64_t ep2 = ggml_dev_config_bump_epoch();
    TEST_CHECK(ep2 == ep1 + 1);
    TEST_CHECK(read_test_set() == false);
    TEST_CHECK(read_test_bool() == true);

    // Unsetting restores defaults on next epoch bump
    set_env_var("VALINOR_TEST_DEV_BOOL", nullptr);
    set_env_var("VALINOR_TEST_DEV_SET", nullptr);
    set_env_var("VALINOR_TEST_DEV_INT", nullptr);
    set_env_var("VALINOR_TEST_DEV_I64", nullptr);
    (void) ggml_dev_config_bump_epoch();
    TEST_CHECK(read_test_bool() == true);
    TEST_CHECK(read_test_set() == false);
    TEST_CHECK(read_test_int() == 42);
    TEST_CHECK(read_test_int64() == 1024);

    // Null context graph reset safety
    TEST_CHECK(llama_dev_reset_graphs(nullptr) == 0);

    std::printf("PASS: test_epoch_env_reload (epoch %llu -> %llu)\n",
                (unsigned long long) ep0, (unsigned long long) ggml_dev_config_epoch());
}

#if defined(__linux__)
static void test_valinor_memd_e2e(const char * argv0) {
    // Locate sibling valinor-memd binary in same directory as test binary
    std::string dir(argv0);
    const size_t slash = dir.find_last_of('/');
    dir = (slash == std::string::npos) ? "." : dir.substr(0, slash);
    const std::string memd_bin = dir + "/valinor-memd";
    if (access(memd_bin.c_str(), X_OK) != 0) {
        std::printf("SKIP: valinor-memd binary not found at %s\n", memd_bin.c_str());
        return;
    }

    char tmpdir[] = "/tmp/valinor-memd-test-XXXXXX";
    TEST_CHECK(mkdtemp(tmpdir) != nullptr);
    const std::string sock = std::string(tmpdir) + "/memd.sock";
    const std::string f1   = std::string(tmpdir) + "/dummy-00001-of-00002.gguf";
    const std::string f2   = std::string(tmpdir) + "/dummy-00002-of-00002.gguf";

    // Write 64 KiB + 17 bytes (tests both aligned O_DIRECT body AND unaligned tail!)
    const size_t sz1 = 65536 + 17;
    const size_t sz2 = 32768 + 5;
    std::string buf1(sz1, '\0');
    std::string buf2(sz2, '\0');
    for (size_t i = 0; i < sz1; ++i) buf1[i] = static_cast<char>((i * 31 + 7) & 0xFF);
    for (size_t i = 0; i < sz2; ++i) buf2[i] = static_cast<char>((i * 17 + 3) & 0xFF);

    auto write_all = [](const std::string & p, const std::string & d) {
        int fd = open(p.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
        TEST_CHECK(fd >= 0);
        TEST_CHECK(write(fd, d.data(), d.size()) == (ssize_t) d.size());
        close(fd);
    };
    write_all(f1, buf1);
    write_all(f2, buf2);

    // Start daemon preloading shard 1 (auto-shards should also load shard 2!)
    pid_t pid = fork();
    TEST_CHECK(pid >= 0);
    if (pid == 0) {
        execl(memd_bin.c_str(), memd_bin.c_str(), "--socket", sock.c_str(), "--threads", "2", f1.c_str(), nullptr);
        _exit(127);
    }

    // Wait up to 5 s for daemon socket
    bool ready = false;
    for (int i = 0; i < 100; ++i) {
        if (valinor_memd_query_resident_bytes(sock.c_str()) == sz1 + sz2) {
            ready = true;
            break;
        }
        usleep(50000);
    }
    TEST_CHECK(ready);

    // Fetch shard 2 via valinor_memd_get_for_fd (proves auto-shard expansion + SCM_RIGHTS + byte exactness)
    int disk_fd = open(f2.c_str(), O_RDONLY);
    TEST_CHECK(disk_fd >= 0);
    std::string err;
    int memfd = valinor_memd_get_for_fd(sock.c_str(), disk_fd, /*autoload=*/false, &err);
    TEST_CHECK(memfd >= 0);

    void * p = mmap(nullptr, sz2, PROT_READ, MAP_SHARED, memfd, 0);
    TEST_CHECK(p != MAP_FAILED);
    TEST_CHECK(std::memcmp(p, buf2.data(), sz2) == 0);
    munmap(p, sz2);

    // Verify F_SEAL_WRITE prevents any client from corrupting cached RAM
    void * pw = mmap(nullptr, sz2, PROT_READ | PROT_WRITE, MAP_SHARED, memfd, 0);
    TEST_CHECK(pw == MAP_FAILED);
    close(memfd);
    close(disk_fd);

    // Modify shard 2 on disk -> daemon must detect staleness and return MISS when autoload=false
    buf2[0] ^= 0xFF;
    write_all(f2, buf2);
    disk_fd = open(f2.c_str(), O_RDONLY);
    TEST_CHECK(disk_fd >= 0);
    int stale_fd = valinor_memd_get_for_fd(sock.c_str(), disk_fd, /*autoload=*/false, &err);
    TEST_CHECK(stale_fd < 0);
    // With autoload=true -> daemon reloads fresh bytes
    int fresh_fd = valinor_memd_get_for_fd(sock.c_str(), disk_fd, /*autoload=*/true, &err);
    TEST_CHECK(fresh_fd >= 0);
    p = mmap(nullptr, sz2, PROT_READ, MAP_SHARED, fresh_fd, 0);
    TEST_CHECK(p != MAP_FAILED);
    TEST_CHECK(std::memcmp(p, buf2.data(), sz2) == 0);
    munmap(p, sz2);
    close(fresh_fd);
    close(disk_fd);

    // Stop daemon cleanly
    valinor_memd_resp resp{};
    std::string msg;
    int rfd = -1;
    TEST_CHECK(valinor_memd_rpc(sock.c_str(), VALINOR_MEMD_CMD_STOP, 0, "", resp, msg, rfd, 5));
    TEST_CHECK(resp.status == VALINOR_MEMD_OK);

    int status = 0;
    waitpid(pid, &status, 0);
    TEST_CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);

    unlink(f1.c_str());
    unlink(f2.c_str());
    unlink(sock.c_str());
    rmdir(tmpdir);
    std::printf("PASS: test_valinor_memd_e2e (auto-shards, aligned+tail read, F_SEAL_WRITE, stale reload, clean stop)\n");
}
#endif

int main(int argc, char ** argv) {
    (void) argc;
    test_epoch_env_reload();
#if defined(__linux__)
    test_valinor_memd_e2e(argv[0]);
#else
    (void) argv;
#endif
    return 0;
}
