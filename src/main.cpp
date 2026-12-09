// ============================================================================
// NEB + Pearl Dual Orchestrator v3.0.0 (Linux + Windows)
// ============================================================================
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <csignal>
#include <cmath>
#include <cerrno>
#include <string>
#include <vector>
#include <deque>
#include <memory>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <chrono>
#include <algorithm>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef SECURITY_WIN32
#define SECURITY_WIN32
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <tlhelp32.h>
#include <security.h>
#include <schannel.h>
#else
#include <unistd.h>
#include <fcntl.h>
#include <dirent.h>
#include <netdb.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <openssl/ssl.h>
#include <openssl/err.h>
#endif

#include "neb_tess_engine.h"
extern "C" {
#include "pow/ref/blake3_min.h"
}

static inline void sleep_ms(int ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

static std::atomic<bool> g_stop{false};
static std::atomic<bool> g_pearl_paused{false};
enum class PauseMode { AUTO = 0, WORKER, NOPAUSE, API, PGID };
static PauseMode g_pause_mode = PauseMode::AUTO;
static std::string g_pearl_proc_name = "peakminer";
static TessEngine *g_eng_for_abort = nullptr;
static int g_pearl_api_port = 0;
static std::string g_pearl_api_key;
static bool g_pearl_api_logged = false;

static PauseMode effective_pause_mode() {
    if (g_pause_mode != PauseMode::AUTO) return g_pause_mode;
    if (g_pearl_api_port > 0 && !g_pearl_api_key.empty()) return PauseMode::API;
    return PauseMode::PGID;
}

static PauseMode parse_pause_mode_str(const std::string &s) {
    if (s == "worker") return PauseMode::WORKER;
    if (s == "nopause" || s == "none" || s == "concurrent") return PauseMode::NOPAUSE;
    if (s == "api") return PauseMode::API;
    if (s == "pgid" || s == "job") return PauseMode::PGID;
    return PauseMode::AUTO;
}

static const char *pause_mode_name(PauseMode m) {
    switch (m) {
        case PauseMode::WORKER: return "worker";
        case PauseMode::NOPAUSE: return "nopause";
        case PauseMode::API: return "api";
        case PauseMode::PGID: return "pgid";
        default: return "auto";
    }
}

static int parse_http_status(const char *buf, int len) {
    if (!buf || len < 12) return 0;
    const char *sp = (const char *)memchr(buf, ' ', (size_t)len);
    if (!sp) return 0;
    return atoi(sp + 1);
}

static int parse_retry_after_secs(const char *buf, int len) {
    std::string s(buf, (size_t)len);
    std::string low = s;
    for (char &c : low) c = (char)tolower((unsigned char)c);
    size_t pos = low.find("retry-after:");
    if (pos == std::string::npos) return 1;
    pos += 12;
    while (pos < low.size() && (low[pos] == ' ' || low[pos] == '\t')) ++pos;
    int v = atoi(low.c_str() + pos);
    if (v < 1) v = 1;
    if (v > 15) v = 15;
    return v;
}

static bool pearl_api_post(const char *path, const std::string &body, bool retry_429) {
    if (g_pearl_api_port <= 0 || g_pearl_api_key.empty()) return false;
    const int max_attempts = retry_429 ? 5 : 1;
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
#ifdef _WIN32
        SOCKET fd = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (fd == INVALID_SOCKET) return false;
        DWORD to_ms = 1500;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&to_ms, sizeof(to_ms));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, (const char *)&to_ms, sizeof(to_ms));
        auto close_sock = [&]() { closesocket(fd); };
#else
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return false;
        struct timeval tv{1, 500000};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        auto close_sock = [&]() { close(fd); };
#endif
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)g_pearl_api_port);
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (connect(fd, (sockaddr *)&addr, sizeof(addr)) != 0) {
            close_sock();
            if (retry_429 && attempt + 1 < max_attempts) {
                sleep_ms(300);
                continue;
            }
            return false;
        }

        std::string req =
            std::string("POST ") + path + " HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "X-API-Key: " + g_pearl_api_key + "\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\n"
            "Connection: close\r\n\r\n" + body;

        size_t sent = 0;
        bool send_ok = true;
        while (sent < req.size()) {
            int n = (int)send(fd, req.data() + sent, (int)(req.size() - sent), 0);
            if (n <= 0) { send_ok = false; break; }
            sent += (size_t)n;
        }
        if (!send_ok) {
            close_sock();
            if (retry_429 && attempt + 1 < max_attempts) {
                sleep_ms(300);
                continue;
            }
            return false;
        }

        char resp[1024];
        int total = 0;
        while (total < (int)sizeof(resp)) {
            int n = (int)recv(fd, resp + total, (int)sizeof(resp) - total, 0);
            if (n <= 0) break;
            total += n;
        }
        close_sock();

        int code = parse_http_status(resp, total);
        if (code >= 200 && code < 300) {
            if (!g_pearl_api_logged) {
                g_pearl_api_logged = true;
                printf("[ORCH] PeakMiner HTTP API pause/resume active (127.0.0.1:%d)\n", g_pearl_api_port);
                fflush(stdout);
            }
            return true;
        }
        if (code == 429 && retry_429 && attempt + 1 < max_attempts) {
            int wait_s = parse_retry_after_secs(resp, total);
            sleep_ms(wait_s * 1000 + 150);
            continue;
        }
        fprintf(stderr, "[ORCH] PeakMiner API %s failed (HTTP %d)\n", path, code);
        fflush(stderr);
        return false;
    }
    return false;
}

#ifdef _WIN32
static HANDLE g_pearl_job = nullptr;
static HANDLE g_pearl_proc = nullptr;
static DWORD  g_pearl_pid = 0;
static std::mutex g_pearl_mtx;
static std::vector<DWORD> g_paused_pids;
typedef LONG (NTAPI *NtSuspendResumeFn)(HANDLE);
static NtSuspendResumeFn g_nt_suspend = nullptr;
static NtSuspendResumeFn g_nt_resume = nullptr;

static BOOL WINAPI on_win_ctrl(DWORD) {
    g_stop.store(true);
    return TRUE;
}

// Collect parent + all child/grandchild PIDs via both Job Object and Toolhelp32 snapshot.
static std::vector<DWORD> pearl_collect_pids() {
    std::vector<DWORD> pids;
    const DWORD self_pid = GetCurrentProcessId();
    auto add_pid = [&](DWORD pid) {
        if (pid != 0 && pid != self_pid &&
            std::find(pids.begin(), pids.end(), pid) == pids.end()) {
            pids.push_back(pid);
        }
    };

    if (g_pearl_pid != 0) {
        add_pid(g_pearl_pid);
    }

    if (g_pearl_job) {
        constexpr size_t kMaxJobPids = 128;
        std::vector<uint8_t> buf(sizeof(JOBOBJECT_BASIC_PROCESS_ID_LIST) +
                                 kMaxJobPids * sizeof(ULONG_PTR));
        auto *list = reinterpret_cast<JOBOBJECT_BASIC_PROCESS_ID_LIST *>(buf.data());
        DWORD ret_len = 0;
        if (QueryInformationJobObject(g_pearl_job, JobObjectBasicProcessIdList,
                                      list, static_cast<DWORD>(buf.size()), &ret_len)) {
            for (DWORD i = 0; i < list->NumberOfProcessIdsInList; ++i) {
                add_pid(static_cast<DWORD>(list->ProcessIdList[i]));
            }
        }
    }

    if (g_pearl_pid != 0) {
        HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if (snap != INVALID_HANDLE_VALUE) {
            std::vector<std::pair<DWORD, DWORD>> procs;
            PROCESSENTRY32 pe{};
            pe.dwSize = sizeof(pe);
            if (Process32First(snap, &pe)) {
                do {
                    procs.emplace_back(pe.th32ProcessID, pe.th32ParentProcessID);
                } while (Process32Next(snap, &pe));
            }
            CloseHandle(snap);

            bool added = true;
            while (added) {
                added = false;
                for (const auto &pr : procs) {
                    if (pr.first == self_pid || pr.first == 0) continue;
                    if (std::find(pids.begin(), pids.end(), pr.second) != pids.end() &&
                        std::find(pids.begin(), pids.end(), pr.first) == pids.end()) {
                        pids.push_back(pr.first);
                        added = true;
                    }
                }
            }
        }
    }
    return pids;
}

static void pearl_suspend_pid(DWORD pid) {
    HANDLE h = OpenProcess(PROCESS_SUSPEND_RESUME, FALSE, pid);
    if (h) {
        g_nt_suspend(h);
        CloseHandle(h);
    } else if (pid == g_pearl_pid && g_pearl_proc) {
        g_nt_suspend(g_pearl_proc);
    }
}

static void pearl_resume_pid(DWORD pid) {
    HANDLE h = OpenProcess(PROCESS_SUSPEND_RESUME, FALSE, pid);
    if (h) {
        g_nt_resume(h);
        CloseHandle(h);
    } else if (pid == g_pearl_pid && g_pearl_proc) {
        g_nt_resume(g_pearl_proc);
    }
}

static void pearl_pause() {
    PauseMode pm = effective_pause_mode();
    if (pm == PauseMode::NOPAUSE) return;
    if (pm == PauseMode::API) {
        if (!g_pearl_paused.load()) {
            if (pearl_api_post("/control/pause", "{}", false)) {
                g_pearl_paused.store(true);
            }
        }
        return;
    }
    std::lock_guard<std::mutex> lk(g_pearl_mtx);
    if (!g_pearl_proc || !g_nt_suspend || g_pearl_paused.exchange(true)) {
        return;
    }
    g_paused_pids.clear();
    for (DWORD pid : pearl_collect_pids()) {
        pearl_suspend_pid(pid);
        g_paused_pids.push_back(pid);
    }
    // Re-scan once in case the supervisor spawned a child concurrently before suspension.
    for (DWORD pid : pearl_collect_pids()) {
        if (std::find(g_paused_pids.begin(), g_paused_pids.end(), pid) == g_paused_pids.end()) {
            pearl_suspend_pid(pid);
            g_paused_pids.push_back(pid);
        }
    }
    static size_t last_n = 0;
    if (g_paused_pids.size() != last_n) {
        last_n = g_paused_pids.size();
        printf("[ORCH] Paused %zu child process(es) in job\n", g_paused_pids.size());
        fflush(stdout);
    }
}

static void pearl_resume() {
    PauseMode pm = effective_pause_mode();
    if (pm == PauseMode::NOPAUSE) return;
    if (pm == PauseMode::API) {
        if (g_pearl_paused.load()) {
            pearl_api_post("/control/resume", "{}", true);
            g_pearl_paused.store(false);
        }
        return;
    }
    std::lock_guard<std::mutex> lk(g_pearl_mtx);
    if (!g_pearl_proc || !g_nt_resume || !g_pearl_paused.exchange(false)) {
        return;
    }
    for (auto it = g_paused_pids.rbegin(); it != g_paused_pids.rend(); ++it) {
        pearl_resume_pid(*it);
    }
    g_paused_pids.clear();
}

static void pearl_stop_child() {
    pearl_resume();
    std::lock_guard<std::mutex> lk(g_pearl_mtx);
    if (g_pearl_job) {
        TerminateJobObject(g_pearl_job, 0);
    }
    if (g_pearl_proc) {
        TerminateProcess(g_pearl_proc, 0);
        WaitForSingleObject(g_pearl_proc, 2000);
        CloseHandle(g_pearl_proc);
        g_pearl_proc = nullptr;
    }
    g_pearl_pid = 0;
    g_paused_pids.clear();
    if (g_pearl_job) {
        CloseHandle(g_pearl_job);
        g_pearl_job = nullptr;
    }
}

static bool pearl_spawn(const std::string &cmd) {
    if (cmd.empty()) return false;
    HMODULE nt = GetModuleHandleA("ntdll.dll");
    if (nt) {
        g_nt_suspend = (NtSuspendResumeFn)(void*)GetProcAddress(nt, "NtSuspendProcess");
        g_nt_resume  = (NtSuspendResumeFn)(void*)GetProcAddress(nt, "NtResumeProcess");
    }
    g_pearl_job = CreateJobObjectA(nullptr, nullptr);
    if (g_pearl_job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
        jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(g_pearl_job, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
    }
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::vector<char> cmd_buf(cmd.begin(), cmd.end());
    cmd_buf.push_back('\0');
    if (!CreateProcessA(nullptr, cmd_buf.data(), nullptr, nullptr, FALSE,
                        CREATE_NEW_PROCESS_GROUP, nullptr, nullptr, &si, &pi)) {
        fprintf(stderr, "[ORCH] Failed to spawn child (err=%lu): %s\n",
                (unsigned long)GetLastError(), cmd.c_str());
        if (g_pearl_job) { CloseHandle(g_pearl_job); g_pearl_job = nullptr; }
        return false;
    }
    if (g_pearl_job) AssignProcessToJobObject(g_pearl_job, pi.hProcess);
    CloseHandle(pi.hThread);
    g_pearl_proc = pi.hProcess;
    g_pearl_pid = pi.dwProcessId;
    printf("[ORCH] Spawned child pid=%lu: %s\n", (unsigned long)pi.dwProcessId, cmd.c_str());
    fflush(stdout);
    return true;
}
#else
static pid_t g_pearl_pid = -1;
static std::mutex g_worker_mtx;
static std::vector<pid_t> g_paused_worker_pids;

static void on_sig(int) {
    g_stop.store(true);
}

struct ProcEntry {
    pid_t pid = 0;
    pid_t ppid = 0;
    std::string comm;
};

static std::vector<ProcEntry> linux_read_procs() {
    std::vector<ProcEntry> out;
    DIR *dir = opendir("/proc");
    if (!dir) return out;
    struct dirent *de = nullptr;
    while ((de = readdir(dir)) != nullptr) {
        if (de->d_name[0] < '0' || de->d_name[0] > '9') continue;
        pid_t pid = (pid_t)atoi(de->d_name);
        if (pid <= 0) continue;
        char path[64];
        snprintf(path, sizeof(path), "/proc/%d/stat", (int)pid);
        FILE *fp = fopen(path, "r");
        if (!fp) continue;
        char buf[512];
        size_t nr = fread(buf, 1, sizeof(buf) - 1, fp);
        fclose(fp);
        buf[nr] = '\0';
        char *lp = strchr(buf, '(');
        char *rp = strrchr(buf, ')');
        if (!lp || !rp || rp <= lp) continue;
        ProcEntry e;
        e.pid = pid;
        e.comm.assign(lp + 1, (size_t)(rp - lp - 1));
        char st_ch = 0;
        int pp = 0;
        if (sscanf(rp + 1, " %c %d", &st_ch, &pp) >= 2) {
            e.ppid = (pid_t)pp;
            out.push_back(std::move(e));
        }
    }
    closedir(dir);
    return out;
}

static std::vector<pid_t> linux_find_pearl_workers() {
    auto procs = linux_read_procs();
    std::vector<pid_t> targets;
    pid_t self = getpid();
    if (g_pearl_pid > 0) {
        std::vector<pid_t> tree{g_pearl_pid};
        bool added = true;
        while (added) {
            added = false;
            for (const auto &p : procs) {
                if (p.pid == self) continue;
                if (std::find(tree.begin(), tree.end(), p.ppid) != tree.end() &&
                    std::find(tree.begin(), tree.end(), p.pid) == tree.end()) {
                    tree.push_back(p.pid);
                    added = true;
                }
            }
        }
        // Prefer leaf child/worker matching g_pearl_proc_name; fall back to any matching descendant.
        for (const auto &p : procs) {
            if (p.pid == g_pearl_pid || p.pid == self) continue;
            if (std::find(tree.begin(), tree.end(), p.pid) == tree.end()) continue;
            if (p.comm != g_pearl_proc_name) continue;
            bool has_child = false;
            for (const auto &q : procs) {
                if (q.ppid == p.pid) { has_child = true; break; }
            }
            if (!has_child) targets.push_back(p.pid);
        }
        if (targets.empty()) {
            for (const auto &p : procs) {
                if (p.pid != self && p.comm == g_pearl_proc_name &&
                    std::find(tree.begin(), tree.end(), p.pid) != tree.end()) {
                    targets.push_back(p.pid);
                }
            }
        }
    } else {
        // External PeakMiner supervisor+worker: pick matching processes whose parent also matches.
        for (const auto &p : procs) {
            if (p.pid == self || p.comm != g_pearl_proc_name) continue;
            for (const auto &par : procs) {
                if (par.pid == p.ppid && par.comm == g_pearl_proc_name) {
                    targets.push_back(p.pid);
                    break;
                }
            }
        }
        if (targets.empty()) {
            for (const auto &p : procs) {
                if (p.pid != self && p.comm == g_pearl_proc_name) targets.push_back(p.pid);
            }
        }
    }
    return targets;
}

static void pearl_pause() {
    PauseMode pm = effective_pause_mode();
    if (pm == PauseMode::NOPAUSE) return;
    if (pm == PauseMode::API) {
        if (!g_pearl_paused.load()) {
            if (pearl_api_post("/control/pause", "{}", false)) {
                g_pearl_paused.store(true);
            }
        }
        return;
    }
    if (pm == PauseMode::WORKER) {
        std::lock_guard<std::mutex> lk(g_worker_mtx);
        if (g_pearl_paused.exchange(true)) return;
        g_paused_worker_pids = linux_find_pearl_workers();
        size_t ok = 0;
        for (pid_t w : g_paused_worker_pids) {
            if (kill(w, SIGSTOP) == 0) ++ok;
        }
        static size_t last_w = 0;
        if (ok != last_w) {
            last_w = ok;
            printf("[ORCH] Paused %zu %s worker PID(s) via SIGSTOP\n", ok, g_pearl_proc_name.c_str());
            fflush(stdout);
        }
        return;
    }
    if (g_pearl_pid > 0 && !g_pearl_paused.exchange(true)) {
        kill(-g_pearl_pid, SIGSTOP);
    }
}

static void pearl_resume() {
    PauseMode pm = effective_pause_mode();
    if (pm == PauseMode::NOPAUSE) return;
    if (pm == PauseMode::API) {
        if (g_pearl_paused.load()) {
            pearl_api_post("/control/resume", "{}", true);
            g_pearl_paused.store(false);
        }
        return;
    }
    if (pm == PauseMode::WORKER) {
        std::lock_guard<std::mutex> lk(g_worker_mtx);
        if (!g_pearl_paused.exchange(false)) return;
        for (pid_t w : g_paused_worker_pids) {
            kill(w, SIGCONT);
        }
        g_paused_worker_pids.clear();
        return;
    }
    if (g_pearl_pid > 0 && g_pearl_paused.exchange(false)) {
        kill(-g_pearl_pid, SIGCONT);
    }
}

static void pearl_stop_child() {
    if (g_pearl_pid > 0) {
        kill(-g_pearl_pid, SIGCONT);
        kill(-g_pearl_pid, SIGTERM);
        for (int i = 0; i < 20; ++i) {
            if (waitpid(g_pearl_pid, nullptr, WNOHANG) > 0) break;
            sleep_ms(50);
        }
        kill(-g_pearl_pid, SIGKILL);
        waitpid(g_pearl_pid, nullptr, 0);
        g_pearl_pid = -1;
    }
}

static bool pearl_spawn(const std::string &cmd) {
    if (cmd.empty()) return false;
    pid_t pid = fork();
    if (pid == 0) {
        setpgid(0, 0);
        execl("/bin/bash", "bash", "-c", cmd.c_str(), (char*)nullptr);
        _exit(127);
    }
    if (pid > 0) {
        setpgid(pid, pid);
        g_pearl_pid = pid;
        printf("[ORCH] Spawned child pgid=%d: %s\n", (int)pid, cmd.c_str());
        fflush(stdout);
        return true;
    }
    return false;
}
#endif

// ============================================================================
// Portable TLS Client Socket (OpenSSL on Linux, Schannel on Windows)
// ============================================================================
#ifdef _WIN32
static SOCKET connect_tcp_win(const std::string &host, int port) {
    struct addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    char port_s[16];
    snprintf(port_s, sizeof(port_s), "%d", port);
    if (getaddrinfo(host.c_str(), port_s, &hints, &res) != 0) return INVALID_SOCKET;
    SOCKET fd = INVALID_SOCKET;
    for (struct addrinfo *p = res; p; p = p->ai_next) {
        fd = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd == INVALID_SOCKET) continue;
        DWORD tv_ms = 10000;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, (const char*)&tv_ms, sizeof(tv_ms));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, (const char*)&tv_ms, sizeof(tv_ms));
        if (connect(fd, p->ai_addr, (int)p->ai_addrlen) == 0) break;
        closesocket(fd); fd = INVALID_SOCKET;
    }
    freeaddrinfo(res);
    if (fd != INVALID_SOCKET) {
        BOOL one = TRUE;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, (const char*)&one, sizeof(one));
        setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, (const char*)&one, sizeof(one));
    }
    return fd;
}

struct TlsSock {
    SOCKET sock = INVALID_SOCKET;
    CredHandle cred{};
    CtxtHandle ctx{};
    bool has_cred = false;
    bool has_ctx = false;
    SecPkgContext_StreamSizes sizes{};
    std::vector<uint8_t> enc_buf;
    std::vector<uint8_t> dec_buf;
    uint32_t last_err = 0;

    static bool send_raw(SOCKET s, const uint8_t *p, size_t n) {
        size_t off = 0;
        while (off < n) {
            int k = send(s, (const char*)(p + off), (int)(n - off), 0);
            if (k <= 0) return false;
            off += (size_t)k;
        }
        return true;
    }

    bool connect_tls(void*, const std::string &host, int port, bool &tcp_ok) {
        tcp_ok = false;
        last_err = 0;
        sock = connect_tcp_win(host, port);
        if (sock == INVALID_SOCKET) { last_err = (uint32_t)WSAGetLastError(); return false; }
        tcp_ok = true;

        SCHANNEL_CRED sc{};
        sc.dwVersion = SCHANNEL_CRED_VERSION;
        sc.dwFlags = SCH_CRED_NO_DEFAULT_CREDS | SCH_CRED_MANUAL_CRED_VALIDATION | SCH_CRED_IGNORE_NO_REVOCATION_CHECK | SCH_USE_STRONG_CRYPTO;
        TimeStamp ts{};
        SECURITY_STATUS st = AcquireCredentialsHandleA(
            nullptr, (SEC_CHAR*)UNISP_NAME_A, SECPKG_CRED_OUTBOUND,
            nullptr, &sc, nullptr, nullptr, &cred, &ts);
        if (st != SEC_E_OK) {
            last_err = (uint32_t)st;
            close_tls();
            return false;
        }
        has_cred = true;

        DWORD flags = ISC_REQ_SEQUENCE_DETECT | ISC_REQ_REPLAY_DETECT | ISC_REQ_CONFIDENTIALITY |
                      ISC_REQ_EXTENDED_ERROR | ISC_REQ_ALLOCATE_MEMORY | ISC_REQ_STREAM;
        SecBuffer out_b{0, SECBUFFER_TOKEN, nullptr};
        SecBufferDesc out_d{SECBUFFER_VERSION, 1, &out_b};
        DWORD out_flags = 0;

        st = InitializeSecurityContextA(
            &cred, nullptr, (SEC_CHAR*)host.c_str(), flags, 0, SECURITY_NATIVE_DREP,
            nullptr, 0, &ctx, &out_d, &out_flags, &ts);
        if (st != SEC_I_CONTINUE_NEEDED) {
            last_err = (uint32_t)st;
            if (out_b.pvBuffer) FreeContextBuffer(out_b.pvBuffer);
            close_tls();
            return false;
        }
        has_ctx = true;
        if (out_b.cbBuffer > 0 && out_b.pvBuffer) {
            bool ok = send_raw(sock, (const uint8_t*)out_b.pvBuffer, out_b.cbBuffer);
            FreeContextBuffer(out_b.pvBuffer);
            if (!ok) { last_err = (uint32_t)WSAGetLastError(); close_tls(); return false; }
        }

        enc_buf.clear();
        dec_buf.clear();
        while (st == SEC_I_CONTINUE_NEEDED || st == SEC_E_INCOMPLETE_MESSAGE) {
            if (enc_buf.empty() || st == SEC_E_INCOMPLETE_MESSAGE) {
                char tmp[16384];
                int r = recv(sock, tmp, sizeof(tmp), 0);
                if (r <= 0) { last_err = (uint32_t)WSAGetLastError(); close_tls(); return false; }
                enc_buf.insert(enc_buf.end(), (uint8_t*)tmp, (uint8_t*)tmp + r);
            }
            SecBuffer in_b[2] = {
                { (DWORD)enc_buf.size(), SECBUFFER_TOKEN, enc_buf.data() },
                { 0, SECBUFFER_EMPTY, nullptr }
            };
            SecBufferDesc in_d{SECBUFFER_VERSION, 2, in_b};
            SecBuffer hb_out{0, SECBUFFER_TOKEN, nullptr};
            SecBufferDesc hb_d{SECBUFFER_VERSION, 1, &hb_out};
            out_flags = 0;
            st = InitializeSecurityContextA(
                &cred, &ctx, (SEC_CHAR*)host.c_str(), flags, 0, SECURITY_NATIVE_DREP,
                &in_d, 0, &ctx, &hb_d, &out_flags, &ts);

            if (st == SEC_E_INCOMPLETE_MESSAGE) {
                if (hb_out.pvBuffer) FreeContextBuffer(hb_out.pvBuffer);
                continue;
            }
            if (st == SEC_E_OK || st == SEC_I_CONTINUE_NEEDED ||
                (FAILED(st) && (out_flags & ISC_RET_EXTENDED_ERROR))) {
                if (hb_out.cbBuffer > 0 && hb_out.pvBuffer) {
                    bool ok = send_raw(sock, (const uint8_t*)hb_out.pvBuffer, hb_out.cbBuffer);
                    FreeContextBuffer(hb_out.pvBuffer);
                    if (!ok) { last_err = (uint32_t)WSAGetLastError(); close_tls(); return false; }
                } else if (hb_out.pvBuffer) {
                    FreeContextBuffer(hb_out.pvBuffer);
                }
                if (in_b[1].BufferType == SECBUFFER_EXTRA && in_b[1].cbBuffer > 0) {
                    size_t extra = in_b[1].cbBuffer;
                    memmove(enc_buf.data(), enc_buf.data() + (enc_buf.size() - extra), extra);
                    enc_buf.resize(extra);
                } else {
                    enc_buf.clear();
                }
                if (FAILED(st)) {
                    last_err = (uint32_t)st;
                    close_tls();
                    return false;
                }
            } else {
                last_err = (uint32_t)st;
                if (hb_out.pvBuffer) FreeContextBuffer(hb_out.pvBuffer);
                close_tls();
                return false;
            }
        }
        if (st != SEC_E_OK) { last_err = (uint32_t)st; close_tls(); return false; }
        st = QueryContextAttributesA(&ctx, SECPKG_ATTR_STREAM_SIZES, &sizes);
        if (st != SEC_E_OK) {
            last_err = (uint32_t)st;
            close_tls();
            return false;
        }
        return true;
    }

    bool send_all(const uint8_t *data, size_t len) {
        if (!has_ctx || sock == INVALID_SOCKET) return false;
        size_t off = 0;
        std::vector<uint8_t> pkt;
        while (off < len) {
            size_t chunk = std::min(len - off, (size_t)sizes.cbMaximumMessage);
            pkt.resize((size_t)sizes.cbHeader + chunk + (size_t)sizes.cbTrailer);
            memcpy(pkt.data() + sizes.cbHeader, data + off, chunk);
            SecBuffer bufs[4] = {
                { sizes.cbHeader,  SECBUFFER_STREAM_HEADER,  pkt.data() },
                { (DWORD)chunk,    SECBUFFER_DATA,           pkt.data() + sizes.cbHeader },
                { sizes.cbTrailer, SECBUFFER_STREAM_TRAILER, pkt.data() + sizes.cbHeader + chunk },
                { 0,               SECBUFFER_EMPTY,          nullptr }
            };
            SecBufferDesc desc{SECBUFFER_VERSION, 4, bufs};
            if (EncryptMessage(&ctx, 0, &desc, 0) != SEC_E_OK) return false;
            size_t total = bufs[0].cbBuffer + bufs[1].cbBuffer + bufs[2].cbBuffer;
            if (!send_raw(sock, pkt.data(), total)) return false;
            off += chunk;
        }
        return true;
    }

    int read_some(uint8_t *out, size_t cap, int timeout_ms) {
        if (!dec_buf.empty()) {
            size_t take = std::min(cap, dec_buf.size());
            memcpy(out, dec_buf.data(), take);
            dec_buf.erase(dec_buf.begin(), dec_buf.begin() + (ptrdiff_t)take);
            return (int)take;
        }
        while (true) {
            if (!enc_buf.empty()) {
                SecBuffer bufs[4] = {
                    { (DWORD)enc_buf.size(), SECBUFFER_DATA, enc_buf.data() },
                    { 0, SECBUFFER_EMPTY, nullptr },
                    { 0, SECBUFFER_EMPTY, nullptr },
                    { 0, SECBUFFER_EMPTY, nullptr }
                };
                SecBufferDesc desc{SECBUFFER_VERSION, 4, bufs};
                SECURITY_STATUS st = DecryptMessage(&ctx, &desc, 0, nullptr);
                if (st == SEC_E_OK) {
                    const uint8_t *extra_ptr = nullptr;
                    DWORD extra_len = 0;
                    for (int i = 0; i < 4; ++i) {
                        if (bufs[i].BufferType == SECBUFFER_DATA && bufs[i].cbBuffer > 0) {
                            const uint8_t *dp = (const uint8_t*)bufs[i].pvBuffer;
                            dec_buf.insert(dec_buf.end(), dp, dp + bufs[i].cbBuffer);
                        } else if (bufs[i].BufferType == SECBUFFER_EXTRA && bufs[i].cbBuffer > 0) {
                            extra_ptr = (const uint8_t*)bufs[i].pvBuffer;
                            extra_len = bufs[i].cbBuffer;
                        }
                    }
                    if (extra_ptr && extra_len > 0) {
                        memmove(enc_buf.data(), extra_ptr, extra_len);
                        enc_buf.resize(extra_len);
                    } else {
                        enc_buf.clear();
                    }
                    if (!dec_buf.empty()) {
                        size_t take = std::min(cap, dec_buf.size());
                        memcpy(out, dec_buf.data(), take);
                        dec_buf.erase(dec_buf.begin(), dec_buf.begin() + (ptrdiff_t)take);
                        return (int)take;
                    }
                    continue;
                } else if (st == SEC_E_INCOMPLETE_MESSAGE) {
                    // need more encrypted bytes from socket
                } else {
                    return -1;
                }
            }
            fd_set rfds;
            FD_ZERO(&rfds);
            FD_SET(sock, &rfds);
            struct timeval tv{ timeout_ms / 1000, (timeout_ms % 1000) * 1000 };
            int sr = select(0, &rfds, nullptr, nullptr, &tv);
            if (sr < 0) return -1;
            if (sr == 0) return 0; // timeout
            char tmp[16384];
            int r = recv(sock, tmp, sizeof(tmp), 0);
            if (r <= 0) return -1;
            enc_buf.insert(enc_buf.end(), (uint8_t*)tmp, (uint8_t*)tmp + r);
        }
    }

    void close_tls() {
        if (has_ctx) { DeleteSecurityContext(&ctx); has_ctx = false; }
        if (has_cred) { FreeCredentialsHandle(&cred); has_cred = false; }
        if (sock != INVALID_SOCKET) { closesocket(sock); sock = INVALID_SOCKET; }
        enc_buf.clear();
        dec_buf.clear();
    }
};
#else
static int connect_tcp_posix(const std::string &host, int port) {
    struct addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    char port_s[16];
    snprintf(port_s, sizeof(port_s), "%d", port);
    if (getaddrinfo(host.c_str(), port_s, &hints, &res) != 0) return -1;
    int fd = -1;
    for (struct addrinfo *p = res; p; p = p->ai_next) {
        fd = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        struct timeval tv{10, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        if (connect(fd, p->ai_addr, p->ai_addrlen) == 0) break;
        close(fd); fd = -1;
    }
    freeaddrinfo(res);
    if (fd >= 0) {
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
    }
    return fd;
}

struct TlsSock {
    int fd = -1;
    SSL *ssl = nullptr;
    uint32_t last_err = 0;

    bool connect_tls(void *ssl_ctx_ptr, const std::string &host, int port, bool &tcp_ok) {
        tcp_ok = false;
        last_err = 0;
        fd = connect_tcp_posix(host, port);
        if (fd < 0) return false;
        tcp_ok = true;
        ssl = SSL_new((SSL_CTX*)ssl_ctx_ptr);
        if (!ssl) { close(fd); fd = -1; return false; }
        SSL_set_tlsext_host_name(ssl, host.c_str());
        SSL_set_fd(ssl, fd);
        if (SSL_connect(ssl) <= 0) {
            last_err = (uint32_t)ERR_get_error();
            SSL_free(ssl); ssl = nullptr;
            close(fd); fd = -1;
            return false;
        }
        return true;
    }

    bool send_all(const uint8_t *data, size_t len) {
        if (!ssl) return false;
        size_t off = 0;
        while (off < len) {
            int n = SSL_write(ssl, data + off, (int)(len - off));
            if (n <= 0) return false;
            off += (size_t)n;
        }
        return true;
    }

    int read_some(uint8_t *out, size_t cap, int timeout_ms) {
        if (!ssl || fd < 0) return -1;
        if (SSL_pending(ssl) == 0) {
            struct pollfd pfd{fd, POLLIN, 0};
            int pr = poll(&pfd, 1, timeout_ms);
            if (pr < 0) {
                if (errno == EINTR) return 0;
                return -1;
            }
            if (pr == 0) return 0;
        }
        int n = SSL_read(ssl, out, (int)cap);
        return (n > 0) ? n : -1;
    }

    void close_tls() {
        if (ssl) {
            SSL_shutdown(ssl);
            SSL_free(ssl);
            ssl = nullptr;
        }
        if (fd >= 0) {
            close(fd);
            fd = -1;
        }
    }
};
#endif

// ============================================================================
// Minimal safe hex + JSON field helpers
// ============================================================================
static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static bool hex_to_bytes(const std::string &hex, uint8_t *out, size_t nbytes) {
    if (hex.size() != nbytes * 2) return false;
    for (size_t i = 0; i < nbytes; ++i) {
        int hi = hexval(hex[2 * i]), lo = hexval(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return true;
}

static std::vector<uint8_t> hex_to_vec(const std::string &hex) {
    std::vector<uint8_t> v(hex.size() / 2);
    hex_to_bytes(hex, v.data(), v.size());
    return v;
}

static std::string bytes_to_hex(const uint8_t *b, size_t n) {
    static const char H[] = "0123456789abcdef";
    std::string s(n * 2, '0');
    for (size_t i = 0; i < n; ++i) {
        s[2 * i]     = H[(b[i] >> 4) & 15];
        s[2 * i + 1] = H[b[i] & 15];
    }
    return s;
}

static void put_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static bool json_get_str(const std::string &j, const char *key, std::string &out) {
    std::string pat = std::string("\"") + key + "\"";
    size_t pos = j.find(pat);
    if (pos == std::string::npos) return false;
    pos = j.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    pos++;
    while (pos < j.size() && (j[pos] == ' ' || j[pos] == '\t')) pos++;
    if (pos >= j.size() || j[pos] != '"') return false;
    pos++;
    size_t end = j.find('"', pos);
    if (end == std::string::npos) return false;
    out = j.substr(pos, end - pos);
    return true;
}

static bool json_get_u64(const std::string &j, const char *key, uint64_t &out) {
    std::string pat = std::string("\"") + key + "\"";
    size_t pos = j.find(pat);
    if (pos == std::string::npos) return false;
    pos = j.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    pos++;
    while (pos < j.size() && (j[pos] == ' ' || j[pos] == '\t')) pos++;
    if (pos >= j.size() || (j[pos] < '0' || j[pos] > '9')) return false;
    out = strtoull(j.c_str() + pos, nullptr, 10);
    return true;
}

static bool json_get_str_array(const std::string &j, const char *key, std::vector<std::string> &out) {
    out.clear();
    std::string pat = std::string("\"") + key + "\"";
    size_t pos = j.find(pat);
    if (pos == std::string::npos) return false;
    pos = j.find('[', pos + pat.size());
    if (pos == std::string::npos) return false;
    size_t end = j.find(']', pos);
    if (end == std::string::npos) return false;
    size_t p = pos + 1;
    while (p < end) {
        size_t q1 = j.find('"', p);
        if (q1 == std::string::npos || q1 >= end) break;
        size_t q2 = j.find('"', q1 + 1);
        if (q2 == std::string::npos || q2 >= end) break;
        out.push_back(j.substr(q1 + 1, q2 - q1 - 1));
        p = q2 + 1;
    }
    return true;
}

static bool base64_decode(const std::string &in, std::vector<uint8_t> &out) {
    out.clear();
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '=') break;
        int d = -1;
        if (c >= 'A' && c <= 'Z') d = c - 'A';
        else if (c >= 'a' && c <= 'z') d = 26 + (c - 'a');
        else if (c >= '0' && c <= '9') d = 52 + (c - '0');
        else if (c == '+') d = 62;
        else if (c == '/') d = 63;
        else return false;
        val = (val << 6) + (uint32_t)d;
        valb += 6;
        if (valb >= 0) {
            out.push_back((uint8_t)((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return true;
}

static void diff_to_target_le(double diff, uint8_t out_le[32]) {
    if (!(diff > 1.0)) {
        memset(out_le, 0xFF, 32);
        return;
    }
    uint64_t d = (uint64_t)llround(diff);
    if (d <= 1ULL) {
        memset(out_le, 0xFF, 32);
        return;
    }
    uint64_t rem = 0;
    uint32_t q[8] = {0};
    for (int i = 7; i >= 0; --i) {
        uint64_t cur = (rem << 32) | 0xFFFFFFFFULL;
        q[i] = (uint32_t)(cur / d);
        rem  = cur % d;
    }
    for (int i = 0; i < 8; ++i) put_le32(out_le + i * 4, q[i]);
}

struct JsonElem {
    enum Kind { J_STR, J_NUM, J_BOOL, J_ARRAY } kind = J_STR;
    std::string str;
    std::vector<std::string> arr;
};

static bool json_parse_top_array(const std::string &j, size_t open_bracket, std::vector<JsonElem> &out) {
    out.clear();
    if (open_bracket >= j.size() || j[open_bracket] != '[') return false;
    size_t p = open_bracket + 1;
    auto skip_ws = [&]() {
        while (p < j.size() && (j[p] == ' ' || j[p] == '\t' || j[p] == '\r' || j[p] == '\n')) p++;
    };
    while (p < j.size()) {
        skip_ws();
        if (p >= j.size()) return false;
        if (j[p] == ']') return true;
        JsonElem el;
        if (j[p] == '"') {
            el.kind = JsonElem::J_STR;
            p++;
            size_t e = j.find('"', p);
            if (e == std::string::npos) return false;
            el.str = j.substr(p, e - p);
            p = e + 1;
        } else if (j[p] == '[') {
            el.kind = JsonElem::J_ARRAY;
            int depth = 1;
            size_t start = p + 1;
            p++;
            bool in_s = false;
            while (p < j.size() && depth > 0) {
                if (j[p] == '"') in_s = !in_s;
                else if (!in_s) {
                    if (j[p] == '[') depth++;
                    else if (j[p] == ']') depth--;
                }
                p++;
            }
            if (depth != 0) return false;
            size_t end = p - 1;
            size_t q = start;
            while (q < end) {
                size_t q1 = j.find('"', q);
                if (q1 == std::string::npos || q1 >= end) break;
                size_t q2 = j.find('"', q1 + 1);
                if (q2 == std::string::npos || q2 >= end) break;
                el.arr.push_back(j.substr(q1 + 1, q2 - q1 - 1));
                q = q2 + 1;
            }
        } else if (j[p] == 't' || j[p] == 'f') {
            el.kind = JsonElem::J_BOOL;
            size_t start = p;
            while (p < j.size() && j[p] != ',' && j[p] != ']' && j[p] != ' ') p++;
            el.str = j.substr(start, p - start);
        } else {
            el.kind = JsonElem::J_NUM;
            size_t start = p;
            while (p < j.size() && j[p] != ',' && j[p] != ']' && j[p] != ' ') p++;
            el.str = j.substr(start, p - start);
        }
        out.push_back(std::move(el));
        skip_ws();
        if (p < j.size() && j[p] == ',') p++;
    }
    return false;
}

// ============================================================================
// NEB Header builder
// ============================================================================
struct NebJob {
    uint64_t gen = 0;
    int conn_idx = 0;
    std::vector<uint8_t> ex1;
    uint32_t ex2_size = 12;
    double diff_gh = 0.0;
    std::string job_id;
    int slot = -1;
    uint32_t height = 0;
    uint32_t version = 1;
    uint32_t time_start = 0;
    uint32_t time_window = 3600;
    uint32_t bits = 0;
    uint32_t tx_count = 1;
    uint32_t expiry = 0;
    uint8_t parent[32] = {0};
    uint8_t shares_root[32] = {0};
    uint8_t weights_hash[32] = {0};
    uint8_t target_le[32] = {0};
    std::vector<uint8_t> cb_prefix;
    std::vector<uint8_t> cb_suffix;
    std::vector<std::vector<uint8_t>> branch;
};

static void build_neb_header80(
    const NebJob &job,
    const std::vector<uint8_t> &ex1,
    const std::vector<uint8_t> &ex2,
    uint32_t ntime,
    uint8_t header80[80])
{
    std::vector<uint8_t> cb;
    cb.reserve(job.cb_prefix.size() + ex1.size() + ex2.size() + job.cb_suffix.size());
    cb.insert(cb.end(), job.cb_prefix.begin(), job.cb_prefix.end());
    cb.insert(cb.end(), ex1.begin(), ex1.end());
    cb.insert(cb.end(), ex2.begin(), ex2.end());
    cb.insert(cb.end(), job.cb_suffix.begin(), job.cb_suffix.end());

    uint8_t cb_hash[32];
    blake3_hash(cb.data(), cb.size(), cb_hash);

    uint8_t leaf_in[4 + 32];
    memcpy(leaf_in, "leaf", 4);
    memcpy(leaf_in + 4, cb_hash, 32);
    uint8_t h[32];
    blake3_hash(leaf_in, sizeof(leaf_in), h);

    for (const auto &sib : job.branch) {
        if (sib.size() != 32) continue;
        uint8_t node_in[4 + 64];
        memcpy(node_in, "node", 4);
        memcpy(node_in + 4, h, 32);
        memcpy(node_in + 36, sib.data(), 32);
        blake3_hash(node_in, sizeof(node_in), h);
    }

    uint8_t body_in[4 + 4 + 32 + 32];
    memcpy(body_in, "body", 4);
    put_le32(body_in + 4, job.tx_count);
    memcpy(body_in + 8, h, 32);
    memcpy(body_in + 40, job.shares_root, 32);
    uint8_t body_root[32];
    blake3_hash(body_in, sizeof(body_in), body_root);

    put_le32(header80 + 0, job.version);
    memcpy(header80 + 4, job.parent, 32);
    memcpy(header80 + 36, body_root, 32);
    put_le32(header80 + 68, ntime);
    put_le32(header80 + 72, job.bits);
    put_le32(header80 + 76, 0u);
}

// ============================================================================
// Multi-Endpoint Simultaneous Stratum State
// ============================================================================
enum class StratumProto { UNKNOWN = 0, INNOVLAB, STRATUM_V1 };

struct PoolConn {
    int idx = 0;
    StratumProto proto = StratumProto::UNKNOWN;
    std::string host;
    int port = 4370;

    std::mutex send_mu;
    TlsSock sock;
    std::atomic<bool> tls_open{false};

    std::vector<uint8_t> ex1;
    uint32_t ex2_size = 12;
    uint8_t pool_target_le[32] = {0};
    double pool_diff_gh = 0.0;
    bool has_pool_target = false;
};

struct SharedState {
    std::vector<std::unique_ptr<PoolConn>> conns;

    std::mutex job_mu;
    std::condition_variable slot_cv;
    NebJob cur_job;
    std::atomic<uint64_t> job_gen{0};
    std::atomic<int> cur_slot{-1};
    uint32_t last_seen_height = 0;
    int last_seen_slot = -1;
    uint8_t last_parent[32] = {0};
    int active_conn = -1;

    std::mutex model_mu;
    bool has_model = false;
    uint8_t model_wh[32] = {0};
    uint8_t model_packed[13000] = {0};

    std::atomic<uint64_t> req_id{10};
    std::atomic<uint64_t> shares_submitted{0};
    std::atomic<uint64_t> shares_accepted{0};
    std::atomic<uint64_t> shares_rejected{0};
    std::string wallet_worker;
};

static bool conn_send(PoolConn &c, const std::string &line) {
    std::lock_guard<std::mutex> lk(c.send_mu);
    if (!c.tls_open) return false;
    std::string msg = line + "\n";
    return c.sock.send_all((const uint8_t*)msg.data(), msg.size());
}

static void handle_stratum_line(SharedState &st, PoolConn &c, const std::string &line) {
    if (line.find("\"method\"") == std::string::npos) {
        uint64_t id = 0;
        if (json_get_u64(line, "id", id)) {
            if (id == 1) {
                std::string ex1_hex;
                uint64_t ex2_sz = 12;
                if (json_get_str(line, "extranonce1", ex1_hex)) {
                    json_get_u64(line, "extranonce2_size", ex2_sz);
                    std::lock_guard<std::mutex> lk(st.job_mu);
                    c.proto = StratumProto::INNOVLAB;
                    c.ex1 = hex_to_vec(ex1_hex);
                    c.ex2_size = (uint32_t)ex2_sz;
                    printf("[STRATUM:%d %s] Subscribed: ex1=%s ex2_size=%u\n",
                           c.idx, c.host.c_str(), ex1_hex.c_str(), c.ex2_size);
                    fflush(stdout);
                } else {
                    size_t rp = line.find("\"result\"");
                    size_t br = (rp != std::string::npos) ? line.find('[', rp) : std::string::npos;
                    std::vector<JsonElem> res;
                    if (br != std::string::npos && json_parse_top_array(line, br, res) && res.size() >= 3 && res[1].kind == JsonElem::J_STR) {
                        ex1_hex = res[1].str;
                        ex2_sz = strtoull(res[2].str.c_str(), nullptr, 10);
                        std::lock_guard<std::mutex> lk(st.job_mu);
                        c.proto = StratumProto::STRATUM_V1;
                        c.ex1 = hex_to_vec(ex1_hex);
                        c.ex2_size = (uint32_t)ex2_sz;
                        printf("[STRATUM:%d %s] Subscribed (StratumV1): ex1=%s ex2_size=%u\n",
                               c.idx, c.host.c_str(), ex1_hex.c_str(), c.ex2_size);
                        fflush(stdout);
                    }
                }
            } else if (id == 2) {
                printf("[STRATUM:%d %s] Authorize: %s\n", c.idx, c.host.c_str(), line.c_str());
                fflush(stdout);
            } else if (id >= 10) {
                if (line.find("\"result\":true") != std::string::npos || line.find("\"result\": true") != std::string::npos) {
                    uint64_t acc = ++st.shares_accepted;
                    printf("[SHARE:%d] ACCEPTED! (total A=%llu R=%llu)\n",
                           c.idx, (unsigned long long)acc, (unsigned long long)st.shares_rejected.load());
                } else {
                    uint64_t rej = ++st.shares_rejected;
                    printf("[SHARE:%d] REJECTED! (total A=%llu R=%llu) resp=%s\n",
                           c.idx, (unsigned long long)st.shares_accepted.load(), (unsigned long long)rej, line.c_str());
                }
                fflush(stdout);
            }
        }
        return;
    }

    std::string method;
    if (!json_get_str(line, "method", method)) return;

    if (method == "mining.set_target") {
        std::vector<std::string> arr;
        if (json_get_str_array(line, "params", arr) && !arr.empty()) {
            uint8_t tgt[32];
            if (hex_to_bytes(arr[0], tgt, 32)) {
                double tv = 0.0;
                for (int b = 31; b >= 0; --b) tv = tv * 256.0 + (double)tgt[b];
                double dgh = (tv > 0.0) ? (ldexp(1.0, 256) / tv / 1e9) : 0.0;
                std::lock_guard<std::mutex> lk(st.job_mu);
                memcpy(c.pool_target_le, tgt, 32);
                c.has_pool_target = true;
                c.pool_diff_gh = dgh;
                printf("[STRATUM:%d %s] set_target diff=%.3fG\n", c.idx, c.host.c_str(), dgh);
                fflush(stdout);
                if (st.cur_job.slot == 1 && st.cur_job.conn_idx == c.idx &&
                    dgh >= 1e-6 && memcmp(st.cur_job.target_le, tgt, 32) != 0) {
                    memcpy(st.cur_job.target_le, tgt, 32);
                    st.cur_job.diff_gh = dgh;
                    st.cur_job.gen = ++st.job_gen;
                    if (g_eng_for_abort) tess_set_abort(g_eng_for_abort, 1u);
                    st.slot_cv.notify_all();
                }
            }
        }
    } else if (method == "mining.set_difficulty") {
        size_t p = line.find("\"params\"");
        size_t br = (p != std::string::npos) ? line.find('[', p) : std::string::npos;
        std::vector<JsonElem> params;
        if (br != std::string::npos && json_parse_top_array(line, br, params) && !params.empty()) {
            double diff = strtod(params[0].str.c_str(), nullptr);
            if (diff > 0.0) {
                uint8_t tgt[32];
                diff_to_target_le(diff, tgt);
                double dgh = diff / 1e9;
                std::lock_guard<std::mutex> lk(st.job_mu);
                memcpy(c.pool_target_le, tgt, 32);
                c.has_pool_target = true;
                c.pool_diff_gh = dgh;
                printf("[STRATUM:%d %s] set_difficulty diff=%.3fG\n", c.idx, c.host.c_str(), dgh);
                fflush(stdout);
                if (st.cur_job.slot == 1 && st.cur_job.conn_idx == c.idx &&
                    dgh >= 1e-6 && memcmp(st.cur_job.target_le, tgt, 32) != 0) {
                    memcpy(st.cur_job.target_le, tgt, 32);
                    st.cur_job.diff_gh = dgh;
                    st.cur_job.gen = ++st.job_gen;
                    if (g_eng_for_abort) tess_set_abort(g_eng_for_abort, 1u);
                    st.slot_cv.notify_all();
                }
            }
        }
    } else if (method == "mining.set_model") {
        size_t p = line.find("\"params\"");
        if (p == std::string::npos) return;
        p = line.find('[', p);
        if (p == std::string::npos) return;
        size_t q_start = p + 1;
        while (q_start < line.size() && (line[q_start] == ' ' || line[q_start] == '\t')) q_start++;
        if (q_start >= line.size()) return;

        uint8_t wh[32], packed[13000];
        std::string wh_hex;
        if (line[q_start] == '"') {
            // HeroMiners StratumV1: ["wh_hex", slot, "weights_base64"]
            std::vector<JsonElem> params;
            if (!json_parse_top_array(line, p, params) || params.size() < 3) return;
            int slot = atoi(params[1].str.c_str());
            if (slot != 1) return;
            wh_hex = params[0].str;
            std::vector<uint8_t> raw;
            if (!hex_to_bytes(wh_hex, wh, 32) || !base64_decode(params[2].str, raw) || raw.size() != 13000) return;
            memcpy(packed, raw.data(), 13000);
        } else {
            // InnovLab: [slot, "wh_hex", "weights_hex"]
            int slot = atoi(line.c_str() + q_start);
            if (slot != 1) return;
            size_t q1 = line.find('"', q_start);
            size_t q2 = (q1 != std::string::npos) ? line.find('"', q1 + 1) : std::string::npos;
            size_t q3 = (q2 != std::string::npos) ? line.find('"', q2 + 1) : std::string::npos;
            size_t q4 = (q3 != std::string::npos) ? line.find('"', q3 + 1) : std::string::npos;
            if (q4 == std::string::npos) return;
            wh_hex = line.substr(q1 + 1, q2 - q1 - 1);
            std::string w_hex = line.substr(q3 + 1, q4 - q3 - 1);
            if (!hex_to_bytes(wh_hex, wh, 32) || !hex_to_bytes(w_hex, packed, 13000)) return;
        }

        bool is_new = false;
        {
            std::lock_guard<std::mutex> lk(st.model_mu);
            if (!st.has_model || memcmp(st.model_wh, wh, 32) != 0) {
                memcpy(st.model_wh, wh, 32);
                memcpy(st.model_packed, packed, 13000);
                st.has_model = true;
                is_new = true;
            }
        }
        if (is_new) {
            printf("[STRATUM:%d %s] Received NEW Slot 1 model wh=%s... (GPU-Direct ready)\n",
                   c.idx, c.host.c_str(), wh_hex.substr(0, 16).c_str());
            fflush(stdout);
            st.slot_cv.notify_all();
        }
    } else if (method == "mining.notify") {
        uint64_t slot_u = 0, height = 0, ver = 1, tstart = 0, twind = 3600, bits = 0, txcnt = 1, exp = 0;
        std::string jid, parent_h, shroot_h, wh_h, cb_pre_h, cb_suf_h, shtgt_h;
        std::vector<std::string> branch_h;

        size_t p = line.find("\"params\"");
        size_t br = (p != std::string::npos) ? line.find('[', p) : std::string::npos;
        size_t first = (br != std::string::npos) ? br + 1 : std::string::npos;
        while (first != std::string::npos && first < line.size() && (line[first] == ' ' || line[first] == '\t')) first++;
        if (first == std::string::npos || first >= line.size()) return;

        if (line[first] == '{') {
            if (!json_get_str(line, "job_id", jid) || !json_get_u64(line, "slot", slot_u)) return;
            json_get_u64(line, "height", height);
            json_get_u64(line, "version", ver);
            json_get_u64(line, "time_start", tstart);
            json_get_u64(line, "time_window", twind);
            json_get_u64(line, "bits", bits);
            json_get_u64(line, "tx_count", txcnt);
            json_get_u64(line, "expiry", exp);
            json_get_str(line, "parent", parent_h);
            json_get_str(line, "shares_root", shroot_h);
            json_get_str(line, "weights_hash", wh_h);
            json_get_str(line, "coinbase_prefix", cb_pre_h);
            json_get_str(line, "coinbase_suffix", cb_suf_h);
            json_get_str(line, "share_target", shtgt_h);
            json_get_str_array(line, "branch", branch_h);
        } else {
            // HeroMiners StratumV1 15-element params array
            std::vector<JsonElem> arr;
            if (!json_parse_top_array(line, br, arr) || arr.size() < 15) return;
            jid      = arr[0].str;
            parent_h = arr[1].str;
            cb_pre_h = arr[2].str;
            cb_suf_h = arr[3].str;
            branch_h = std::move(arr[4].arr);
            ver      = strtoull(arr[5].str.c_str(), nullptr, 16);
            bits     = strtoull(arr[6].str.c_str(), nullptr, 16);
            tstart   = strtoull(arr[7].str.c_str(), nullptr, 16);
            height   = strtoull(arr[9].str.c_str(), nullptr, 10);
            wh_h     = arr[10].str;
            slot_u   = strtoull(arr[11].str.c_str(), nullptr, 10);
            txcnt    = strtoull(arr[12].str.c_str(), nullptr, 16);
            shroot_h = arr[13].str;
            exp      = strtoull(arr[14].str.c_str(), nullptr, 16);
            twind    = (exp > tstart) ? (exp - tstart) : 60ull;
        }

        int slot = (int)slot_u;
        uint32_t h32 = (uint32_t)height;
        uint8_t par[32] = {0};
        hex_to_bytes(parent_h, par, 32);

        std::lock_guard<std::mutex> lk(st.job_mu);
        if (c.ex1.empty()) return;

        const bool is_new_block = (h32 > st.last_seen_height)
                               || (slot != st.last_seen_slot && h32 >= st.last_seen_height)
                               || (h32 == st.last_seen_height && memcmp(par, st.last_parent, 32) != 0);

        if (slot == 1) {
            const bool warm_takeover = (!is_new_block && c.idx != st.active_conn && h32 == st.last_seen_height
                                        && c.pool_diff_gh >= 1.0 && st.cur_job.diff_gh < 1.0);
            if (!is_new_block && c.idx != st.active_conn && !warm_takeover) {
                return;
            }
            const double prev_diff = st.cur_job.diff_gh;
            NebJob jb;
            jb.conn_idx = c.idx;
            jb.ex1 = c.ex1;
            jb.ex2_size = c.ex2_size;
            jb.job_id = jid;
            jb.slot = 1;
            jb.height = h32;
            jb.version = (uint32_t)ver;
            jb.time_start = (uint32_t)tstart;
            jb.time_window = (uint32_t)twind;
            jb.bits = (uint32_t)bits;
            jb.tx_count = (uint32_t)txcnt;
            jb.expiry = (uint32_t)exp;
            memcpy(jb.parent, par, 32);
            hex_to_bytes(shroot_h, jb.shares_root, 32);
            hex_to_bytes(wh_h, jb.weights_hash, 32);
            jb.cb_prefix = hex_to_vec(cb_pre_h);
            jb.cb_suffix = hex_to_vec(cb_suf_h);
            for (const auto &bh : branch_h) jb.branch.push_back(hex_to_vec(bh));
            if (c.has_pool_target) memcpy(jb.target_le, c.pool_target_le, 32);
            else hex_to_bytes(shtgt_h, jb.target_le, 32);
            jb.diff_gh = c.has_pool_target ? c.pool_diff_gh : 0.0;

            int prev_slot = st.cur_slot.load();
            jb.gen = ++st.job_gen;
            st.cur_job = std::move(jb);
            st.cur_slot.store(1);
            st.last_seen_height = h32;
            st.last_seen_slot = 1;
            memcpy(st.last_parent, par, 32);
            st.active_conn = c.idx;
            if (prev_slot == 1 && g_eng_for_abort) tess_set_abort(g_eng_for_abort, 1u);
            st.slot_cv.notify_all();

            if (prev_slot != 1) {
                printf("[FAST-WIN:%d %s] >>> SLOT1 BLOCK height=%u job=%s!\n",
                       c.idx, c.host.c_str(), (unsigned)h32, jid.c_str());
            } else if (warm_takeover) {
                printf("[WARM-TAKEOVER:%d %s] >>> Switching h=%u to diff=%.2fG (was %.3fG) job=%s\n",
                       c.idx, c.host.c_str(), (unsigned)h32, c.pool_diff_gh, prev_diff, jid.c_str());
            } else if (is_new_block) {
                printf("[FAST-WIN:%d %s] >>> SLOT1 NEXT height=%u job=%s!\n",
                       c.idx, c.host.c_str(), (unsigned)h32, jid.c_str());
            } else {
                printf("[NOTIFY:%d %s] SLOT1 refresh h=%u job=%s\n",
                       c.idx, c.host.c_str(), (unsigned)h32, jid.c_str());
            }
            fflush(stdout);
        } else {
            if (st.cur_slot.load() == 1 && (h32 >= st.last_seen_height || memcmp(par, st.last_parent, 32) != 0)) {
                st.cur_slot.store(0);
                st.job_gen++;
                if (g_eng_for_abort) tess_set_abort(g_eng_for_abort, 1u);
                st.slot_cv.notify_all();
                st.last_seen_height = std::max(st.last_seen_height, h32);
                st.last_seen_slot = 0;
                memcpy(st.last_parent, par, 32);
                st.active_conn = c.idx;
                printf("[FAST-WIN:%d %s] <<< SLOT0 BLOCK height=%u job=%s! Returning GPU to Pearl...\n",
                       c.idx, c.host.c_str(), (unsigned)h32, jid.c_str());
                fflush(stdout);
            } else if (st.last_seen_slot == -1) {
                st.cur_slot.store(0);
                st.last_seen_height = h32;
                st.last_seen_slot = 0;
                memcpy(st.last_parent, par, 32);
                st.active_conn = c.idx;
                printf("[STRATUM:%d %s] Initial Slot0 h=%u (Pearl mining...)\n",
                       c.idx, c.host.c_str(), (unsigned)h32);
                fflush(stdout);
            } else if (h32 > st.last_seen_height) {
                st.last_seen_height = h32;
                memcpy(st.last_parent, par, 32);
            }
        }
    }
}

static int run_bench_file(const char *dataset_path, const char *models_json_path, int gpu_id, int cpu_threads) {
    FILE *f = fopen(models_json_path, "rb");
    if (!f) { perror(models_json_path); return 1; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::string js(sz, '\0');
    if ((long)fread(js.data(), 1, sz, f) != sz) { fclose(f); return 1; }
    fclose(f);

    size_t s1 = js.find("\"slot1\"");
    if (s1 == std::string::npos) { fprintf(stderr, "No slot1 in %s\n", models_json_path); return 1; }
    std::string sub = js.substr(s1);
    std::string wh_hex, w_hex;
    if (!json_get_str(sub, "weights_hash", wh_hex) || !json_get_str(sub, "weights_hex", w_hex)) {
        fprintf(stderr, "Failed to parse slot1 weights in %s\n", models_json_path);
        return 1;
    }
    uint8_t wh[32], packed[13000];
    if (!hex_to_bytes(wh_hex, wh, 32) || !hex_to_bytes(w_hex, packed, 13000)) {
        return 1;
    }

    TessEngine *eng_cpu = tess_create(dataset_path, gpu_id);
    if (!eng_cpu) return 1;
    uint32_t M_cpu = 0; double keep2_cpu = 0.0;
    double cpu_ms = tess_prepare_model_cpu(eng_cpu, packed, wh, cpu_threads, &M_cpu, &keep2_cpu);
    double gpu_ms = tess_upload_and_build_gpu(eng_cpu);
    printf("[TIMING-V1] CPU prep (%d thr) = %.2f ms | GPU upload+build = %.2f ms | M=%u (k<=2=%.2f%%)\n",
           cpu_threads, cpu_ms, gpu_ms, M_cpu, keep2_cpu);

    TessEngine *eng_gpu = tess_create(dataset_path, gpu_id);
    if (!eng_gpu) { tess_destroy(eng_cpu); return 1; }
    uint32_t M_gpu = 0; double keep2_gpu = 0.0;
    double gdir_ms = tess_build_model_gpu_direct(eng_gpu, packed, wh, &M_gpu, &keep2_gpu);
    printf("[TIMING-V2] GPU-Direct FULL build (7089 samples) = %.2f ms | M_cpu=%u M_gpu=%u\n",
           gdir_ms, M_cpu, M_gpu);

    bool parity_ok = tess_verify_parity(eng_cpu, eng_gpu);
    tess_destroy(eng_cpu);
    if (!parity_ok) {
        tess_destroy(eng_gpu);
        return 2;
    }
    int rc = tess_self_test_and_bench(eng_gpu, 4.0);
    tess_destroy(eng_gpu);
    return rc;
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--version" || a == "-V") {
            printf("neb-tess-miner 3.0.3-oss\n");
            fflush(stdout);
            return 0;
        }
    }

    std::string dataset = "Cache/neb-datasets.bin";
    std::vector<std::pair<std::string, int>> pools;
    std::string wallet_worker;
    std::string password = "x";
    std::string pearl_cmd;
    std::string bench_json;
    int gpu_id = 0;
    int cpu_threads = 32;
    int kernel_mode = 0;
    uint32_t batch_nonces = 64u * 1024u * 1024u;

    if (const char *env_port = getenv("PEARL_API_PORT")) {
        int p = atoi(env_port);
        if (p > 0) g_pearl_api_port = p;
    }
    if (const char *env_key = getenv("PEARL_API_KEY")) {
        g_pearl_api_key = env_key;
    }
    if (const char *env_pm = getenv("PEARL_PAUSE_MODE")) {
        g_pause_mode = parse_pause_mode_str(env_pm);
    }
    if (const char *env_pn = getenv("PEARL_PROC_NAME")) {
        if (env_pn[0]) g_pearl_proc_name = env_pn;
    }

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dataset" && i + 1 < argc) dataset = argv[++i];
        else if (a == "--pool" && i + 1 < argc) {
            std::string hp = argv[++i];
            size_t c = hp.rfind(':');
            if (c != std::string::npos) pools.push_back({hp.substr(0, c), atoi(hp.substr(c + 1).c_str())});
        }
        else if (a == "--wallet" && i + 1 < argc) wallet_worker = argv[++i];
        else if (a == "--password" && i + 1 < argc) password = argv[++i];
        else if (a == "--pearl-cmd" && i + 1 < argc) pearl_cmd = argv[++i];
        else if (a == "--pearl-api-port" && i + 1 < argc) g_pearl_api_port = atoi(argv[++i]);
        else if (a == "--pearl-api-key" && i + 1 < argc) g_pearl_api_key = argv[++i];
        else if (a == "--pause-mode" && i + 1 < argc) g_pause_mode = parse_pause_mode_str(argv[++i]);
        else if (a == "--no-pause") g_pause_mode = PauseMode::NOPAUSE;
        else if (a == "--pearl-proc-name" && i + 1 < argc) g_pearl_proc_name = argv[++i];
        else if (a == "--gpu" && i + 1 < argc) gpu_id = atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) cpu_threads = atoi(argv[++i]);
        else if (a == "--mode" && i + 1 < argc) {
            std::string m = argv[++i];
            kernel_mode = (m == "decoupled" || m == "1") ? 1 : 0;
        }
        else if (a == "--batch" && i + 1 < argc) batch_nonces = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (a == "--bench" && i + 1 < argc) bench_json = argv[++i];
    }

    if (!bench_json.empty()) {
        return run_bench_file(dataset.c_str(), bench_json.c_str(), gpu_id, cpu_threads);
    }

    if (pools.empty() || wallet_worker.empty()) {
        fprintf(stderr, "Usage: %s --dataset <neb-datasets.bin> --pool host:port [--pool host2:port2] --wallet addr.worker [--gpu id] [--mode fused|decoupled] [--pearl-cmd '...'] [--pearl-api-port port] [--pearl-api-key key]\n", argv[0]);
        return 1;
    }

#ifdef _WIN32
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
    SetConsoleCtrlHandler(on_win_ctrl, TRUE);
    void *ssl_ctx = nullptr;
#else
    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);
    signal(SIGPIPE, SIG_IGN);
    SSL_library_init();
    SSL_load_error_strings();
    SSL_CTX *ssl_ctx = SSL_CTX_new(TLS_client_method());
#endif

    // Spawn Pearl child BEFORE CUDA init
    if (!pearl_cmd.empty()) {
        pearl_spawn(pearl_cmd);
    }

    TessEngine *eng = tess_create(dataset.c_str(), gpu_id);
    if (!eng) { pearl_stop_child(); return 1; }
    g_eng_for_abort = eng;
    printf("[ORCH] Pause mode: %s (proc=%s)\n", pause_mode_name(effective_pause_mode()), g_pearl_proc_name.c_str());
    fflush(stdout);

    SharedState st;
    st.wallet_worker = wallet_worker;
    for (size_t i = 0; i < pools.size(); ++i) {
        auto pc = std::make_unique<PoolConn>();
        pc->idx = (int)i;
        pc->host = pools[i].first;
        pc->port = pools[i].second;
        st.conns.push_back(std::move(pc));
    }

    std::vector<std::thread> stratum_thrs;
    for (size_t i = 0; i < st.conns.size(); ++i) {
        stratum_thrs.emplace_back([&, i]() {
            PoolConn &c = *st.conns[i];
            while (!g_stop.load()) {
                printf("[STRATUM:%d] Connecting TLS to %s:%d ...\n", c.idx, c.host.c_str(), c.port);
                fflush(stdout);
                bool tcp_ok = false;
                if (!c.sock.connect_tls((void*)ssl_ctx, c.host, c.port, tcp_ok)) {
                    if (!tcp_ok) {
                        fprintf(stderr, "[STRATUM:%d] TCP failed to %s:%d, retrying in 3s...\n", c.idx, c.host.c_str(), c.port);
                    } else {
                        fprintf(stderr, "[STRATUM:%d] TLS handshake failed to %s:%d (err=0x%08X)\n",
                                c.idx, c.host.c_str(), c.port, c.sock.last_err);
                    }
                    sleep_ms(3000);
                    continue;
                }
                {
                    std::lock_guard<std::mutex> lk(c.send_mu);
                    c.tls_open = true;
                }
                printf("[STRATUM:%d] TLS connected to %s:%d!\n", c.idx, c.host.c_str(), c.port);
                fflush(stdout);

                conn_send(c, "{\"id\":1,\"method\":\"mining.subscribe\",\"params\":[\"neb-dual/3.0\",\"neb-pool/1\"]}");
                conn_send(c, "{\"id\":2,\"method\":\"mining.authorize\",\"params\":[\"" + st.wallet_worker + "\",\"" + password + "\"]}");

                std::string buf;
                uint8_t tmp[8192];
                while (!g_stop.load()) {
                    int n = c.sock.read_some(tmp, sizeof(tmp), 500);
                    if (n < 0) break;
                    if (n == 0) continue;
                    buf.append((const char*)tmp, (size_t)n);
                    size_t nl;
                    while ((nl = buf.find('\n')) != std::string::npos) {
                        std::string line = buf.substr(0, nl);
                        buf.erase(0, nl + 1);
                        if (!line.empty() && line.back() == '\r') line.pop_back();
                        if (!line.empty()) handle_stratum_line(st, c, line);
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(c.send_mu);
                    c.tls_open = false;
                }
                c.sock.close_tls();
                if (!g_stop.load()) {
                    fprintf(stderr, "[STRATUM:%d] Disconnected from %s:%d, reconnecting in 2s...\n",
                            c.idx, c.host.c_str(), c.port);
                    sleep_ms(2000);
                }
            }
        });
    }

    struct PendingShare {
        int conn_idx = 0;
        uint32_t height = 0;
        std::string job_id;
        double diff_gh = 0.0;
        uint32_t ntime = 0;
        std::vector<uint8_t> ex2;
        uint8_t weights_hash[32] = {0};
        uint8_t hdr80[80] = {0};
        uint8_t target_le[32] = {0};
        uint32_t hit_nonce = 0;
    };
    std::mutex sub_mu;
    std::condition_variable sub_cv;
    std::deque<PendingShare> sub_q;
    auto last_lowdiff_sub = std::chrono::steady_clock::now() - std::chrono::seconds(10);

    std::thread verify_thr([&]() {
        while (true) {
            PendingShare item;
            {
                std::unique_lock<std::mutex> lk(sub_mu);
                sub_cv.wait(lk, [&]() { return !sub_q.empty() || g_stop.load(); });
                if (sub_q.empty() && g_stop.load()) break;
                item = std::move(sub_q.front());
                sub_q.pop_front();
            }
            if (g_stop.load() || st.cur_slot.load() != 1) continue;
            bool low_diff = (item.diff_gh < 1.0);
            if (low_diff) {
                auto now_sub = std::chrono::steady_clock::now();
                if (std::chrono::duration<double, std::milli>(now_sub - last_lowdiff_sub).count() < 120.0) {
                    continue;
                }
                last_lowdiff_sub = now_sub;
            }
            uint8_t tkt[32];
            if (tess_verify_cpu_snapshot(eng, item.weights_hash, item.hdr80, item.hit_nonce, item.target_le, tkt)) {
                if (g_stop.load() || st.cur_slot.load() != 1) continue;
                uint64_t rid = st.req_id++;
                st.shares_submitted++;
                std::string ex2_hex = bytes_to_hex(item.ex2.data(), item.ex2.size());
                char sub[512];
                if (st.conns[item.conn_idx]->proto == StratumProto::STRATUM_V1) {
                    snprintf(sub, sizeof(sub),
                             "{\"id\":%llu,\"method\":\"mining.submit\",\"params\":[\"%s\",\"%s\",\"%s\",\"%08x\",\"%08x\"]}",
                             (unsigned long long)rid, st.wallet_worker.c_str(),
                             item.job_id.c_str(), ex2_hex.c_str(), item.ntime, item.hit_nonce);
                } else {
                    snprintf(sub, sizeof(sub),
                             "{\"id\":%llu,\"method\":\"mining.submit\",\"params\":[\"%s\",\"%s\",\"%s\",%u,%u]}",
                             (unsigned long long)rid, st.wallet_worker.c_str(),
                             item.job_id.c_str(), ex2_hex.c_str(), item.ntime, item.hit_nonce);
                }
                conn_send(*st.conns[item.conn_idx], sub);
                printf("[SHARE:%d] Submitted VERIFIED share h=%u job=%s diff=%.2fG nonce=%u\n",
                       item.conn_idx, item.height, item.job_id.c_str(), item.diff_gh, item.hit_nonce);
                fflush(stdout);
            }
        }
    });

    auto run_start = std::chrono::steady_clock::now();
    double total_tess_s = 0.0;
    uint64_t ex2_counter = 1;

    while (!g_stop.load()) {
        if (st.cur_slot.load() != 1) {
            pearl_resume();
            std::unique_lock<std::mutex> lk(st.job_mu);
            st.slot_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                return g_stop.load() || st.cur_slot.load() == 1;
            });
            continue;
        }

        bool pearl_paused_now = false;
        auto burst_t0 = std::chrono::steady_clock::now();
        uint64_t burst_eval = 0, burst_scan = 0;
        double gpu_build_ms = 0.0;
        uint32_t burst_height = 0;

        while (!g_stop.load() && st.cur_slot.load() == 1) {
            NebJob job;
            {
                std::lock_guard<std::mutex> lk(st.job_mu);
                job = st.cur_job;
            }
            if (job.slot != 1 || job.ex1.empty()) {
                std::unique_lock<std::mutex> lk(st.job_mu);
                st.slot_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                    return g_stop.load() || st.cur_slot.load() != 1 || st.job_gen.load() != job.gen;
                });
                continue;
            }
            burst_height = job.height;

            if (!tess_has_gpu_model(eng, job.weights_hash)) {
                uint8_t packed_copy[13000], wh_copy[32];
                while (!g_stop.load() && st.cur_slot.load() == 1) {
                    bool ready = false;
                    {
                        std::lock_guard<std::mutex> lk(st.model_mu);
                        if (st.has_model && memcmp(st.model_wh, job.weights_hash, 32) == 0) {
                            memcpy(wh_copy, st.model_wh, 32);
                            memcpy(packed_copy, st.model_packed, 13000);
                            ready = true;
                        }
                    }
                    if (ready) break;
                    std::unique_lock<std::mutex> lk(st.job_mu);
                    st.slot_cv.wait_for(lk, std::chrono::milliseconds(20));
                }
                if (g_stop.load() || st.cur_slot.load() != 1) break;
                if (!pearl_paused_now) {
                    pearl_pause();
                    burst_t0 = std::chrono::steady_clock::now();
                    pearl_paused_now = true;
                }
                uint32_t M = 0; double keep2 = 0.0;
                double bms = tess_build_model_gpu_direct(eng, packed_copy, wh_copy, &M, &keep2);
                if (bms > 0.0) {
                    gpu_build_ms += bms;
                    printf("[NEB] GPU-Direct build in %.2f ms (h=%u M=%u k<=2=%.2f%%)\n",
                           bms, job.height, M, keep2);
                    fflush(stdout);
                }
            } else if (!pearl_paused_now) {
                pearl_pause();
                burst_t0 = std::chrono::steady_clock::now();
                pearl_paused_now = true;
            }

            if (g_stop.load() || st.cur_slot.load() != 1) break;
            if (st.job_gen.load() != job.gen) continue;

            std::vector<uint8_t> ex2_slot[2];
            uint32_t ntime_slot[2] = {job.time_start, job.time_start};
            uint8_t hdr80_slot[2][80];

            auto prepare_slot_hdr = [&](int s) {
                ex2_slot[s].assign(job.ex2_size, 0);
                uint64_t ec = ex2_counter++;
                for (uint32_t b = 0; b < job.ex2_size && b < 8; ++b) {
                    ex2_slot[s][b] = (uint8_t)((ec >> (8 * b)) & 0xFFu);
                }
                ntime_slot[s] = job.time_start;
                build_neb_header80(job, job.ex1, ex2_slot[s], ntime_slot[s], hdr80_slot[s]);
                tess_set_job(eng, hdr80_slot[s], job.target_le);
            };

            auto enqueue_hits_slot = [&](int s, const std::vector<uint32_t> &hits_vec) {
                if (hits_vec.empty()) return;
                double t_val = 0.0;
                for (int b = 31; b >= 0; --b) t_val = t_val * 256.0 + (double)job.target_le[b];
                double diff_gh = (t_val > 0.0) ? (ldexp(1.0, 256) / t_val / 1e9) : 0.0;
                bool low_diff = (diff_gh < 1.0);
                std::lock_guard<std::mutex> lk(sub_mu);
                for (uint32_t hn : hits_vec) {
                    PendingShare ps;
                    ps.conn_idx = job.conn_idx;
                    ps.height = job.height;
                    ps.job_id = job.job_id;
                    ps.diff_gh = diff_gh;
                    ps.ntime = ntime_slot[s];
                    ps.ex2 = ex2_slot[s];
                    memcpy(ps.weights_hash, job.weights_hash, 32);
                    memcpy(ps.hdr80, hdr80_slot[s], 80);
                    memcpy(ps.target_le, job.target_le, 32);
                    ps.hit_nonce = hn;
                    sub_q.push_back(std::move(ps));
                    if (low_diff) break;
                }
                sub_cv.notify_one();
            };

            uint64_t active_gen = job.gen;
            uint64_t next_nonce = 0;
            std::vector<uint32_t> hits;
            uint64_t slot_scanned[2] = {0, 0};
            bool in_flight[2] = {false, false};
            int cur = 0;

            tess_set_abort(eng, 0u);
            prepare_slot_hdr(cur);

            if (kernel_mode == 0) {
                slot_scanned[cur] = tess_launch_batch_async(eng, cur, (uint32_t)next_nonce, batch_nonces);
                in_flight[cur] = true;
                next_nonce += slot_scanned[cur];
            }

            while (!g_stop.load() && st.job_gen.load() == active_gen) {
                if (kernel_mode == 1) {
                    if (next_nonce + batch_nonces > 0x100000000ull) {
                        prepare_slot_hdr(0);
                        next_nonce = 0;
                    }
                    uint64_t eval_k2 = 0;
                    uint64_t sc = tess_mine_batch(eng, (uint32_t)next_nonce, batch_nonces, 1, hits, &eval_k2);
                    next_nonce += sc;
                    burst_scan += sc;
                    burst_eval += eval_k2;
                    if (st.cur_slot.load() == 1) enqueue_hits_slot(0, hits);
                    continue;
                }

                int nxt = cur ^ 1;
                if (next_nonce + slot_scanned[cur] > 0x100000000ull) {
                    prepare_slot_hdr(nxt);
                    next_nonce = 0;
                } else {
                    ex2_slot[nxt] = ex2_slot[cur];
                    ntime_slot[nxt] = ntime_slot[cur];
                    memcpy(hdr80_slot[nxt], hdr80_slot[cur], 80);
                }
                slot_scanned[nxt] = tess_launch_batch_async(eng, nxt, (uint32_t)next_nonce, batch_nonces);
                in_flight[nxt] = true;
                next_nonce += slot_scanned[nxt];

                uint64_t eval_k2 = 0;
                tess_collect_batch(eng, cur, hits, &eval_k2);
                in_flight[cur] = false;
                burst_scan += slot_scanned[cur];
                burst_eval += eval_k2;
                if (st.cur_slot.load() == 1) enqueue_hits_slot(cur, hits);

                cur = nxt;
            }

            for (int s = 0; s < 2; ++s) {
                if (in_flight[s]) {
                    uint64_t eval_k2 = 0;
                    tess_collect_batch(eng, s, hits, &eval_k2);
                    in_flight[s] = false;
                    burst_scan += slot_scanned[s];
                    burst_eval += eval_k2;
                    if (st.cur_slot.load() == 1) enqueue_hits_slot(s, hits);
                }
            }
        }

        if (pearl_paused_now) {
            tess_gpu_sync(eng);
            double burst_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - burst_t0).count();
            pearl_resume();
            {
                std::lock_guard<std::mutex> lk(sub_mu);
                sub_q.clear();
            }
            total_tess_s += burst_s;
            double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count();
            printf("[BURST] h=%u dur=%.2fs (gpu_build=%.2fms) | active_eff=%.1f MH/s | wall_duty=%.1f%% | total A=%llu R=%llu\n",
                   burst_height, burst_s, gpu_build_ms,
                   (burst_s > 0.0) ? ((double)burst_eval / burst_s / 1e6) : 0.0,
                   (wall_s > 0.0) ? (100.0 * total_tess_s / wall_s) : 0.0,
                   (unsigned long long)st.shares_accepted.load(),
                   (unsigned long long)st.shares_rejected.load());
            fflush(stdout);
        }
    }

    pearl_resume();
    pearl_stop_child();
    g_eng_for_abort = nullptr;
    sub_cv.notify_all();
    if (verify_thr.joinable()) verify_thr.join();
    for (auto &t : stratum_thrs) if (t.joinable()) t.join();
#ifdef _WIN32
    WSACleanup();
#else
    SSL_CTX_free(ssl_ctx);
#endif
    tess_destroy(eng);
    return 0;
}
