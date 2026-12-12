// ============================================================================
// NEB v1.1.0 Combined-Ticket Miner & Dual Orchestrator (Seamless 30420 Cutover)
// - Pre-30420:  Single-slot Dual mode (mines Slot 1 TESS, yields Slot 0 to Pearl)
// - Post-30420: Combined Kepler+TESS ticket (spec/combined-ticket.md)
//               GPU-Direct table build (~3-6 ms/slot), Hybrid Sparse-Nonce /
//               L2 LUT / Honest Optimized + Auto-Adaptive strategy selector
// - Optional ASERT Dip-Sniping (--asert-max-diff / --asert-dip-pct)
// - 100% bit-exact CPU reference verification (SilasEigen/neb v1.1.0) pre-submit
// ============================================================================
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <csignal>
#include <cmath>
#include <cerrno>
#include <ctime>
#include <string>
#include <vector>
#include <deque>
#include <array>
#include <memory>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <random>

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

#include "neb_combined_engine.h"
extern "C" {
#include "pow/ref/blake3_min.h"
#include "pow/ref/nebhash2.h"
}

static inline void sleep_ms(int ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

static std::atomic<bool> g_stop{false};
static std::atomic<int>  g_fatal_exit{0};
static std::atomic<bool> g_pearl_paused{false};
static std::atomic<bool> g_in_atexit{false};
enum class PauseMode { AUTO = 0, WORKER, NOPAUSE, API, PGID };
static PauseMode g_pause_mode = PauseMode::AUTO;
static std::string g_pearl_proc_name = "peakminer";
static std::atomic<CombinedEngine*> g_eng_for_abort{nullptr};
static int g_pearl_api_port = 0;
static std::string g_pearl_api_key;
static bool g_pearl_api_logged = false;
static std::string g_switch_csv_path;
static std::mutex g_switch_mtx;
static std::chrono::steady_clock::time_point g_neb_enter_tp{};
static bool g_neb_timer_active = false;
static double g_total_neb_sec = 0.0;
static uint64_t g_switch_count = 0;
static const auto g_session_start_tp = std::chrono::steady_clock::now();

static void log_switch_csv(const char *direction, bool ok, double elapsed_ms,
                           int attempts, int http_code, uint32_t height, double neb_hold_s) {
    if (g_switch_csv_path.empty()) return;
    std::lock_guard<std::mutex> lk(g_switch_mtx);
    FILE *chk = fopen(g_switch_csv_path.c_str(), "rb");
    bool need_hdr = (chk == nullptr);
    if (chk) {
        fseek(chk, 0, SEEK_END);
        need_hdr = (ftell(chk) <= 0);
        fclose(chk);
    }
    FILE *f = fopen(g_switch_csv_path.c_str(), "ab");
    if (!f) return;
    if (need_hdr) {
        fprintf(f, "ts_utc,direction,ok,elapsed_ms,attempts,http_code,height,neb_hold_s\n");
    }
    std::time_t now_t = std::time(nullptr);
    struct tm tmv{};
#ifdef _WIN32
    gmtime_s(&tmv, &now_t);
#else
    gmtime_r(&now_t, &tmv);
#endif
    char tbuf[64];
    snprintf(tbuf, sizeof(tbuf), "%04d-%02d-%02dT%02d:%02d:%02dZ",
             (tmv.tm_year + 1900) % 10000, (tmv.tm_mon + 1) % 100, tmv.tm_mday % 100,
             tmv.tm_hour % 100, tmv.tm_min % 100, tmv.tm_sec % 100);
    fprintf(f, "%s,%s,%d,%.1f,%d,%d,%u,%.2f\n",
            tbuf, direction, ok ? 1 : 0, elapsed_ms, attempts, http_code, height, neb_hold_s);
    fclose(f);
}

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

// ============================================================================
// PeakMiner Pause/Resume Control (identical to v3.0.3 orchestrator)
// ============================================================================
static int parse_http_status(const char *buf, int len) {
    if (!buf || len < 12) return 0;
    const char *sp = (const char *)memchr(buf, ' ', (size_t)len);
    return sp ? atoi(sp + 1) : 0;
}

static bool http_get_local(int port, const char *path, std::string &out_body) {
    out_body.clear();
    if (port <= 0) return false;
#ifdef _WIN32
    SOCKET fd = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (fd == INVALID_SOCKET) return false;
    DWORD to_ms = 1200;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&to_ms, sizeof(to_ms));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, (const char *)&to_ms, sizeof(to_ms));
    auto close_sock = [&]() { closesocket(fd); };
#else
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    struct timeval tv{1, 200000};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    auto close_sock = [&]() { close(fd); };
#endif
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (sockaddr *)&addr, sizeof(addr)) != 0) { close_sock(); return false; }
    std::string req =
        std::string("GET ") + path + " HTTP/1.0\r\n"
        "Host: 127.0.0.1\r\n"
        "Connection: close\r\n\r\n";
    size_t sent = 0;
    while (sent < req.size()) {
        int n = (int)send(fd, req.data() + sent, (int)(req.size() - sent), 0);
        if (n <= 0) { close_sock(); return false; }
        sent += (size_t)n;
    }
    std::string resp;
    char buf[4096];
    while (resp.size() < 65536u) {
        int n = (int)recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, (size_t)n);
    }
    close_sock();
    int code = parse_http_status(resp.data(), (int)resp.size());
    if (code < 200 || code >= 300) return false;
    size_t hdr_end = resp.find("\r\n\r\n");
    if (hdr_end == std::string::npos) return false;
    out_body = resp.substr(hdr_end + 4);
    return !out_body.empty();
}

static bool pearl_api_post(const char *path, const std::string &body, bool retry_429,
                           int *out_attempts = nullptr, int *out_http = nullptr) {
    if (out_attempts) *out_attempts = 0;
    if (out_http) *out_http = 0;
    if (g_pearl_api_port <= 0 || g_pearl_api_key.empty()) return false;
    static const int kBackoffMs[4] = {400, 800, 1200, 1200};
    const int max_attempts = retry_429 ? 5 : 1;
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        if (out_attempts) *out_attempts = attempt + 1;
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
            if (retry_429 && attempt + 1 < max_attempts) { sleep_ms(250); continue; }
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
        bool ok = true;
        while (sent < req.size()) {
            int n = (int)send(fd, req.data() + sent, (int)(req.size() - sent), 0);
            if (n <= 0) { ok = false; break; }
            sent += (size_t)n;
        }
        if (!ok) {
            close_sock();
            if (retry_429 && attempt + 1 < max_attempts) { sleep_ms(250); continue; }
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
        if (out_http) *out_http = code;
        if (code >= 200 && code < 300) {
            if (!g_pearl_api_logged) {
                g_pearl_api_logged = true;
                printf("[ORCH] PeakMiner HTTP API pause/resume active (127.0.0.1:%d)\n", g_pearl_api_port);
                fflush(stdout);
            }
            return true;
        }
        if ((code == 429 || code == 503 || code == 0) && retry_429 && attempt + 1 < max_attempts) {
            sleep_ms(kBackoffMs[std::min(attempt, 3)]);
            continue;
        }
        return false;
    }
    return false;
}

static bool api_pause_pearl(uint32_t block_h) {
    if (g_pearl_paused.load()) return true;
    auto t0 = std::chrono::steady_clock::now();
    int attempts = 0, http_code = 0;
    bool ok = pearl_api_post("/control/pause", "{}", true, &attempts, &http_code);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (ok) {
        g_pearl_paused.store(true);
        g_neb_enter_tp = std::chrono::steady_clock::now();
        g_neb_timer_active = true;
    }
    printf("[SWITCH] PEARL->NEB pause=%s elapsed_ms=%.1f attempts=%d http=%d h=%u\n",
           ok ? "OK" : "FAIL", ms, attempts, http_code, block_h);
    fflush(stdout);
    log_switch_csv("PEARL->NEB", ok, ms, attempts, http_code, block_h, 0.0);
    return ok;
}

static bool api_resume_pearl(uint32_t block_h) {
    if (!g_pearl_paused.load() && !g_in_atexit.load()) return true;
    auto t0 = std::chrono::steady_clock::now();
    int attempts = 0, http_code = 0;
    bool ok = pearl_api_post("/control/resume", "{}", true, &attempts, &http_code);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double neb_hold_s = 0.0;
    if (ok) {
        g_pearl_paused.store(false);
        if (g_neb_timer_active) {
            neb_hold_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_neb_enter_tp).count();
            g_neb_timer_active = false;
            g_total_neb_sec += neb_hold_s;
        }
        ++g_switch_count;
        double sess_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_session_start_tp).count();
        double prl_s = std::max(0.0, sess_s - g_total_neb_sec);
        printf("[SWITCH] NEB->PEARL resume=OK elapsed_ms=%.1f attempts=%d http=%d h=%u neb_hold_s=%.1f total_neb_s=%.1f total_prl_s=%.1f switches=%llu\n",
               ms, attempts, http_code, block_h, neb_hold_s, g_total_neb_sec, prl_s, (unsigned long long)g_switch_count);
    } else {
        // Never clear g_pearl_paused on failure; watchdog & idle loop will retry resume.
        printf("[SWITCH] NEB->PEARL resume=FAIL elapsed_ms=%.1f attempts=%d http=%d h=%u -> keeping paused flag for retry\n",
               ms, attempts, http_code, block_h);
    }
    fflush(stdout);
    log_switch_csv("NEB->PEARL", ok, ms, attempts, http_code, block_h, neb_hold_s);
    return ok;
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
    CombinedEngine *eng = g_eng_for_abort.load();
    if (eng) comb_set_abort(eng, 1u);
    return TRUE;
}
static bool pearl_pause(uint32_t block_h = 0) {
    PauseMode pm = effective_pause_mode();
    if (pm == PauseMode::NOPAUSE) return true;
    if (pm == PauseMode::API) {
        return api_pause_pearl(block_h);
    }
    std::lock_guard<std::mutex> lk(g_pearl_mtx);
    if (!g_pearl_proc || !g_nt_suspend || g_pearl_paused.exchange(true)) return true;
    g_nt_suspend(g_pearl_proc);
    return true;
}
static bool pearl_resume(uint32_t block_h = 0) {
    PauseMode pm = effective_pause_mode();
    if (pm == PauseMode::NOPAUSE) return true;
    if (pm == PauseMode::API) {
        return api_resume_pearl(block_h);
    }
    std::lock_guard<std::mutex> lk(g_pearl_mtx);
    if (!g_pearl_proc || !g_nt_resume || !g_pearl_paused.exchange(false)) return true;
    g_nt_resume(g_pearl_proc);
    return true;
}
static void pearl_stop_child() {
    pearl_resume();
    std::lock_guard<std::mutex> lk(g_pearl_mtx);
    if (g_pearl_job) { TerminateJobObject(g_pearl_job, 0); CloseHandle(g_pearl_job); g_pearl_job = nullptr; }
    if (g_pearl_proc) { TerminateProcess(g_pearl_proc, 0); WaitForSingleObject(g_pearl_proc, 2000); CloseHandle(g_pearl_proc); g_pearl_proc = nullptr; }
    g_pearl_pid = 0;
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
    STARTUPINFOA si{}; si.cb = sizeof(si); PROCESS_INFORMATION pi{};
    std::vector<char> cb(cmd.begin(), cmd.end()); cb.push_back('\0');
    if (!CreateProcessA(nullptr, cb.data(), nullptr, nullptr, FALSE, CREATE_NEW_PROCESS_GROUP, nullptr, nullptr, &si, &pi)) return false;
    if (g_pearl_job) AssignProcessToJobObject(g_pearl_job, pi.hProcess);
    CloseHandle(pi.hThread);
    g_pearl_proc = pi.hProcess; g_pearl_pid = pi.dwProcessId;
    return true;
}
#else
static pid_t g_pearl_pid = -1;
static std::mutex g_worker_mtx;
static std::vector<pid_t> g_paused_worker_pids;
static void on_sig(int) {
    g_stop.store(true);
    CombinedEngine *eng = g_eng_for_abort.load();
    if (eng) comb_set_abort(eng, 1u);
}

struct ProcEntry { pid_t pid = 0; pid_t ppid = 0; std::string comm; };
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
        char *lp = strchr(buf, '('), *rp = strrchr(buf, ')');
        if (!lp || !rp || rp <= lp) continue;
        ProcEntry e; e.pid = pid; e.comm.assign(lp + 1, (size_t)(rp - lp - 1));
        char st_ch = 0; int pp = 0;
        if (sscanf(rp + 1, " %c %d", &st_ch, &pp) >= 2) { e.ppid = (pid_t)pp; out.push_back(std::move(e)); }
    }
    closedir(dir);
    return out;
}

static std::vector<pid_t> linux_find_pearl_workers() {
    auto procs = linux_read_procs();
    std::vector<pid_t> targets;
    pid_t self = getpid();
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
    return targets;
}

static bool pearl_pause(uint32_t block_h = 0) {
    PauseMode pm = effective_pause_mode();
    if (pm == PauseMode::NOPAUSE) return true;
    if (pm == PauseMode::API) {
        return api_pause_pearl(block_h);
    }
    if (pm == PauseMode::WORKER) {
        std::lock_guard<std::mutex> lk(g_worker_mtx);
        if (g_pearl_paused.load()) return true;
        auto pids = linux_find_pearl_workers();
        if (pids.empty()) return true;
        for (pid_t w : pids) kill(w, SIGSTOP);
        g_paused_worker_pids = std::move(pids);
        g_pearl_paused.store(true);
        return true;
    }
    if (g_pearl_pid > 0 && !g_pearl_paused.exchange(true)) kill(-g_pearl_pid, SIGSTOP);
    return true;
}

static bool pearl_resume(uint32_t block_h = 0) {
    PauseMode pm = effective_pause_mode();
    if (pm == PauseMode::NOPAUSE) return true;
    if (pm == PauseMode::API) {
        return api_resume_pearl(block_h);
    }
    if (pm == PauseMode::WORKER) {
        std::lock_guard<std::mutex> lk(g_worker_mtx);
        bool was_paused = g_pearl_paused.exchange(false);
        if (!was_paused && g_paused_worker_pids.empty() && !g_stop.load() && !g_in_atexit.load()) return true;
        std::vector<pid_t> targets = g_paused_worker_pids;
        auto live_pids = linux_find_pearl_workers();
        for (pid_t w : live_pids) {
            if (std::find(targets.begin(), targets.end(), w) == targets.end()) targets.push_back(w);
        }
        for (pid_t w : targets) kill(w, SIGCONT);
        g_paused_worker_pids.clear();
        return true;
    }
    if (g_pearl_pid > 0 && (g_pearl_paused.exchange(false) || g_in_atexit.load())) kill(-g_pearl_pid, SIGCONT);
    return true;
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
    if (pid == 0) { setpgid(0, 0); execl("/bin/bash", "bash", "-c", cmd.c_str(), (char*)nullptr); _exit(127); }
    if (pid > 0) { setpgid(pid, pid); g_pearl_pid = pid; return true; }
    return false;
}
#endif

#ifdef _WIN32
static HANDLE g_ext_job = nullptr;
static HANDLE g_ext_proc = nullptr;
static DWORD  g_ext_pid = 0;
static std::string g_ext_running_cmd;
static std::mutex g_ext_mtx;
static std::string g_ext_log_path;

static bool ext_neb_running_locked() {
    if (!g_ext_proc) return false;
    DWORD code = 0;
    if (GetExitCodeProcess(g_ext_proc, &code) && code == STILL_ACTIVE) return true;
    CloseHandle(g_ext_proc); g_ext_proc = nullptr; g_ext_pid = 0; g_ext_running_cmd.clear();
    return false;
}

static bool ext_neb_running() {
    std::lock_guard<std::mutex> lk(g_ext_mtx);
    return ext_neb_running_locked();
}

static void ext_neb_stop() {
    std::lock_guard<std::mutex> lk(g_ext_mtx);
    bool was = (g_ext_proc != nullptr);
    if (g_ext_job) { TerminateJobObject(g_ext_job, 0); CloseHandle(g_ext_job); g_ext_job = nullptr; }
    if (g_ext_proc) { TerminateProcess(g_ext_proc, 0); WaitForSingleObject(g_ext_proc, 3000); CloseHandle(g_ext_proc); g_ext_proc = nullptr; }
    g_ext_pid = 0;
    g_ext_running_cmd.clear();
    if (was) {
        sleep_ms(300); // Allow CUDA context / VRAM cleanup before resuming PeakMiner
    }
}

static bool ext_neb_start(const std::string &cmd) {
    if (cmd.empty()) return false;
    std::lock_guard<std::mutex> lk(g_ext_mtx);
    if (ext_neb_running_locked()) {
        if (g_ext_running_cmd == cmd) return true;
        if (g_ext_job) { TerminateJobObject(g_ext_job, 0); CloseHandle(g_ext_job); g_ext_job = nullptr; }
        if (g_ext_proc) { TerminateProcess(g_ext_proc, 0); WaitForSingleObject(g_ext_proc, 3000); CloseHandle(g_ext_proc); g_ext_proc = nullptr; }
        g_ext_pid = 0;
        g_ext_running_cmd.clear();
        sleep_ms(300);
    }
    if (!g_ext_job) {
        g_ext_job = CreateJobObjectA(nullptr, nullptr);
        if (g_ext_job) {
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
            jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(g_ext_job, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
        }
    }
    HANDLE hLog = INVALID_HANDLE_VALUE;
    if (!g_ext_log_path.empty()) {
        SECURITY_ATTRIBUTES sa{};
        sa.nLength = sizeof(sa);
        sa.bInheritHandle = TRUE;
        hLog = CreateFileA(g_ext_log_path.c_str(), FILE_APPEND_DATA,
                           FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                           OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    }
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    if (hLog != INVALID_HANDLE_VALUE) {
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdOutput = hLog;
        si.hStdError  = hLog;
        si.hStdInput  = GetStdHandle(STD_INPUT_HANDLE);
    }
    PROCESS_INFORMATION pi{};
    std::vector<char> cb(cmd.begin(), cmd.end()); cb.push_back('\0');
    BOOL ok = CreateProcessA(nullptr, cb.data(), nullptr, nullptr,
                             (hLog != INVALID_HANDLE_VALUE) ? TRUE : FALSE,
                             CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP,
                             nullptr, nullptr, &si, &pi);
    if (hLog != INVALID_HANDLE_VALUE) CloseHandle(hLog);
    if (!ok) {
        fprintf(stderr, "[EXT] CreateProcess failed err=%lu cmd=%s\n", (unsigned long)GetLastError(), cmd.c_str());
        fflush(stderr);
        return false;
    }
    if (g_ext_job) AssignProcessToJobObject(g_ext_job, pi.hProcess);
    CloseHandle(pi.hThread);
    g_ext_proc = pi.hProcess;
    g_ext_pid = pi.dwProcessId;
    g_ext_running_cmd = cmd;
    printf("[EXT] Started external NEB backend pid=%lu\n", (unsigned long)g_ext_pid);
    fflush(stdout);
    return true;
}
#else
static pid_t g_ext_pid = -1;
static std::string g_ext_running_cmd;
static std::mutex g_ext_mtx;
static std::string g_ext_log_path;

static bool ext_neb_running_locked() {
    if (g_ext_pid <= 0) return false;
    int st = 0;
    pid_t r = waitpid(g_ext_pid, &st, WNOHANG);
    if (r == 0) return true;
    g_ext_pid = -1;
    g_ext_running_cmd.clear();
    return false;
}

static bool ext_neb_running() {
    std::lock_guard<std::mutex> lk(g_ext_mtx);
    return ext_neb_running_locked();
}

static void ext_neb_stop() {
    std::lock_guard<std::mutex> lk(g_ext_mtx);
    if (g_ext_pid <= 0) return;
    kill(-g_ext_pid, SIGINT);
    for (int i = 0; i < 20; ++i) {
        int st = 0;
        if (waitpid(g_ext_pid, &st, WNOHANG) > 0) { g_ext_pid = -1; g_ext_running_cmd.clear(); sleep_ms(300); return; }
        sleep_ms(100);
    }
    kill(-g_ext_pid, SIGKILL);
    waitpid(g_ext_pid, nullptr, 0);
    g_ext_pid = -1;
    g_ext_running_cmd.clear();
    sleep_ms(300);
}

static bool ext_neb_start(const std::string &cmd) {
    if (cmd.empty()) return false;
    std::lock_guard<std::mutex> lk(g_ext_mtx);
    if (ext_neb_running_locked()) {
        if (g_ext_running_cmd == cmd) return true;
        kill(-g_ext_pid, SIGINT);
        sleep_ms(500);
        kill(-g_ext_pid, SIGKILL);
        waitpid(g_ext_pid, nullptr, 0);
        g_ext_pid = -1;
        g_ext_running_cmd.clear();
        sleep_ms(300);
    }
    pid_t pid = fork();
    if (pid == 0) {
        setpgid(0, 0);
        if (!g_ext_log_path.empty()) {
            FILE *lf = fopen(g_ext_log_path.c_str(), "ab");
            if (lf) { dup2(fileno(lf), STDOUT_FILENO); dup2(fileno(lf), STDERR_FILENO); fclose(lf); }
        }
        execl("/bin/bash", "bash", "-c", cmd.c_str(), (char*)nullptr);
        _exit(127);
    }
    if (pid > 0) {
        setpgid(pid, pid);
        g_ext_pid = pid;
        g_ext_running_cmd = cmd;
        printf("[EXT] Started external NEB backend pid=%d\n", (int)pid);
        fflush(stdout);
        return true;
    }
    return false;
}
#endif

static void pearl_resume_atexit() {
    g_in_atexit.store(true);
    ext_neb_stop();
    pearl_resume();
}

// ============================================================================
// Portable TLS/TCP Client Socket (Schannel on Windows, OpenSSL on Linux)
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
    bool use_tls = true;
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

    bool connect_sock(void*, const std::string &host, int port, bool tls, bool &tcp_ok) {
        tcp_ok = false;
        last_err = 0;
        use_tls = tls;
        sock = connect_tcp_win(host, port);
        if (sock == INVALID_SOCKET) { last_err = (uint32_t)WSAGetLastError(); return false; }
        tcp_ok = true;
        if (!tls) return true;

        SCHANNEL_CRED sc{};
        sc.dwVersion = SCHANNEL_CRED_VERSION;
        sc.dwFlags = SCH_CRED_NO_DEFAULT_CREDS | SCH_CRED_MANUAL_CRED_VALIDATION | SCH_CRED_IGNORE_NO_REVOCATION_CHECK | SCH_USE_STRONG_CRYPTO;
        TimeStamp ts{};
        SECURITY_STATUS st = AcquireCredentialsHandleA(
            nullptr, (SEC_CHAR*)UNISP_NAME_A, SECPKG_CRED_OUTBOUND,
            nullptr, &sc, nullptr, nullptr, &cred, &ts);
        if (st != SEC_E_OK) {
            last_err = (uint32_t)st;
            close_sock();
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
            close_sock();
            return false;
        }
        has_ctx = true;
        if (out_b.cbBuffer > 0 && out_b.pvBuffer) {
            bool ok = send_raw(sock, (const uint8_t*)out_b.pvBuffer, out_b.cbBuffer);
            FreeContextBuffer(out_b.pvBuffer);
            if (!ok) { last_err = (uint32_t)WSAGetLastError(); close_sock(); return false; }
        }

        enc_buf.clear();
        dec_buf.clear();
        while (st == SEC_I_CONTINUE_NEEDED || st == SEC_E_INCOMPLETE_MESSAGE) {
            if (enc_buf.empty() || st == SEC_E_INCOMPLETE_MESSAGE) {
                char tmp[16384];
                int r = recv(sock, tmp, sizeof(tmp), 0);
                if (r <= 0) { last_err = (uint32_t)WSAGetLastError(); close_sock(); return false; }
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
                    if (!ok) { last_err = (uint32_t)WSAGetLastError(); close_sock(); return false; }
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
                    close_sock();
                    return false;
                }
            } else {
                last_err = (uint32_t)st;
                if (hb_out.pvBuffer) FreeContextBuffer(hb_out.pvBuffer);
                close_sock();
                return false;
            }
        }
        if (st != SEC_E_OK) { last_err = (uint32_t)st; close_sock(); return false; }
        st = QueryContextAttributesA(&ctx, SECPKG_ATTR_STREAM_SIZES, &sizes);
        if (st != SEC_E_OK) {
            last_err = (uint32_t)st;
            close_sock();
            return false;
        }
        return true;
    }

    bool send_all(const uint8_t *data, size_t len) {
        if (sock == INVALID_SOCKET) return false;
        if (!use_tls) return send_raw(sock, data, len);
        if (!has_ctx) return false;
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
        if (sock == INVALID_SOCKET) return -1;
        if (!use_tls) {
            fd_set rfds;
            FD_ZERO(&rfds);
            FD_SET(sock, &rfds);
            struct timeval tv{ timeout_ms / 1000, (timeout_ms % 1000) * 1000 };
            int sr = select(0, &rfds, nullptr, nullptr, &tv);
            if (sr < 0) return -1;
            if (sr == 0) return 0;
            int r = recv(sock, (char*)out, (int)cap, 0);
            return (r <= 0) ? -1 : r;
        }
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
                    // need more encrypted bytes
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
            if (sr == 0) return 0;
            char tmp[16384];
            int r = recv(sock, tmp, sizeof(tmp), 0);
            if (r <= 0) return -1;
            enc_buf.insert(enc_buf.end(), (uint8_t*)tmp, (uint8_t*)tmp + r);
        }
    }

    void close_sock() {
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
#ifdef TCP_KEEPIDLE
        int keepidle = 30;
        setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &keepidle, sizeof(keepidle));
#endif
#ifdef TCP_KEEPINTVL
        int keepintvl = 10;
        setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &keepintvl, sizeof(keepintvl));
#endif
#ifdef TCP_KEEPCNT
        int keepcnt = 3;
        setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &keepcnt, sizeof(keepcnt));
#endif
    }
    return fd;
}

struct TlsSock {
    int fd = -1;
    SSL *ssl = nullptr;
    uint32_t last_err = 0;
    bool use_tls = true;

    bool connect_sock(void *ssl_ctx_ptr, const std::string &host, int port, bool tls, bool &tcp_ok) {
        tcp_ok = false; last_err = 0; use_tls = tls;
        fd = connect_tcp_posix(host, port);
        if (fd < 0) return false;
        tcp_ok = true;
        if (!tls) return true;
        ssl = SSL_new((SSL_CTX*)ssl_ctx_ptr);
        if (!ssl) { close(fd); fd = -1; return false; }
        SSL_set_tlsext_host_name(ssl, host.c_str());
        SSL_set_fd(ssl, fd);
        if (SSL_connect(ssl) <= 0) {
            last_err = (uint32_t)ERR_get_error();
            SSL_free(ssl); ssl = nullptr; close(fd); fd = -1;
            return false;
        }
        return true;
    }

    bool send_all(const uint8_t *data, size_t len) {
        if (fd < 0) return false;
        size_t off = 0;
        int retries = 0;
        while (off < len) {
            int n = 0;
            if (use_tls) {
                ERR_clear_error();
                n = SSL_write(ssl, data + off, (int)(len - off));
                if (n <= 0) {
                    int se = SSL_get_error(ssl, n);
                    if (se == SSL_ERROR_WANT_READ || se == SSL_ERROR_WANT_WRITE) {
                        if (++retries > 32) return false;
                        continue;
                    }
                    if (se == SSL_ERROR_SYSCALL && n < 0 && errno == EINTR) {
                        if (++retries > 32) return false;
                        continue;
                    }
                    return false;
                }
            } else {
                n = (int)send(fd, data + off, len - off, 0);
                if (n <= 0) {
                    if (n < 0 && errno == EINTR) {
                        if (++retries > 32) return false;
                        continue;
                    }
                    return false;
                }
            }
            retries = 0;
            off += (size_t)n;
        }
        return true;
    }

    int read_some(uint8_t *out, size_t cap, int timeout_ms) {
        if (fd < 0) return -1;
        if (!use_tls || SSL_pending(ssl) == 0) {
            struct pollfd pfd{fd, POLLIN, 0};
            int pr = poll(&pfd, 1, timeout_ms);
            if (pr < 0) return (errno == EINTR) ? 0 : -1;
            if (pr == 0) return 0;
            if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) && !(pfd.revents & POLLIN)) {
                return -1;
            }
        }
        if (use_tls) {
            ERR_clear_error();
            int n = SSL_read(ssl, out, (int)cap);
            if (n > 0) return n;
            int se = SSL_get_error(ssl, n);
            if (se == SSL_ERROR_WANT_READ || se == SSL_ERROR_WANT_WRITE) return 0;
            if (se == SSL_ERROR_SYSCALL && n < 0 &&
                (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) return 0;
            return -1;
        } else {
            int n = (int)recv(fd, out, cap, 0);
            if (n > 0) return n;
            if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) return 0;
            return -1;
        }
    }

    void close_sock() {
        if (ssl) { SSL_shutdown(ssl); SSL_free(ssl); ssl = nullptr; }
        if (fd >= 0) { close(fd); fd = -1; }
    }
};
#endif

// ============================================================================
// Hex, Base64, ASERT Bits Decoder & JSON Helpers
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
    for (size_t i = 0; i < n; ++i) { s[2*i] = H[(b[i]>>4)&15]; s[2*i+1] = H[b[i]&15]; }
    return s;
}

static void put_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu); p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

// Exact NEB compact bits -> network difficulty in GH (spec/node.md + neb-block Target::from_bits)
// target = mantissa * 2^shift -> difficulty = 2^256 / target
static double neb_bits_to_diff_gh(uint32_t bits) {
    uint32_t shift = bits >> 24;
    uint32_t mant  = bits & 0x00FFFFFFu;
    if (shift > 232u || mant < 0x00800000u) return 0.0;
    return (ldexp(1.0, 256 - (int)shift) / (double)mant) / 1e9;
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

static bool json_get_bool(const std::string &j, const char *key, bool &out) {
    std::string pat = std::string("\"") + key + "\"";
    size_t pos = j.find(pat);
    if (pos == std::string::npos) return false;
    pos = j.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    pos++;
    while (pos < j.size() && (j[pos] == ' ' || j[pos] == '\t')) pos++;
    if (j.compare(pos, 4, "true") == 0) { out = true; return true; }
    if (j.compare(pos, 5, "false") == 0) { out = false; return true; }
    return false;
}

static size_t json_key_val_pos(const std::string &j, const char *key) {
    std::string pat = std::string("\"") + key + "\"";
    size_t pos = j.find(pat);
    if (pos == std::string::npos) return std::string::npos;
    pos = j.find(':', pos + pat.size());
    if (pos == std::string::npos) return std::string::npos;
    pos++;
    while (pos < j.size() && (j[pos] == ' ' || j[pos] == '\t' || j[pos] == '\r' || j[pos] == '\n')) pos++;
    return (pos < j.size()) ? pos : std::string::npos;
}

static bool json_has_nonnull_error(const std::string &j) {
    size_t vp = json_key_val_pos(j, "error");
    if (vp == std::string::npos) return false;
    return j.compare(vp, 4, "null") != 0;
}

static bool json_get_double(const std::string &j, const char *key, double &out) {
    size_t vp = json_key_val_pos(j, key);
    if (vp == std::string::npos) return false;
    char *endp = nullptr;
    double v = strtod(j.c_str() + vp, &endp);
    if (endp == j.c_str() + vp || !std::isfinite(v)) return false;
    out = v;
    return true;
}

struct SmartDualCfg {
    bool enabled = false;
    double prl_usd_day = 0.0;
    double neb_usd = 0.0;
    double neb_reward = 19.0;
    double neb_fee = 0.03;
    double enter_edge = 1.15;
    double enter_edge_light = 1.08;
    uint32_t light_m0_max = 4600u;
    double exit_edge = 1.00;
    double late_solo_fee = 0.015;
    double late_enter_edge = 1.15;
    double ext_neb_scale = 1.0;
    uint32_t late_from = 41940u;
    uint32_t newest11_ts = 0u;
    uint32_t tip_height = 0u;
};

static bool reload_smart_dual_cfg(const std::string &path, SmartDualCfg &cfg) {
    if (path.empty()) return false;
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return false;
    char buf[65536];
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    if (n == 0) return false;
    buf[n] = '\0';
    std::string j(buf, n);
    if (j.find('{') == std::string::npos || j.find('}') == std::string::npos) return false;
    SmartDualCfg next = cfg;
    bool got_en = json_get_bool(j, "enabled", next.enabled);
    bool got_prl = json_get_double(j, "prl_usd_day", next.prl_usd_day);
    bool got_neb = json_get_double(j, "neb_usd", next.neb_usd);
    json_get_double(j, "neb_reward", next.neb_reward);
    json_get_double(j, "neb_fee", next.neb_fee);
    json_get_double(j, "enter_edge", next.enter_edge);
    json_get_double(j, "enter_edge_light", next.enter_edge_light);
    json_get_double(j, "exit_edge", next.exit_edge);
    json_get_double(j, "late_solo_fee", next.late_solo_fee);
    json_get_double(j, "late_enter_edge", next.late_enter_edge);
    json_get_double(j, "ext_neb_scale", next.ext_neb_scale);
    uint64_t u_late_from = 0, u_newest11 = 0, u_tip_h = 0, u_lm0 = 0;
    if (json_get_u64(j, "light_m0_max", u_lm0) && u_lm0 <= 13404ull) next.light_m0_max = (uint32_t)u_lm0;
    if (json_get_u64(j, "late_from", u_late_from) && u_late_from <= 0xFFFFFFFFull) next.late_from = (uint32_t)u_late_from;
    if (json_get_u64(j, "newest11_ts", u_newest11) && u_newest11 <= 0xFFFFFFFFull) next.newest11_ts = (uint32_t)u_newest11;
    if (json_get_u64(j, "tip_height", u_tip_h) && u_tip_h <= 0xFFFFFFFFull) next.tip_height = (uint32_t)u_tip_h;
    if (!got_en || !got_prl || !got_neb) return false;
    if (next.enter_edge < 0.5 || next.exit_edge < 0.5 || next.neb_reward <= 0.0 || next.neb_fee < 0.0 || next.neb_fee >= 1.0) {
        return false;
    }
    if (next.enter_edge_light < 0.5 || next.enter_edge_light > next.enter_edge) next.enter_edge_light = std::min(next.enter_edge, 1.08);
    if (next.ext_neb_scale < 0.5 || next.ext_neb_scale > 3.0) next.ext_neb_scale = 1.0;
    if (next.late_solo_fee < 0.0 || next.late_solo_fee >= 0.99) next.late_solo_fee = 0.015;
    if (next.late_enter_edge < 0.5) next.late_enter_edge = next.enter_edge;
    if (next.enabled && (next.prl_usd_day <= 0.0 || next.neb_usd <= 0.0)) return false;
    cfg = next;
    return true;
}

struct EffCalib {
    double native_scale[3] = {1.0, 1.0, 1.0};
    double ext_scale[3] = {1.22, 1.45, 1.45};
    bool ext_loaded_from_disk = false;

    static int bucket_of(uint32_t M0, uint32_t light_max = 4600u) {
        if (M0 <= light_max) return 0;
        if (M0 <= 5400u) return 1;
        return 2;
    }

    void init_ext_default(double s) {
        if (ext_loaded_from_disk || s <= 0.5 || s > 3.0) return;
        ext_scale[0] = s;
        ext_scale[1] = std::max(s, 1.45);
        ext_scale[2] = std::max(s, 1.45);
    }

    double factor(bool is_ext, uint32_t M0, uint32_t light_max = 4600u) const {
        int b = bucket_of(M0, light_max);
        return is_ext ? ext_scale[b] : native_scale[b];
    }

    double apply(bool is_ext, uint32_t M0, double raw_eff, uint32_t light_max = 4600u) const {
        return raw_eff * factor(is_ext, M0, light_max);
    }

    void save(const std::string &path) const {
        if (path.empty()) return;
        std::string tmp = path + ".tmp";
        FILE *f = fopen(tmp.c_str(), "wb");
        if (!f) return;
        fprintf(f, "{\"native0\":%.4f,\"native1\":%.4f,\"native2\":%.4f,\"ext0\":%.4f,\"ext1\":%.4f,\"ext2\":%.4f}\n",
                native_scale[0], native_scale[1], native_scale[2], ext_scale[0], ext_scale[1], ext_scale[2]);
        fclose(f);
#ifdef _WIN32
        MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING);
#else
        rename(tmp.c_str(), path.c_str());
#endif
    }

    void load(const std::string &path) {
        if (path.empty()) return;
        FILE *f = fopen(path.c_str(), "rb");
        if (!f) return;
        char buf[4096];
        size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);
        if (n == 0) return;
        buf[n] = '\0';
        std::string j(buf, n);
        double v = 0.0;
        if (json_get_double(j, "native0", v) && v >= 0.70 && v <= 2.20) native_scale[0] = v;
        if (json_get_double(j, "native1", v) && v >= 0.70 && v <= 2.20) native_scale[1] = v;
        if (json_get_double(j, "native2", v) && v >= 0.70 && v <= 2.20) native_scale[2] = v;
        bool got_ext = false;
        if (json_get_double(j, "ext0", v) && v >= 0.70 && v <= 2.20) { ext_scale[0] = v; got_ext = true; }
        if (json_get_double(j, "ext1", v) && v >= 0.70 && v <= 2.20) { ext_scale[1] = v; got_ext = true; }
        if (json_get_double(j, "ext2", v) && v >= 0.70 && v <= 2.20) { ext_scale[2] = v; got_ext = true; }
        if (got_ext) ext_loaded_from_disk = true;
    }

    double update(bool is_ext, uint32_t M0, double raw_eff, double measured_eff,
                  const std::string &path = std::string(), uint32_t light_max = 4600u) {
        int b = bucket_of(M0, light_max);
        double &cur = is_ext ? ext_scale[b] : native_scale[b];
        if (raw_eff <= 10.0 || measured_eff <= 10.0) return cur;
        double ratio = measured_eff / raw_eff;
        if (ratio < 0.70) ratio = 0.70;
        if (ratio > 2.20) ratio = 2.20;
        cur = 0.80 * cur + 0.20 * ratio;
        save(path);
        return cur;
    }
};

static bool ext_neb_read_mhs(int port, double &out_mhs) {
    out_mhs = 0.0;
    if (port <= 0) return false;
    std::string body;
    if (!http_get_local(port, "/summary", body) && !http_get_local(port, "/", body)) {
        return false;
    }
    bool active = true;
    json_get_bool(body, "active", active);
    if (!active) return false;
    double total_khs = 0.0;
    if (json_get_double(body, "total_khs", total_khs) && total_khs > 0.0) {
        out_mhs = total_khs / 1000.0;
        return true;
    }
    size_t hs_pos = body.find("\"hs\"");
    if (hs_pos != std::string::npos) {
        size_t br = body.find('[', hs_pos);
        if (br != std::string::npos) {
            char *ep = nullptr;
            double hs_val = strtod(body.c_str() + br + 1, &ep);
            if (ep != body.c_str() + br + 1 && std::isfinite(hs_val) && hs_val > 0.0) {
                out_mhs = hs_val / 1e6;
                return true;
            }
        }
    }
    return false;
}

static std::string resolve_ext_solo_cmd(const std::string &tmpl, const std::string &host, int port, bool use_tls) {
    if (tmpl.empty()) return std::string();
    std::string url = std::string(use_tls ? "stratum+ssl://" : "stratum+tcp://") + host + ":" + std::to_string(port);
    std::string out = tmpl;
    const std::string placeholder = "{SOLO_URL}";
    size_t pos = 0;
    while ((pos = out.find(placeholder, pos)) != std::string::npos) {
        out.replace(pos, placeholder.size(), url);
        pos += url.size();
    }
    return out;
}

static constexpr uint32_t NEB_LATE_AFTER_S = 900u;
static constexpr uint32_t NEB_LATE_STEP_S  = 120u;
static constexpr uint32_t NEB_LATE_MAX_SHIFT = 5u;

// Exact consensus rule from SilasEigen/neb neb-difficulty/src/lib.rs (v1.2.0, block 41940+)
static uint32_t neb_late_shift(uint32_t height, uint32_t newest11_ts, uint32_t block_time, uint32_t late_from) {
    if (height < late_from || newest11_ts == 0u || block_time <= newest11_ts) return 0u;
    uint32_t late = block_time - newest11_ts;
    if (late < NEB_LATE_AFTER_S) return 0u;
    uint32_t s = 1u + (late - NEB_LATE_AFTER_S) / NEB_LATE_STEP_S;
    return (s > NEB_LATE_MAX_SHIFT) ? NEB_LATE_MAX_SHIFT : s;
}

static double compute_neb_usd_day_fee(double eff_mhs, double net_diff_gh, double neb_reward, double neb_usd, double fee) {
    if (eff_mhs <= 0.0 || net_diff_gh <= 0.0 || neb_usd <= 0.0 || neb_reward <= 0.0) return 0.0;
    double share_of_net = (eff_mhs * 1e6) / (net_diff_gh * 1e9);
    return share_of_net * 86400.0 * neb_reward * neb_usd * std::max(0.0, 1.0 - fee);
}

static double compute_neb_usd_day(double eff_mhs, double net_diff_gh, const SmartDualCfg &cfg) {
    if (!cfg.enabled) return 0.0;
    return compute_neb_usd_day_fee(eff_mhs, net_diff_gh, cfg.neb_reward, cfg.neb_usd, cfg.neb_fee);
}

enum class DualChoice { HOLD_PEARL = 0, MINE_PPS = 1, MINE_LATE_SOLO = 2 };

struct DualEval {
    DualChoice choice = DualChoice::HOLD_PEARL;
    double pps_usd_day = 0.0;
    double solo_usd_day = 0.0;
    uint32_t late_shift = 0u;
    uint32_t block_age_s = 0u;
};

static uint32_t resolve_newest11_ts(uint32_t height, const SmartDualCfg &cfg, uint32_t ring_ts) {
    if (cfg.newest11_ts > 0u && cfg.tip_height > 0u && cfg.tip_height + 1u == height) {
        return cfg.newest11_ts;
    }
    return std::max(cfg.newest11_ts, ring_ts);
}

static DualEval evaluate_dual_decision(
    double eff_mhs,
    uint32_t height,
    uint32_t M0,
    double pps_net_diff_gh,
    bool has_valid_solo_job,
    bool solo_is_combined,
    uint32_t solo_height,
    uint32_t solo_time_start,
    double solo_net_diff_gh,
    uint32_t newest11_ts,
    uint32_t now_unix,
    uint32_t effective_late_from,
    const SmartDualCfg &cfg,
    bool currently_mining_neb,
    bool currently_mining_solo,
    double solo_eff_mhs_override = -1.0)
{
    DualEval ev;
    ev.block_age_s = (newest11_ts > 0u && now_unix > newest11_ts) ? (now_unix - newest11_ts) : 0u;
    if (!cfg.enabled || cfg.prl_usd_day <= 0.0 || cfg.neb_usd <= 0.0) {
        return ev;
    }
    ev.pps_usd_day = compute_neb_usd_day_fee(eff_mhs, pps_net_diff_gh, cfg.neb_reward, cfg.neb_usd, cfg.neb_fee);
    const double eff_solo = (solo_eff_mhs_override > 0.0) ? solo_eff_mhs_override : eff_mhs;
    if (has_valid_solo_job && solo_is_combined && solo_height == height && solo_net_diff_gh > 0.0) {
        ev.late_shift = neb_late_shift(solo_height, newest11_ts, solo_time_start, effective_late_from);
        if (ev.late_shift >= 1u) {
            ev.solo_usd_day = compute_neb_usd_day_fee(
                eff_solo, solo_net_diff_gh, cfg.neb_reward, cfg.neb_usd, cfg.late_solo_fee)
                * (double)(1u << ev.late_shift);
        }
    }
    const double enter_eff = (M0 > 0u && M0 <= cfg.light_m0_max) ? cfg.enter_edge_light : cfg.enter_edge;
    const double thr_pps   = currently_mining_neb ? cfg.exit_edge : enter_eff;
    const double thr_solo  = currently_mining_solo ? cfg.exit_edge : cfg.late_enter_edge;
    if (ev.late_shift >= 1u &&
        ev.solo_usd_day >= cfg.prl_usd_day * thr_solo &&
        ev.solo_usd_day >= ev.pps_usd_day * 1.05) {
        ev.choice = DualChoice::MINE_LATE_SOLO;
        return ev;
    }
    if (pps_net_diff_gh > 0.0 && ev.pps_usd_day >= cfg.prl_usd_day * thr_pps) {
        ev.choice = DualChoice::MINE_PPS;
        return ev;
    }
    return ev;
}

struct SlotMCache {
    struct Entry {
        std::array<uint8_t, 32> wh{};
        uint32_t M = 0;
    };
    std::deque<Entry> entries;
    uint32_t get_or_compute(const CombinedEngine *e, int slot, const uint8_t wh[32], const uint8_t packed[13000]) {
        for (size_t i = 0; i < entries.size(); ++i) {
            if (memcmp(entries[i].wh.data(), wh, 32) == 0) {
                return entries[i].M;
            }
        }
        uint32_t M = comb_count_active_cpu(e, slot, packed);
        Entry ent;
        memcpy(ent.wh.data(), wh, 32);
        ent.M = M;
        entries.push_back(ent);
        if (entries.size() > 16u) entries.pop_front();
        return M;
    }
};

static bool json_get_str_array(const std::string &j, const char *key, std::vector<std::string> &out) {
    out.clear();
    std::string pat = std::string("\"") + key + "\"";
    size_t pos = j.find(pat);
    if (pos == std::string::npos) return false;
    pos = j.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    pos++;
    while (pos < j.size() && (j[pos] == ' ' || j[pos] == '\t')) pos++;
    if (pos >= j.size() || j[pos] != '[') return false;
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

static bool json_get_u64_array(const std::string &j, const char *key, std::vector<uint64_t> &out) {
    out.clear();
    std::string pat = std::string("\"") + key + "\"";
    size_t pos = j.find(pat);
    if (pos == std::string::npos) return false;
    pos = j.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    pos++;
    while (pos < j.size() && (j[pos] == ' ' || j[pos] == '\t')) pos++;
    if (pos >= j.size() || j[pos] != '[') return false;
    size_t end = j.find(']', pos);
    if (end == std::string::npos) return false;
    size_t p = pos + 1;
    while (p < end) {
        while (p < end && (j[p] < '0' || j[p] > '9')) p++;
        if (p >= end) break;
        char *ep = nullptr;
        uint64_t v = strtoull(j.c_str() + p, &ep, 10);
        out.push_back(v);
        p = (size_t)(ep - j.c_str());
    }
    return true;
}

static bool base64_decode(const std::string &in, std::vector<uint8_t> &out) {
    out.clear();
    uint32_t val = 0; int valb = -8;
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
        val = (val << 6) + (uint32_t)d; valb += 6;
        if (valb >= 0) { out.push_back((uint8_t)((val >> valb) & 0xFFu)); valb -= 8; }
    }
    return true;
}

static void diff_to_target_le(double diff, uint8_t out_le[32]) {
    if (!std::isfinite(diff) || !(diff > 1.0)) { memset(out_le, 0xFF, 32); return; }
    if (diff >= ldexp(1.0, 64)) {
        memset(out_le, 0, 32);
        int exp2 = 0;
        double mant = frexp(diff, &exp2);
        if (exp2 >= 256) return;
        double q = 1.0 / mant;
        int shift = 256 - exp2;
        int top_byte = shift / 8;
        int bit_rem  = shift % 8;
        uint64_t top64 = (uint64_t)llround(ldexp(q, 52 + bit_rem));
        for (int k = 0; k < 8; ++k) {
            int idx = top_byte - 7 + k;
            if (idx >= 0 && idx < 32) out_le[idx] = (uint8_t)((top64 >> (8 * k)) & 0xFFu);
        }
        return;
    }
    uint64_t d64 = (uint64_t)llround(diff);
    if (d64 <= 1ULL) { memset(out_le, 0xFF, 32); return; }
#ifdef __SIZEOF_INT128__
    unsigned __int128 d = (unsigned __int128)d64;
    unsigned __int128 rem = 0;
    uint32_t q[8] = {0};
    for (int i = 7; i >= 0; --i) {
        unsigned __int128 cur = (rem << 32) | (unsigned __int128)0xFFFFFFFFu;
        q[i] = (uint32_t)(cur / d);
        rem = cur % d;
    }
    for (int i = 0; i < 8; ++i) put_le32(out_le + i * 4, q[i]);
#else
    memset(out_le, 0, 32);
    uint64_t rem = 0;
    for (int bit = 255; bit >= 0; --bit) {
        bool carry = (rem >> 63) != 0;
        rem = (rem << 1) | 1ULL;
        if (carry || rem >= d64) {
            rem -= d64;
            out_le[bit >> 3] |= (uint8_t)(1u << (bit & 7));
        }
    }
#endif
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
    auto skip_ws = [&]() { while (p < j.size() && (j[p]==' '||j[p]=='\t'||j[p]=='\r'||j[p]=='\n')) p++; };
    while (p < j.size()) {
        skip_ws();
        if (p >= j.size()) return false;
        if (j[p] == ']') return true;
        JsonElem el;
        if (j[p] == '"') {
            el.kind = JsonElem::J_STR; p++;
            size_t e = j.find('"', p); if (e == std::string::npos) return false;
            el.str = j.substr(p, e - p); p = e + 1;
        } else if (j[p] == '[') {
            el.kind = JsonElem::J_ARRAY;
            int depth = 1; size_t start = p + 1; p++; bool in_s = false;
            while (p < j.size() && depth > 0) {
                if (j[p] == '"') in_s = !in_s;
                else if (!in_s) { if (j[p] == '[') depth++; else if (j[p] == ']') depth--; }
                p++;
            }
            if (depth != 0) return false;
            size_t end = p - 1, q = start;
            while (q < end) {
                while (q < end && (j[q]==' '||j[q]==','||j[q]=='\t')) q++;
                if (q >= end) break;
                if (j[q] == '"') {
                    size_t q2 = j.find('"', q + 1);
                    if (q2 == std::string::npos || q2 >= end) break;
                    el.arr.push_back(j.substr(q + 1, q2 - q - 1));
                    q = q2 + 1;
                } else {
                    size_t q2 = q;
                    while (q2 < end && j[q2] != ',' && j[q2] != ' ') q2++;
                    el.arr.push_back(j.substr(q, q2 - q));
                    q = q2;
                }
            }
        } else if (j[p] == 't' || j[p] == 'f') {
            el.kind = JsonElem::J_BOOL; size_t start = p;
            while (p < j.size() && j[p] != ',' && j[p] != ']' && j[p] != ' ') p++;
            el.str = j.substr(start, p - start);
        } else {
            el.kind = JsonElem::J_NUM; size_t start = p;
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
// NEB Job (supports BOTH Pre-30420 Single-Slot and Post-30420 Combined Ticket!)
// ============================================================================
enum class StratumProto { UNKNOWN = 0, INNOVLAB, STRATUM_V1 };

struct NebJob {
    uint64_t gen = 0;
    int conn_idx = 0;
    StratumProto proto = StratumProto::UNKNOWN;
    uint64_t conn_epoch = 0;
    std::vector<uint8_t> ex1;
    uint32_t ex2_size = 12;
    double pool_diff_gh = 0.0;
    double net_diff_gh = 0.0;
    std::string job_id;

    bool is_combined = false;
    int single_slot = -1;
    int comb_slots[2] = {0, 1};
    uint8_t wh_single[32] = {0};
    uint8_t wh_comb[2][32] = {{0}, {0}};

    uint32_t height = 0;
    uint32_t version = 1;
    uint32_t time_start = 0;
    uint32_t time_window = 3600;
    uint32_t bits = 0;
    uint32_t tx_count = 1;
    uint32_t expiry = 0;
    uint8_t parent[32] = {0};
    uint8_t shares_root[32] = {0};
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

    uint8_t leaf_in[36];
    memcpy(leaf_in, "leaf", 4);
    memcpy(leaf_in + 4, cb_hash, 32);
    uint8_t h[32];
    blake3_hash(leaf_in, sizeof(leaf_in), h);

    for (const auto &sib : job.branch) {
        if (sib.size() != 32) continue;
        uint8_t node_in[68];
        memcpy(node_in, "node", 4);
        memcpy(node_in + 4, h, 32);
        memcpy(node_in + 36, sib.data(), 32);
        blake3_hash(node_in, sizeof(node_in), h);
    }

    uint8_t body_in[72];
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
// Multi-Slot Model Cache (stores BOTH Slot 0 and Slot 1 models by weights_hash)
// ============================================================================
struct CachedModel {
    int slot = 0;
    uint8_t wh[32] = {0};
    uint8_t packed[13000] = {0};
};

struct ModelCache {
    std::mutex mu;
    std::deque<CachedModel> items;

    bool put(int slot, const uint8_t wh[32], const uint8_t packed[13000]) {
        std::lock_guard<std::mutex> lk(mu);
        for (const auto &m : items) {
            if (m.slot == slot && memcmp(m.wh, wh, 32) == 0) return false;
        }
        CachedModel cm;
        cm.slot = slot;
        memcpy(cm.wh, wh, 32);
        memcpy(cm.packed, packed, 13000);
        items.push_front(cm);
        if (items.size() > 24) items.pop_back();
        return true;
    }

    bool get(int slot, const uint8_t wh[32], uint8_t packed_out[13000]) {
        std::lock_guard<std::mutex> lk(mu);
        for (const auto &m : items) {
            if (m.slot == slot && memcmp(m.wh, wh, 32) == 0) {
                memcpy(packed_out, m.packed, 13000);
                return true;
            }
        }
        // Fallback: match by weights_hash regardless of slot tag
        for (const auto &m : items) {
            if (memcmp(m.wh, wh, 32) == 0) {
                memcpy(packed_out, m.packed, 13000);
                return true;
            }
        }
        return false;
    }
};

struct PoolConn {
    int idx = 0;
    bool is_late_solo = false;
    std::string wallet_worker;
    StratumProto proto = StratumProto::UNKNOWN;
    std::string host;
    int port = 4370;
    bool use_tls = true;

    std::mutex send_mu;
    TlsSock sock;
    std::atomic<bool> open{false};
    std::atomic<uint64_t> conn_epoch{0};

    std::vector<uint8_t> ex1;
    uint32_t ex2_size = 12;
    uint8_t pool_target_le[32] = {0};
    double pool_diff_gh = 0.0;
    bool has_pool_target = false;
    NebJob latest_solo_job;
    bool has_solo_job = false;
    std::atomic<uint64_t> conn_solo_gen{0};
    std::atomic<bool> conn_solo_valid{false};

    void reset_session() {
        proto = StratumProto::UNKNOWN;
        ex1.clear();
        ex2_size = 12;
        memset(pool_target_le, 0, sizeof(pool_target_le));
        pool_diff_gh = 0.0;
        has_pool_target = false;
        has_solo_job = false;
        conn_solo_valid.store(false);
        conn_solo_gen.fetch_add(1u);
    }
};

struct BlockTimeRing {
    struct Entry {
        uint32_t height = 0;
        uint32_t ts = 0;
    };
    std::vector<Entry> entries;

    void record(uint32_t h, uint32_t ts) {
        if (h == 0u || ts == 0u) return;
        for (const auto &e : entries) {
            if (e.height == h) return; // keep first-seen block timestamp; never slide on job refreshes
        }
        entries.push_back({h, ts});
        if (entries.size() > 11u) {
            auto min_it = std::min_element(entries.begin(), entries.end(),
                [](const Entry &a, const Entry &b) { return a.height < b.height; });
            entries.erase(min_it);
        }
    }

    uint32_t newest11() const {
        uint32_t m = 0u;
        for (const auto &e : entries) {
            if (e.ts > m) m = e.ts;
        }
        return m;
    }
};

struct SharedState {
    std::vector<std::unique_ptr<PoolConn>> conns;
    std::mutex job_mu;
    std::condition_variable job_cv;
    NebJob cur_job;
    NebJob cur_solo_job;
    std::atomic<uint64_t> job_gen{0};
    std::atomic<uint64_t> solo_job_gen{0};
    std::atomic<bool> mine_active{false};
    std::atomic<bool> solo_job_valid{false};
    std::atomic<bool> mining_solo_active{false};
    uint32_t last_seen_height = 0;
    std::atomic<uint32_t> last_seen_height_atomic{0};
    uint8_t last_parent[32] = {0};
    int active_conn = -1;
    int active_solo_conn = -1;
    BlockTimeRing block_times;
    uint32_t late_from_cli = 41940u;
    bool has_late_from_cli = false;

    // ASERT dip-sniping parameters
    double asert_max_diff_gh = 0.0; // 0 = disabled (always mine combined blocks)
    double asert_dip_pct = 0.0;     // 0 = disabled
    double ema_net_diff_gh = 0.0;

    bool has_local_dataset_hash = false;
    uint8_t local_dataset_hash[32] = {0};

    ModelCache models;
    std::atomic<uint64_t> req_id{10};
    std::atomic<uint64_t> shares_submitted{0};
    std::atomic<uint64_t> shares_accepted{0};
    std::atomic<uint64_t> shares_rejected{0};
    std::string wallet_worker;
};

static bool evaluate_asert_gate(SharedState &st, double net_diff_gh, bool is_new_block) {
    if (net_diff_gh > 0.0 && is_new_block) {
        if (st.ema_net_diff_gh <= 0.0) st.ema_net_diff_gh = net_diff_gh;
        else st.ema_net_diff_gh = 0.90 * st.ema_net_diff_gh + 0.10 * net_diff_gh;
    }
    if (st.asert_max_diff_gh <= 0.0 && st.asert_dip_pct <= 0.0) return true;
    if (net_diff_gh <= 0.0) return false;
    if (st.asert_max_diff_gh > 0.0 && net_diff_gh > st.asert_max_diff_gh) return false;
    if (st.asert_dip_pct > 0.0) {
        if (st.ema_net_diff_gh <= 0.0) return false;
        if (net_diff_gh > st.ema_net_diff_gh * (1.0 - st.asert_dip_pct / 100.0)) return false;
    }
    return true;
}

static bool conn_send(PoolConn &c, const std::string &line) {
    std::lock_guard<std::mutex> lk(c.send_mu);
    if (!c.open) return false;
    std::string msg = line + "\n";
    return c.sock.send_all((const uint8_t*)msg.data(), msg.size());
}

static void handle_stratum_line(SharedState &st, PoolConn &c, const std::string &line) {
    if (line.find("\"method\"") == std::string::npos) {
        uint64_t id = 0;
        if (json_get_u64(line, "id", id)) {
            if (id == 1) {
                if (json_has_nonnull_error(line)) {
                    fprintf(stderr, "[STRATUM:%d %s] Subscribe error: %s\n",
                            c.idx, c.host.c_str(), line.c_str());
                    fflush(stderr);
                    return;
                }
                size_t res_pos = json_key_val_pos(line, "result");
                if (res_pos == std::string::npos || line[res_pos] == 'n' || line[res_pos] == 'f') {
                    fprintf(stderr, "[STRATUM:%d %s] Subscribe failed: %s\n",
                            c.idx, c.host.c_str(), line.c_str());
                    fflush(stderr);
                    return;
                }
                std::string ex1_hex; uint64_t ex2_sz = 0;
                if (line[res_pos] == '{' && json_get_str(line, "extranonce1", ex1_hex)) {
                    bool has_ex2_sz = json_get_u64(line, "extranonce2_size", ex2_sz);
                    if (!has_ex2_sz || ex2_sz < 4 || ex2_sz > 28) {
                        fprintf(stderr, "[STRATUM:%d %s] ERROR: invalid extranonce2_size=%llu (expected 4..28)\n",
                                c.idx, c.host.c_str(), (unsigned long long)ex2_sz);
                        fflush(stderr);
                        return;
                    }
                    std::vector<uint8_t> ex1_bytes(ex1_hex.size() / 2);
                    if (ex1_hex.empty() || (ex1_hex.size() & 1u) != 0 ||
                        !hex_to_bytes(ex1_hex, ex1_bytes.data(), ex1_bytes.size())) {
                        fprintf(stderr, "[STRATUM:%d %s] ERROR: invalid extranonce1 hex '%s'\n",
                                c.idx, c.host.c_str(), ex1_hex.c_str());
                        fflush(stderr);
                        return;
                    }
                    std::string pool_ds_hex;
                    if (st.has_local_dataset_hash && json_get_str(line, "dataset_hash", pool_ds_hex) && !pool_ds_hex.empty()) {
                        uint8_t pool_ds[32];
                        if (!hex_to_bytes(pool_ds_hex, pool_ds, 32) || memcmp(pool_ds, st.local_dataset_hash, 32) != 0) {
                            fprintf(stderr,
                                    "[FATAL:%d %s] dataset_hash mismatch! pool=%s local=%s (spec/pool.md §4: stopping miner)\n",
                                    c.idx, c.host.c_str(), pool_ds_hex.c_str(),
                                    bytes_to_hex(st.local_dataset_hash, 32).c_str());
                            fflush(stderr);
                            st.mine_active.store(false);
                            CombinedEngine *eng_ab = g_eng_for_abort.load();
                            if (eng_ab) comb_set_abort(eng_ab, 1u);
                            g_fatal_exit.store(2);
                            g_stop.store(true);
                            st.job_cv.notify_all();
                            return;
                        }
                    }
                    std::string chain_id_hex;
                    json_get_str(line, "chain_id", chain_id_hex);
                    std::lock_guard<std::mutex> lk(st.job_mu);
                    c.proto = StratumProto::INNOVLAB;
                    c.ex1 = std::move(ex1_bytes);
                    c.ex2_size = (uint32_t)ex2_sz;
                    printf("[STRATUM:%d %s] Subscribed (neb-pool/1): ex1=%s ex2_size=%u dataset_hash=OK%s%s\n",
                           c.idx, c.host.c_str(), ex1_hex.c_str(), c.ex2_size,
                           chain_id_hex.empty() ? "" : " chain=",
                           chain_id_hex.empty() ? "" : chain_id_hex.substr(0, 12).c_str());
                    fflush(stdout);
                } else if (line[res_pos] == '[') {
                    std::vector<JsonElem> res;
                    if (json_parse_top_array(line, res_pos, res) && res.size() >= 3 && res[1].kind == JsonElem::J_STR) {
                        ex1_hex = res[1].str;
                        ex2_sz = strtoull(res[2].str.c_str(), nullptr, 10);
                        if (ex2_sz < 4 || ex2_sz > 28) {
                            fprintf(stderr, "[STRATUM:%d %s] ERROR: invalid StratumV1 extranonce2_size=%llu (expected 4..28)\n",
                                    c.idx, c.host.c_str(), (unsigned long long)ex2_sz);
                            fflush(stderr);
                            return;
                        }
                        std::vector<uint8_t> ex1_bytes(ex1_hex.size() / 2);
                        if (ex1_hex.empty() || (ex1_hex.size() & 1u) != 0 ||
                            !hex_to_bytes(ex1_hex, ex1_bytes.data(), ex1_bytes.size())) {
                            fprintf(stderr, "[STRATUM:%d %s] ERROR: invalid StratumV1 extranonce1 hex '%s'\n",
                                    c.idx, c.host.c_str(), ex1_hex.c_str());
                            fflush(stderr);
                            return;
                        }
                        std::lock_guard<std::mutex> lk(st.job_mu);
                        c.proto = StratumProto::STRATUM_V1;
                        c.ex1 = std::move(ex1_bytes);
                        c.ex2_size = (uint32_t)ex2_sz;
                        printf("[STRATUM:%d %s] Subscribed (StratumV1): ex1=%s ex2_size=%u\n",
                               c.idx, c.host.c_str(), ex1_hex.c_str(), c.ex2_size);
                        fflush(stdout);
                    } else {
                        fprintf(stderr, "[STRATUM:%d %s] Subscribe parse error: %s\n",
                                c.idx, c.host.c_str(), line.c_str());
                        fflush(stderr);
                    }
                } else {
                    fprintf(stderr, "[STRATUM:%d %s] Unrecognized subscribe reply: %s\n",
                            c.idx, c.host.c_str(), line.c_str());
                    fflush(stderr);
                }
            } else if (id == 2) {
                size_t res_pos = json_key_val_pos(line, "result");
                bool auth_ok = !json_has_nonnull_error(line) &&
                               res_pos != std::string::npos &&
                               line.compare(res_pos, 4, "true") == 0;
                if (!auth_ok) {
                    fprintf(stderr, "[STRATUM:%d %s] Authorization failed: %s\n",
                            c.idx, c.host.c_str(), line.c_str());
                    fflush(stderr);
                } else {
                    printf("[STRATUM:%d %s] Authorize OK: %s\n", c.idx, c.host.c_str(), line.c_str());
                    fflush(stdout);
                }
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
                bool nonzero = false;
                for (int b = 0; b < 32; ++b) {
                    if (tgt[b] != 0) { nonzero = true; break; }
                }
                if (!nonzero) {
                    fprintf(stderr, "[STRATUM:%d %s] Rejecting all-zero set_target\n", c.idx, c.host.c_str());
                    fflush(stderr);
                    return;
                }
                double tv = 0.0;
                for (int b = 31; b >= 0; --b) tv = tv * 256.0 + (double)tgt[b];
                double dgh = (tv > 0.0) ? (ldexp(1.0, 256) / tv / 1e9) : 0.0;
                // Per spec/pool.md §4: set_target applies to subsequent jobs only (never loosen active job in-place)
                std::lock_guard<std::mutex> lk(st.job_mu);
                memcpy(c.pool_target_le, tgt, 32);
                c.has_pool_target = true;
                c.pool_diff_gh = dgh;
                printf("[STRATUM:%d %s] set_target diff=%.4fG (applies to next job)\n",
                       c.idx, c.host.c_str(), dgh);
                fflush(stdout);
            }
        }
    } else if (method == "mining.set_difficulty") {
        size_t p = line.find("\"params\"");
        size_t br = (p != std::string::npos) ? line.find('[', p) : std::string::npos;
        std::vector<JsonElem> params;
        if (br != std::string::npos && json_parse_top_array(line, br, params) && !params.empty()) {
            double diff = strtod(params[0].str.c_str(), nullptr);
            if (std::isfinite(diff) && diff > 0.0) {
                uint8_t tgt[32];
                diff_to_target_le(diff, tgt);
                bool nonzero = false;
                for (int b = 0; b < 32; ++b) {
                    if (tgt[b] != 0) { nonzero = true; break; }
                }
                if (!nonzero) {
                    fprintf(stderr, "[STRATUM:%d %s] Rejecting set_difficulty yielding zero target (diff=%.4g)\n",
                            c.idx, c.host.c_str(), diff);
                    fflush(stderr);
                    return;
                }
                double dgh = diff / 1e9;
                // Per spec/pool.md §4: set_difficulty applies to subsequent jobs only
                std::lock_guard<std::mutex> lk(st.job_mu);
                memcpy(c.pool_target_le, tgt, 32);
                c.has_pool_target = true;
                c.pool_diff_gh = dgh;
                printf("[STRATUM:%d %s] set_difficulty diff=%.4fG (applies to next job)\n",
                       c.idx, c.host.c_str(), dgh);
                fflush(stdout);
            }
        }
    } else if (method == "mining.set_model") {
        // Cache BOTH Slot 0 and Slot 1 models after verifying weights_hash per spec/pool.md §4!
        size_t p = line.find("\"params\"");
        if (p == std::string::npos) return;
        p = line.find('[', p);
        if (p == std::string::npos) return;
        size_t q_start = p + 1;
        while (q_start < line.size() && (line[q_start] == ' ' || line[q_start] == '\t')) q_start++;
        if (q_start >= line.size()) return;

        int slot = -1;
        uint8_t wh[32], packed[13000];
        std::string wh_hex;
        if (line[q_start] == '"') {
            std::vector<JsonElem> params;
            if (!json_parse_top_array(line, p, params) || params.size() < 3) return;
            slot = atoi(params[1].str.c_str());
            if (slot != 0 && slot != 1) return;
            wh_hex = params[0].str;
            std::vector<uint8_t> raw;
            if (!hex_to_bytes(wh_hex, wh, 32) || !base64_decode(params[2].str, raw) || raw.size() != 13000) return;
            memcpy(packed, raw.data(), 13000);
        } else {
            slot = atoi(line.c_str() + q_start);
            if (slot != 0 && slot != 1) return;
            size_t q1 = line.find('"', q_start);
            size_t q2 = (q1 != std::string::npos) ? line.find('"', q1 + 1) : std::string::npos;
            size_t q3 = (q2 != std::string::npos) ? line.find('"', q2 + 1) : std::string::npos;
            size_t q4 = (q3 != std::string::npos) ? line.find('"', q3 + 1) : std::string::npos;
            if (q4 == std::string::npos) return;
            wh_hex = line.substr(q1 + 1, q2 - q1 - 1);
            std::string w_hex = line.substr(q3 + 1, q4 - q3 - 1);
            if (!hex_to_bytes(wh_hex, wh, 32) || !hex_to_bytes(w_hex, packed, 13000)) return;
        }
        auto mod = std::make_unique<neb2_model>();
        memset(mod.get(), 0, sizeof(neb2_model));
        mod->arch = NEB2_KEP1;
        for (int j = 0; j < 13000; ++j) {
            uint8_t b = packed[j];
            mod->w[2 * j]     = (int8_t)(((b & 15) ^ 8) - 8);
            mod->w[2 * j + 1] = (int8_t)((((b >> 4) & 15) ^ 8) - 8);
        }
        uint8_t calc_wh[32], calc_rh[32];
        memset(calc_wh, (uint8_t)(~wh[0]), 32);
        neb2_model_hashes(mod.get(), calc_wh, calc_rh);
        if (memcmp(calc_wh, wh, 32) != 0) {
            fprintf(stderr,
                    "[STRATUM:%d %s] REJECT corrupt set_model slot=%d: announced wh=%s... computed wh=%s...\n",
                    c.idx, c.host.c_str(), slot,
                    wh_hex.substr(0, 16).c_str(),
                    bytes_to_hex(calc_wh, 8).c_str());
            fflush(stderr);
            return;
        }
        if (st.models.put(slot, wh, packed)) {
            printf("[STRATUM:%d %s] Cached VERIFIED Slot %d model wh=%s...\n",
                   c.idx, c.host.c_str(), slot, wh_hex.substr(0, 16).c_str());
            fflush(stdout);
            st.job_cv.notify_all();
        }
    } else if (method == "mining.notify") {
        uint64_t slot_u = 0, height = 0, ver = 1, tstart = 0, twind = 3600, bits = 0, txcnt = 1, exp = 0;
        std::string jid, parent_h, shroot_h, wh_h, cb_pre_h, cb_suf_h, shtgt_h;
        std::vector<std::string> branch_h;
        bool is_combined = false;
        bool clean_jobs = false;
        std::vector<uint64_t> comb_slots;
        std::vector<std::string> comb_whs;

        size_t p = line.find("\"params\"");
        size_t br = (p != std::string::npos) ? line.find('[', p) : std::string::npos;
        size_t first = (br != std::string::npos) ? br + 1 : std::string::npos;
        while (first != std::string::npos && first < line.size() && (line[first] == ' ' || line[first] == '\t')) first++;
        if (first == std::string::npos || first >= line.size()) return;

        bool unsupported_job = false;
        std::string unsupported_reason;

        if (line[first] == '{') {
            if (!json_get_str(line, "job_id", jid)) return;
            // Detect v1.1.0 Combined Ticket (spec/combined-ticket.md section 6):
            // "slots": [0, 1], "weights_hashes": ["...", "..."]
            bool has_slots_arr = json_get_u64_array(line, "slots", comb_slots);
            bool has_whs_arr   = json_get_str_array(line, "weights_hashes", comb_whs);
            if (has_slots_arr || has_whs_arr) {
                is_combined = true;
                if (!has_slots_arr || !has_whs_arr || comb_slots.size() != 2 || comb_whs.size() != 2) {
                    unsupported_job = true;
                    unsupported_reason = "unsupported combined slot count";
                } else if (comb_slots[0] != 0 || comb_slots[1] != 1) {
                    unsupported_job = true;
                    unsupported_reason = "unsupported combined dataset indices [" +
                        std::to_string(comb_slots[0]) + "," + std::to_string(comb_slots[1]) + "]";
                }
            } else if (!json_get_u64(line, "slot", slot_u) || !json_get_str(line, "weights_hash", wh_h)) {
                unsupported_job = true;
                unsupported_reason = "missing slot/weights_hash";
            }
            json_get_u64(line, "height", height);
            json_get_u64(line, "version", ver);
            json_get_u64(line, "time_start", tstart);
            json_get_u64(line, "time_window", twind);
            json_get_u64(line, "bits", bits);
            json_get_u64(line, "tx_count", txcnt);
            json_get_u64(line, "expiry", exp);
            if (!json_get_bool(line, "clean", clean_jobs)) {
                json_get_bool(line, "clean_jobs", clean_jobs);
            }
            json_get_str(line, "parent", parent_h);
            json_get_str(line, "shares_root", shroot_h);
            json_get_str(line, "coinbase_prefix", cb_pre_h);
            json_get_str(line, "coinbase_suffix", cb_suf_h);
            json_get_str(line, "share_target", shtgt_h);
            json_get_str_array(line, "branch", branch_h);
        } else {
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
            clean_jobs = (arr[8].kind == JsonElem::J_BOOL && arr[8].str == "true");
            height   = strtoull(arr[9].str.c_str(), nullptr, 10);
            if (arr[10].kind == JsonElem::J_ARRAY || arr[11].kind == JsonElem::J_ARRAY) {
                is_combined = true;
                if (arr[10].kind == JsonElem::J_ARRAY && arr[11].kind == JsonElem::J_ARRAY &&
                    arr[10].arr.size() == 2 && arr[11].arr.size() == 2) {
                    comb_whs = arr[10].arr;
                    comb_slots = {strtoull(arr[11].arr[0].c_str(), nullptr, 10),
                                  strtoull(arr[11].arr[1].c_str(), nullptr, 10)};
                    if (comb_slots[0] != 0 || comb_slots[1] != 1) {
                        unsupported_job = true;
                        unsupported_reason = "unsupported combined dataset indices";
                    }
                } else {
                    unsupported_job = true;
                    unsupported_reason = "unsupported combined slot count";
                }
            } else {
                wh_h   = arr[10].str;
                slot_u = strtoull(arr[11].str.c_str(), nullptr, 10);
            }
            txcnt    = strtoull(arr[12].str.c_str(), nullptr, 16);
            shroot_h = arr[13].str;
            uint64_t raw_exp = strtoull(arr[14].str.c_str(), nullptr, 16);
            twind    = (raw_exp > tstart) ? (raw_exp - tstart) : 60ull;
            if (raw_exp > 0) {
                exp = raw_exp + 5ull; // +5s clock-skew grace vs 30s HeroMiners refresh
                if (tstart > 0 && exp > tstart + 300ull) exp = tstart + 300ull;
            }
        }

        uint32_t h32 = (uint32_t)height;
        uint8_t par[32] = {0};
        hex_to_bytes(parent_h, par, 32);
        double net_diff_gh = neb_bits_to_diff_gh((uint32_t)bits);

        std::lock_guard<std::mutex> lk(st.job_mu);
        if (c.ex1.empty()) return;

        const bool parent_changed = (memcmp(par, st.last_parent, 32) != 0);
        const bool is_reorg_drop  = (h32 < st.last_seen_height) && clean_jobs && parent_changed
                                 && (c.idx == st.active_conn || st.active_conn < 0);
        const bool is_new_block   = (h32 > st.last_seen_height)
                                 || (h32 == st.last_seen_height && parent_changed)
                                 || is_reorg_drop;
        const bool solo_ctx = c.is_late_solo;
        if (!solo_ctx && !is_new_block && c.idx != st.active_conn && st.active_conn >= 0) return;

        // Per spec/pool.md §6 rule 4 & spec/combined-ticket.md §6 rule 2:
        // Never mine unsupported datasets/slots or already-expired jobs; yield active GPU immediately!
        uint64_t now_unix = (uint64_t)std::time(nullptr);
        if (tstart > now_unix + 110ull) {
            fprintf(stderr,
                    "[WARN:%d%s %s] h=%u job=%s time_start=%llu is >110s ahead of local clock (%llu)!\n",
                    c.idx, solo_ctx ? " SOLO" : "", c.host.c_str(), h32, jid.c_str(),
                    (unsigned long long)tstart, (unsigned long long)now_unix);
            fflush(stderr);
        }
        bool job_expired = (exp > 0 && now_unix >= exp);
        if (unsupported_job || job_expired) {
            if (solo_ctx) {
                c.has_solo_job = false;
                c.conn_solo_valid.store(false);
                c.conn_solo_gen++;
                st.solo_job_gen++;
                if (st.active_solo_conn == c.idx || st.active_solo_conn < 0) {
                    st.solo_job_valid.store(false);
                    if (st.mining_solo_active.load()) {
                        CombinedEngine *eng_ab = g_eng_for_abort.load();
                        if (eng_ab) comb_set_abort(eng_ab, 1u);
                    }
                }
                st.job_cv.notify_all();
            } else if (is_new_block || c.idx == st.active_conn || st.active_conn < 0) {
                st.mine_active.store(false);
                st.job_gen++;
                if (!st.mining_solo_active.load()) {
                    CombinedEngine *eng_ab = g_eng_for_abort.load();
                    if (eng_ab) comb_set_abort(eng_ab, 1u);
                }
                st.job_cv.notify_all();
                if (job_expired) {
                    if (st.active_conn == c.idx) st.active_conn = -1;
                } else if (is_new_block || st.active_conn < 0) {
                    st.last_seen_height = h32;
                    st.last_seen_height_atomic.store(h32);
                    memcpy(st.last_parent, par, 32);
                    st.active_conn = c.idx;
                }
            }
            fprintf(stderr, "[JOB:%d%s %s] SKIP h=%u job=%s (%s) -> yielding%s\n",
                    c.idx, solo_ctx ? " SOLO" : "", c.host.c_str(), h32, jid.c_str(),
                    unsupported_job ? unsupported_reason.c_str() : "job already expired",
                    solo_ctx ? " solo slot" : " GPU");
            fflush(stderr);
            return;
        }

        NebJob jb;
        jb.conn_idx = c.idx;
        jb.proto = c.proto;
        jb.conn_epoch = c.conn_epoch.load();
        jb.ex1 = c.ex1;
        jb.ex2_size = c.ex2_size;
        jb.job_id = jid;
        jb.is_combined = is_combined;
        jb.single_slot = is_combined ? -1 : (int)slot_u;
        jb.height = h32;
        jb.version = (uint32_t)ver;
        jb.time_start = (uint32_t)tstart;
        jb.time_window = (uint32_t)twind;
        jb.bits = (uint32_t)bits;
        jb.net_diff_gh = net_diff_gh;
        jb.tx_count = (uint32_t)txcnt;
        jb.expiry = (uint32_t)exp;
        memcpy(jb.parent, par, 32);
        hex_to_bytes(shroot_h, jb.shares_root, 32);
        jb.cb_prefix = hex_to_vec(cb_pre_h);
        jb.cb_suffix = hex_to_vec(cb_suf_h);
        for (const auto &bh : branch_h) jb.branch.push_back(hex_to_vec(bh));
        if (c.has_pool_target) memcpy(jb.target_le, c.pool_target_le, 32);
        else hex_to_bytes(shtgt_h, jb.target_le, 32);
        bool target_nonzero = false;
        for (int b = 0; b < 32; ++b) {
            if (jb.target_le[b] != 0) { target_nonzero = true; break; }
        }
        if (!target_nonzero) {
            fprintf(stderr, "[JOB:%d %s] SKIP h=%u job=%s (zero share target)\n",
                    c.idx, c.host.c_str(), h32, jid.c_str());
            fflush(stderr);
            return;
        }
        jb.pool_diff_gh = c.has_pool_target ? c.pool_diff_gh : 0.0;

        if (is_combined) {
            jb.comb_slots[0] = (int)comb_slots[0];
            jb.comb_slots[1] = (int)comb_slots[1];
            if (!hex_to_bytes(comb_whs[0], jb.wh_comb[0], 32) ||
                !hex_to_bytes(comb_whs[1], jb.wh_comb[1], 32)) return;
            if (h32 >= 30420u) {
                uint8_t tag_in[10 + 64];
                memcpy(tag_in, "neb-models", 10);
                memcpy(tag_in + 10, jb.wh_comb[0], 32);
                memcpy(tag_in + 42, jb.wh_comb[1], 32);
                uint8_t needle[36];
                put_le32(needle, h32);
                blake3_hash(tag_in, sizeof(tag_in), needle + 4);
                bool found_commit = false;
                if (jb.cb_prefix.size() >= sizeof(needle)) {
                    for (size_t off = 0; off + sizeof(needle) <= jb.cb_prefix.size(); ++off) {
                        if (memcmp(jb.cb_prefix.data() + off, needle, sizeof(needle)) == 0) {
                            found_commit = true;
                            break;
                        }
                    }
                }
                if (!found_commit) {
                    fprintf(stderr,
                            "[WARN:%d %s] h=%u job=%s cb_prefix lacks LE32(h)||BLAKE3(\"neb-models\"||wh0||wh1) commitment (§11)!\n",
                            c.idx, c.host.c_str(), h32, jid.c_str());
                    fflush(stderr);
                }
            }
        } else {
            if (!hex_to_bytes(wh_h, jb.wh_single, 32)) return;
        }

        uint32_t recorded_ts = (uint32_t)std::min<uint64_t>(now_unix, (tstart > 0ull) ? tstart : now_unix);
        if (c.is_late_solo) {
            if (h32 > 1u && h32 > st.last_seen_height) {
                st.block_times.record(h32 - 1u, recorded_ts);
            }
            jb.gen = ++c.conn_solo_gen;
            c.latest_solo_job = jb;
            c.has_solo_job = true;
            c.conn_solo_valid.store(true);
            st.cur_solo_job = std::move(jb);
            st.solo_job_gen++;
            st.solo_job_valid.store(true);
            st.active_solo_conn = c.idx;
            if (st.mining_solo_active.load()) {
                CombinedEngine *eng_ab = g_eng_for_abort.load();
                if (eng_ab) comb_set_abort(eng_ab, 1u);
            }
            st.job_cv.notify_all();
            printf("[JOB:%d SOLO %s] %s h=%u job=%s | tstart=%u exp=%u | net_diff=%.2fG | pool_diff=%.4fG\n",
                   c.idx, c.host.c_str(), is_combined ? "COMBINED" : "PRE-FORK",
                   h32, jid.c_str(), (uint32_t)tstart, (uint32_t)exp, net_diff_gh, c.pool_diff_gh);
            fflush(stdout);
            return;
        }

        if (is_new_block && h32 > 1u) {
            st.block_times.record(h32 - 1u, recorded_ts);
        }
        bool should_mine = false;
        if (is_combined) {
            should_mine = evaluate_asert_gate(st, net_diff_gh, is_new_block);
        } else {
            should_mine = (jb.single_slot == 1);
        }

        jb.gen = ++st.job_gen;
        st.cur_job = std::move(jb);
        st.mine_active.store(should_mine);
        if (is_new_block || st.active_conn < 0) {
            st.last_seen_height = h32;
            st.last_seen_height_atomic.store(h32);
            memcpy(st.last_parent, par, 32);
            st.active_conn = c.idx;
        }
        CombinedEngine *eng_ab = g_eng_for_abort.load();
        if (eng_ab && (!st.mining_solo_active.load() || is_new_block)) {
            comb_set_abort(eng_ab, 1u);
        }
        st.job_cv.notify_all();

        if (is_combined) {
            printf("[JOB:%d %s] COMBINED h=%u%s job=%s | net_diff=%.2fG (EMA=%.2fG, ~%.1f MH/s) | pool_diff=%.4fG | %s\n",
                   c.idx, c.host.c_str(), h32, is_reorg_drop ? " (REORG)" : "", jid.c_str(),
                   net_diff_gh, st.ema_net_diff_gh,
                   (net_diff_gh * 1e3) / 60.0, c.pool_diff_gh,
                   should_mine ? "MINING" : "ASERT-YIELD (Pearl)");
        } else {
            printf("[JOB:%d %s] PRE-FORK slot=%d h=%u%s job=%s | net_diff=%.2fG | %s\n",
                   c.idx, c.host.c_str(), (int)slot_u, h32, is_reorg_drop ? " (REORG)" : "",
                   jid.c_str(), net_diff_gh,
                   should_mine ? "MINING TESS" : "YIELD (Pearl)");
        }
        fflush(stdout);
    }
}

// ============================================================================
// Built-in Live Model Benchmark & Parity Suite (--bench <live_models.json>)
// ============================================================================
static int run_combined_bench(const char *dataset_path, const char *models_json_path, int gpu_id) {
    FILE *f = fopen(models_json_path, "rb");
    if (!f) { perror(models_json_path); return 1; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::string js(sz, '\0');
    if ((long)fread(js.data(), 1, sz, f) != sz) { fclose(f); return 1; }
    fclose(f);

    uint8_t wh[2][32], packed[2][13000];
    const char *keys[2] = {"\"slot0\"", "\"slot1\""};
    for (int s = 0; s < 2; ++s) {
        size_t pos = js.find(keys[s]);
        if (pos == std::string::npos) { fprintf(stderr, "Missing %s in %s\n", keys[s], models_json_path); return 1; }
        std::string sub = js.substr(pos);
        std::string wh_hex, w_hex;
        if (!json_get_str(sub, "weights_hash", wh_hex) || !json_get_str(sub, "weights_hex", w_hex)) return 1;
        if (!hex_to_bytes(wh_hex, wh[s], 32) || !hex_to_bytes(w_hex, packed[s], 13000)) return 1;
    }

    CombinedEngine *eng = comb_create(dataset_path, gpu_id);
    if (!eng) return 1;

    uint32_t M0 = 0, M1 = 0;
    double b0_ms = comb_build_slot_gpu(eng, 0, packed[0], wh[0], false, &M0);
    double b1_ms = comb_build_slot_gpu(eng, 1, packed[1], wh[1], false, &M1);
    double p1_ms = comb_build_slot_gpu(eng, 1, packed[1], wh[1], true,  &M1);
    printf("[BUILD] GPU-Direct Slot0 (N=%u M=%u): %.2f ms | Slot1 (N=%u M=%u): %.2f ms (+D_PAIR1 %.2f ms)\n",
           comb_slot_N(eng, 0), M0, b0_ms, comb_slot_N(eng, 1), M1, b1_ms, p1_ms);

    // 1) Bit-exact gradient table parity across ALL N0 + N1 samples
    if (!comb_verify_slot_grad_parity(eng, 0, packed[0])) { comb_destroy(eng); return 2; }
    if (!comb_verify_slot_grad_parity(eng, 1, packed[1])) { comb_destroy(eng); return 2; }

    // 2) Bit-exact combined-ticket parity on EVERY strategy
    uint8_t hdr[80];
    for (int i = 0; i < 80; ++i) hdr[i] = (uint8_t)(i * 37 + 11);
    const CombinedStrategy strats[13] = {
        COMB_HONEST, COMB_HYBRID_K4_K1, COMB_HYBRID_K4_K2, COMB_CROSS_L, COMB_HYBRID_K2_K4, COMB_HYBRID_K3_K2, COMB_LUT_K1_K1, COMB_LUT_K2_K2, COMB_LUT_K2_K3, COMB_HYBRID_K3_K3, COMB_HYBRID_K4_K3, COMB_CROSS_43, COMB_IE3_M0_LUT3
    };
    const uint32_t p_counts[13] = { 2048u, 16384u, 16384u, 16384u, 16384u, 16384u, 65536u, 32768u, 32768u, 32768u, 16384u, 16384u, 32768u };
    for (int i = 0; i < 13; ++i) {
        if (strats[i] == COMB_CROSS_L) {
            double p0_ms = comb_build_slot_gpu(eng, 0, packed[0], wh[0], true, &M0);
            printf("[BUILD] Optional Slot0 D_PAIR0 (M0=%u): %.2f ms\n", M0, p0_ms);
        }
        if (!comb_verify_strategy_parity(eng, strats[i], hdr, 100000u * (uint32_t)(i + 1), p_counts[i], nullptr, nullptr)) {
            comb_destroy(eng);
            return 3;
        }
    }

    // 3) Live RTX GPU throughput benchmarks (~3s each, hard target so zero hit overhead)
    uint8_t hard_tgt[32];
    memset(hard_tgt, 0, 32);
    hard_tgt[28] = 1; // ~diff 4G
    comb_set_job(eng, hdr, hard_tgt);
    comb_set_abort(eng, 0u);

    const uint32_t b_sizes[13] = { 1048576u, 33554432u, 134217728u, 134217728u, 33554432u, 33554432u, 268435456u, 33554432u, 268435456u, 67108864u, 67108864u, 67108864u, 134217728u };
    printf("\n=== RTX GPU COMBINED-TICKET BENCHMARK (Mainnet Live Models M0=%u M1=%u) ===\n", M0, M1);
    for (int i = 0; i < 13; ++i) {
        std::vector<uint32_t> hits;
        uint64_t ev = 0;
        // Warmup
        comb_mine_batch(eng, strats[i], 0u, b_sizes[i] / 4u, hits, &ev);

        auto t0 = std::chrono::steady_clock::now();
        uint64_t tot_scan = 0, tot_eval = 0;
        uint32_t nonce = 1000000u;
        double sec = 0.0;
        do {
            uint64_t e1 = 0;
            uint64_t sc = comb_mine_batch(eng, strats[i], nonce, b_sizes[i], hits, &e1);
            nonce += (uint32_t)sc;
            tot_scan += sc;
            tot_eval += e1;
            sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        } while (sec < 3.0);

        printf("  %-10s | raw_scan=%7.2f MH/s | keep=%6.3f%% | EFFECTIVE=%7.3f MH/s (eval=%llu in %.2fs)\n",
               comb_strategy_name(strats[i]),
               (double)tot_scan / sec / 1e6,
               100.0 * (double)tot_eval / (double)tot_scan,
               (double)tot_eval / sec / 1e6,
               (unsigned long long)tot_eval, sec);
        fflush(stdout);
    }
    CombinedStrategy auto_pick = comb_resolve_strategy(eng, COMB_AUTO);
    printf("  AUTO selector pick for (M0=%u, M1=%u): %s\n", M0, M1, comb_strategy_name(auto_pick));
    comb_destroy(eng);
    return 0;
}

// ============================================================================
// Built-in NEB v1.2.0 Late-Block SOLO Snipe Unit Tests (--test-late-snipe)
// ============================================================================
static int run_late_snipe_self_test() {
    int fails = 0;
    auto chk_u32 = [&](const char *name, uint32_t got, uint32_t exp) {
        if (got != exp) {
            fprintf(stderr, "[FAIL] %s: got=%u exp=%u\n", name, got, exp);
            fails++;
        } else {
            printf("[PASS] %s = %u\n", name, got);
        }
    };
    auto chk_choice = [&](const char *name, const DualEval &got, DualChoice exp_c, uint32_t exp_shift) {
        if (got.choice != exp_c || got.late_shift != exp_shift) {
            fprintf(stderr, "[FAIL] %s: choice=%d (exp=%d) shift=%u (exp=%u) pps=%.2f solo=%.2f\n",
                    name, (int)got.choice, (int)exp_c, got.late_shift, exp_shift,
                    got.pps_usd_day, got.solo_usd_day);
            fails++;
        } else {
            printf("[PASS] %s -> choice=%d shift=%u (pps=$%.2f/d, solo=$%.2f/d)\n",
                   name, (int)got.choice, got.late_shift, got.pps_usd_day, got.solo_usd_day);
        }
    };

    const uint32_t t0 = 1800000000u;
    const uint32_t lf = 41940u;
    // 1. Consensus neb_late_shift vectors (matching SilasEigen/neb tests)
    chk_u32("late_shift(0s)", neb_late_shift(lf, t0, t0, lf), 0u);
    chk_u32("late_shift(60s)", neb_late_shift(lf, t0, t0 + 60u, lf), 0u);
    chk_u32("late_shift(899s)", neb_late_shift(lf, t0, t0 + 899u, lf), 0u);
    chk_u32("late_shift(900s)", neb_late_shift(lf, t0, t0 + 900u, lf), 1u);
    chk_u32("late_shift(1019s)", neb_late_shift(lf, t0, t0 + 1019u, lf), 1u);
    chk_u32("late_shift(1020s)", neb_late_shift(lf, t0, t0 + 1020u, lf), 2u);
    chk_u32("late_shift(1140s)", neb_late_shift(lf, t0, t0 + 1140u, lf), 3u);
    chk_u32("late_shift(1260s)", neb_late_shift(lf, t0, t0 + 1260u, lf), 4u);
    chk_u32("late_shift(1379s)", neb_late_shift(lf, t0, t0 + 1379u, lf), 4u);
    chk_u32("late_shift(1380s)", neb_late_shift(lf, t0, t0 + 1380u, lf), 5u);
    chk_u32("late_shift(86400s)", neb_late_shift(lf, t0, t0 + 86400u, lf), 5u);
    chk_u32("late_shift(pre_fork_41939)", neb_late_shift(lf - 1u, t0, t0 + 1380u, lf), 0u);
    chk_u32("late_shift(before_newest)", neb_late_shift(lf, t0, t0 - 1u, lf), 0u);

    // 2. Dual decision matrix
    SmartDualCfg cfg;
    cfg.enabled = true;
    cfg.prl_usd_day = 3.00;
    cfg.neb_usd = 0.344;
    cfg.neb_reward = 19.0;
    cfg.neb_fee = 0.03;
    cfg.enter_edge = 1.15;
    cfg.enter_edge_light = 1.08;
    cfg.light_m0_max = 4600u;
    cfg.exit_edge = 1.00;
    cfg.late_solo_fee = 0.015;
    cfg.late_enter_edge = 1.15;
    cfg.late_from = lf;

    const double diff = 130000.0; // 130k GH/s -> at 1000 MH/s, pps ~$4.22/d; at 350 MH/s, pps ~$1.48/d
    // Case A: Normal light block (1000 MH/s, M0=4200) -> MINE_PPS
    chk_choice("A_normal_light",
        evaluate_dual_decision(1000.0, lf, 4200u, diff, true, true, lf, t0 + 60u, diff, t0, t0 + 60u, lf, cfg, false, false),
        DualChoice::MINE_PPS, 0u);
    // Case B: Normal heavy block (350 MH/s, M0=6000) -> HOLD_PEARL
    chk_choice("B_normal_heavy",
        evaluate_dual_decision(350.0, lf, 6000u, diff, true, true, lf, t0 + 60u, diff, t0, t0 + 60u, lf, cfg, false, false),
        DualChoice::HOLD_PEARL, 0u);
    // Case C: Heavy block at +900s (2x): 1.48*2 * (0.985/0.97) = ~$3.00/d < 3.00*1.15 ($3.45/d) -> HOLD_PEARL
    chk_choice("C_heavy_900s_below_edge",
        evaluate_dual_decision(350.0, lf, 6000u, diff, true, true, lf, t0 + 900u, diff, t0, t0 + 900u, lf, cfg, false, false),
        DualChoice::HOLD_PEARL, 1u);
    // Case D: Heavy block at +1020s (4x): ~$6.00/d >= $3.45/d -> MINE_LATE_SOLO
    chk_choice("D_heavy_1020s_4x",
        evaluate_dual_decision(350.0, lf, 6000u, diff, true, true, lf, t0 + 1020u, diff, t0, t0 + 1020u, lf, cfg, false, false),
        DualChoice::MINE_LATE_SOLO, 2u);
    // Case E: Light block at +900s (2x): solo ~$8.58/d >> pps $4.22/d -> MINE_LATE_SOLO
    chk_choice("E_light_900s_2x",
        evaluate_dual_decision(1000.0, lf, 4200u, diff, true, true, lf, t0 + 900u, diff, t0, t0 + 900u, lf, cfg, true, false),
        DualChoice::MINE_LATE_SOLO, 1u);
    // Case F: Stale solo job timestamp (< t0+900) even when wallclock is +1020s -> must NOT claim late_shift!
    chk_choice("F_stale_solo_tstart",
        evaluate_dual_decision(350.0, lf, 6000u, diff, true, true, lf, t0 + 880u, diff, t0, t0 + 1020u, lf, cfg, false, false),
        DualChoice::HOLD_PEARL, 0u);
    // Case G: Pre-fork height 41939 at +1380s -> late_shift=0 -> HOLD_PEARL
    chk_choice("G_prefork_41939",
        evaluate_dual_decision(350.0, lf - 1u, 6000u, diff, true, true, lf - 1u, t0 + 1380u, diff, t0, t0 + 1380u, lf, cfg, false, false),
        DualChoice::HOLD_PEARL, 0u);
    // Case H1: Dynamic enter_edge_light=1.08 (M0=4200, ratio=1.10 -> $3.30/d >= $3.24/d -> MINE_PPS)
    chk_choice("H1_light_m0_1.10_enters",
        evaluate_dual_decision(780.0, lf, 4200u, diff, false, false, 0u, 0u, 0.0, t0, t0 + 60u, lf, cfg, false, false),
        DualChoice::MINE_PPS, 0u);
    // Case H2: Heavy/mid M0=5200 at ratio=1.10 ($3.30/d < 3.00*1.15=$3.45/d) -> HOLD_PEARL
    chk_choice("H2_mid_m0_1.10_holds",
        evaluate_dual_decision(780.0, lf, 5200u, diff, false, false, 0u, 0u, 0.0, t0, t0 + 60u, lf, cfg, false, false),
        DualChoice::HOLD_PEARL, 0u);

    // 3. 3-Bucket EffCalib EWMA test
    EffCalib cal;
    cal.init_ext_default(1.22);
    double f_after = cal.update(true, 4200u, 800.0, 960.0, std::string(), 4600u); // ratio=1.20 -> 0.8*1.22+0.2*1.20=1.216
    if (std::fabs(f_after - 1.216) > 1e-6) {
        fprintf(stderr, "[FAIL] EffCalib EWMA: got=%.6f exp=1.216000\n", f_after);
        fails++;
    } else {
        printf("[PASS] EffCalib EWMA(ext, light) = %.4f\n", f_after);
    }

    // 4. Multi-SOLO priority test: +115s local node hits shift=1 at +785s while public pool is still shift=0
    uint32_t s_local = neb_late_shift(lf, t0, t0 + 785u + 115u, lf);
    uint32_t s_pub   = neb_late_shift(lf, t0, t0 + 785u, lf);
    chk_u32("multi_solo_local_115s_at_785s", s_local, 1u);
    chk_u32("multi_solo_public_at_785s", s_pub, 0u);

    // 5. Dynamic {SOLO_URL} command resolution
    const std::string tmpl = "suprminer-neptune.exe -a neb -o {SOLO_URL} -u neb1test -d 0";
    const std::string resolved_local = resolve_ext_solo_cmd(tmpl, "127.0.0.1", 19596, false);
    const std::string exp_local = "suprminer-neptune.exe -a neb -o stratum+tcp://127.0.0.1:19596 -u neb1test -d 0";
    if (resolved_local != exp_local) {
        fprintf(stderr, "[FAIL] resolve_ext_solo_cmd(local): got=%s exp=%s\n", resolved_local.c_str(), exp_local.c_str());
        fails++;
    } else {
        printf("[PASS] resolve_ext_solo_cmd(local) -> stratum+tcp://127.0.0.1:19596\n");
    }
    const std::string resolved_tls = resolve_ext_solo_cmd(tmpl, "solo-neb.2miners.com", 19595, true);
    const std::string exp_tls = "suprminer-neptune.exe -a neb -o stratum+ssl://solo-neb.2miners.com:19595 -u neb1test -d 0";
    if (resolved_tls != exp_tls) {
        fprintf(stderr, "[FAIL] resolve_ext_solo_cmd(tls): got=%s exp=%s\n", resolved_tls.c_str(), exp_tls.c_str());
        fails++;
    } else {
        printf("[PASS] resolve_ext_solo_cmd(tls) -> stratum+ssl://solo-neb.2miners.com:19595\n");
    }

    printf("[TEST] late_snipe_self_test %s (%d failures)\n", (fails == 0) ? "ALL PASS" : "FAILED", fails);
    return (fails == 0) ? 0 : 1;
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--version" || a == "-V") {
            printf("neb-combined-miner 1.2.0-oss\n");
            return 0;
        }
        if (a == "--test-late-snipe") {
            return run_late_snipe_self_test();
        }
    }

    std::string dataset = "Cache/neb-datasets.bin";
    std::vector<std::tuple<std::string, int, bool>> pools; // host, port, tls
    std::vector<std::tuple<std::string, int, bool>> late_solo_pools;
    std::string wallet_worker;
    std::string late_solo_wallet;
    std::string password = "x";
    std::string pearl_cmd;
    std::string bench_json;
    std::string smart_dual_file;
    std::string ext_neb_cmd;
    std::string ext_neb_solo_cmd;
    std::string calib_path;
    int ext_neb_api_port = 0;
    double ext_neb_scale_cli = 0.0;
    int gpu_id = 0;
    CombinedStrategy req_strategy = COMB_AUTO;
    uint32_t user_batch = 0;
    uint32_t late_from_cli = 41940u;
    bool has_late_from_cli = false;
    double asert_max_diff = 0.0;
    double asert_dip_pct = 0.0;

    if (const char *env_port = getenv("PEARL_API_PORT")) { int p = atoi(env_port); if (p > 0) g_pearl_api_port = p; }
    if (const char *env_key = getenv("PEARL_API_KEY")) g_pearl_api_key = env_key;
    if (const char *env_pm = getenv("PEARL_PAUSE_MODE")) g_pause_mode = parse_pause_mode_str(env_pm);
    if (const char *env_pn = getenv("PEARL_PROC_NAME")) { if (env_pn[0]) g_pearl_proc_name = env_pn; }

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dataset" && i + 1 < argc) dataset = argv[++i];
        else if (a == "--pool" && i + 1 < argc) {
            std::string hp = argv[++i];
            bool tls = true;
            if (hp.rfind("tcp://", 0) == 0) { tls = false; hp = hp.substr(6); }
            else if (hp.rfind("tls://", 0) == 0) { tls = true; hp = hp.substr(6); }
            else if (hp.rfind("ssl://", 0) == 0) { tls = true; hp = hp.substr(6); }
            else if (hp.rfind("stratum+tcp://", 0) == 0) { tls = false; hp = hp.substr(14); }
            else if (hp.rfind("stratum+ssl://", 0) == 0) { tls = true; hp = hp.substr(14); }
            else if (hp.rfind("stratum+tls://", 0) == 0) { tls = true; hp = hp.substr(14); }
            size_t c = hp.rfind(':');
            if (c != std::string::npos) pools.emplace_back(hp.substr(0, c), atoi(hp.substr(c + 1).c_str()), tls);
        }
        else if (a == "--late-solo-pool" && i + 1 < argc) {
            std::string hp = argv[++i];
            bool tls = true;
            if (hp.rfind("tcp://", 0) == 0) { tls = false; hp = hp.substr(6); }
            else if (hp.rfind("tls://", 0) == 0) { tls = true; hp = hp.substr(6); }
            else if (hp.rfind("ssl://", 0) == 0) { tls = true; hp = hp.substr(6); }
            else if (hp.rfind("stratum+tcp://", 0) == 0) { tls = false; hp = hp.substr(14); }
            else if (hp.rfind("stratum+ssl://", 0) == 0) { tls = true; hp = hp.substr(14); }
            else if (hp.rfind("stratum+tls://", 0) == 0) { tls = true; hp = hp.substr(14); }
            size_t c = hp.rfind(':');
            if (c != std::string::npos) late_solo_pools.emplace_back(hp.substr(0, c), atoi(hp.substr(c + 1).c_str()), tls);
        }
        else if (a == "--wallet" && i + 1 < argc) wallet_worker = argv[++i];
        else if (a == "--late-solo-wallet" && i + 1 < argc) late_solo_wallet = argv[++i];
        else if (a == "--late-from" && i + 1 < argc) { late_from_cli = (uint32_t)strtoul(argv[++i], nullptr, 10); has_late_from_cli = true; }
        else if ((a == "--password" || a == "--pass") && i + 1 < argc) password = argv[++i];
        else if (a == "--gpu" && i + 1 < argc) gpu_id = atoi(argv[++i]);
        else if (a == "--strategy" && i + 1 < argc) req_strategy = comb_parse_strategy(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) user_batch = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (a == "--asert-max-diff" && i + 1 < argc) asert_max_diff = strtod(argv[++i], nullptr);
        else if (a == "--asert-dip-pct" && i + 1 < argc) asert_dip_pct = strtod(argv[++i], nullptr);
        else if (a == "--pearl-cmd" && i + 1 < argc) pearl_cmd = argv[++i];
        else if (a == "--pearl-api-port" && i + 1 < argc) g_pearl_api_port = atoi(argv[++i]);
        else if (a == "--pearl-api-key" && i + 1 < argc) g_pearl_api_key = argv[++i];
        else if (a == "--pause-mode" && i + 1 < argc) g_pause_mode = parse_pause_mode_str(argv[++i]);
        else if (a == "--no-pause") g_pause_mode = PauseMode::NOPAUSE;
        else if (a == "--pearl-proc-name" && i + 1 < argc) g_pearl_proc_name = argv[++i];
        else if (a == "--bench" && i + 1 < argc) bench_json = argv[++i];
        else if (a == "--ext-neb-cmd" && i + 1 < argc) ext_neb_cmd = argv[++i];
        else if (a == "--ext-neb-solo-cmd" && i + 1 < argc) ext_neb_solo_cmd = argv[++i];
        else if (a == "--ext-neb-api-port" && i + 1 < argc) ext_neb_api_port = atoi(argv[++i]);
        else if (a == "--ext-neb-scale" && i + 1 < argc) ext_neb_scale_cli = strtod(argv[++i], nullptr);
        else if (a == "--ext-neb-log" && i + 1 < argc) g_ext_log_path = argv[++i];
        else if (a == "--smart-dual-file" && i + 1 < argc) {
            smart_dual_file = argv[++i];
            size_t slash = smart_dual_file.find_last_of("/\\");
            std::string dir = (slash == std::string::npos) ? std::string() : smart_dual_file.substr(0, slash + 1);
            g_switch_csv_path = dir + "smart_dual_switches.csv";
            if (g_ext_log_path.empty()) g_ext_log_path = dir + "ext_neb_live.log";
            calib_path = dir + "smart_dual_calib.json";
        }
    }

    if (!bench_json.empty()) {
        return run_combined_bench(dataset.c_str(), bench_json.c_str(), gpu_id);
    }

    if (pools.empty() || wallet_worker.empty()) {
        fprintf(stderr,
                "Usage: %s --dataset <neb-datasets.bin> --pool [tcp://|tls://]host:port --wallet addr.worker "
                "[--password|--pass PW] [--gpu id] [--strategy auto|lut23|hybrid43|hybrid33|ie3_lut3|hybrid24|cross_l|hybrid42|hybrid32|ie2_k3|hybrid41|lut22|lut11|honest] "
                "[--asert-max-diff GH] [--asert-dip-pct PCT] [--pause-mode worker|api|pgid|nopause] "
                "[--pearl-proc-name peakminer] [--bench live_models.json]\n",
                argv[0]);
        return 1;
    }

#ifdef _WIN32
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
    SetConsoleCtrlHandler(on_win_ctrl, TRUE);
    std::atexit(pearl_resume_atexit);
    void *ssl_ctx = nullptr;
#else
    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);
    signal(SIGPIPE, SIG_IGN);
    std::atexit(pearl_resume_atexit);
    SSL_library_init();
    SSL_load_error_strings();
    SSL_CTX *ssl_ctx = SSL_CTX_new(TLS_client_method());
    if (ssl_ctx) {
        // Clear SSL_MODE_AUTO_RETRY so TLS 1.3 NewSessionTicket never stalls SSL_read for SO_RCVTIMEO
        SSL_CTX_clear_mode(ssl_ctx, SSL_MODE_AUTO_RETRY);
    }
#endif

    if (!pearl_cmd.empty()) pearl_spawn(pearl_cmd);

    CombinedEngine *eng = comb_create(dataset.c_str(), gpu_id);
    if (!eng) {
        pearl_stop_child();
#ifndef _WIN32
        SSL_CTX_free(ssl_ctx);
#else
        WSACleanup();
#endif
        return 1;
    }
    g_eng_for_abort.store(eng);

    printf("[ORCH] NEB v1.2.0 Combined Miner | strategy=%s | pause=%s | late_pools=%zu (late_from=%u) | ext=%s ext_solo=%s (api=%d) | asert_max_diff=%.2fG dip_pct=%.1f%%\n",
           comb_strategy_name(req_strategy), pause_mode_name(effective_pause_mode()),
           late_solo_pools.size(), late_from_cli,
           ext_neb_cmd.empty() ? "native" : "on",
           ext_neb_solo_cmd.empty() ? "native" : "on",
           ext_neb_api_port,
           asert_max_diff, asert_dip_pct);
    fflush(stdout);

    SharedState st;
    st.wallet_worker = wallet_worker;
    st.late_from_cli = late_from_cli;
    st.has_late_from_cli = has_late_from_cli;
    st.asert_max_diff_gh = asert_max_diff;
    st.asert_dip_pct = asert_dip_pct;
    st.has_local_dataset_hash = comb_dataset_hash(eng, st.local_dataset_hash);
    for (size_t i = 0; i < pools.size(); ++i) {
        auto pc = std::make_unique<PoolConn>();
        pc->idx = (int)i;
        pc->is_late_solo = false;
        pc->wallet_worker = wallet_worker;
        pc->host = std::get<0>(pools[i]);
        pc->port = std::get<1>(pools[i]);
        pc->use_tls = std::get<2>(pools[i]);
        st.conns.push_back(std::move(pc));
    }
    const std::string effective_solo_wallet = late_solo_wallet.empty() ? wallet_worker : late_solo_wallet;
    for (size_t i = 0; i < late_solo_pools.size(); ++i) {
        auto pc = std::make_unique<PoolConn>();
        pc->idx = (int)(pools.size() + i);
        pc->is_late_solo = true;
        pc->wallet_worker = effective_solo_wallet;
        pc->host = std::get<0>(late_solo_pools[i]);
        pc->port = std::get<1>(late_solo_pools[i]);
        pc->use_tls = std::get<2>(late_solo_pools[i]);
        st.conns.push_back(std::move(pc));
    }

    std::vector<std::thread> stratum_thrs;
    for (size_t i = 0; i < st.conns.size(); ++i) {
        stratum_thrs.emplace_back([&, i]() {
            PoolConn &c = *st.conns[i];
            const char *role_tag = c.is_late_solo ? " SOLO" : "";
            static constexpr size_t MAX_STRATUM_LINE = 262144u; // spec/pool.md max line size
            while (!g_stop.load()) {
                {
                    std::lock_guard<std::mutex> lk(st.job_mu);
                    c.reset_session();
                    c.conn_epoch.fetch_add(1u);
                }
                printf("[STRATUM:%d%s] Connecting (%s) to %s:%d ...\n",
                       c.idx, role_tag, c.use_tls ? "TLS" : "TCP", c.host.c_str(), c.port);
                fflush(stdout);
                bool tcp_ok = false;
                if (!c.sock.connect_sock((void*)ssl_ctx, c.host, c.port, c.use_tls, tcp_ok)) {
                    fprintf(stderr, "[STRATUM:%d%s %s] Connect failed (%s, tcp_ok=%d) -> retry in 3s\n",
                            c.idx, role_tag, c.host.c_str(), c.use_tls ? "TLS" : "TCP", tcp_ok ? 1 : 0);
                    fflush(stderr);
                    sleep_ms(3000);
                    continue;
                }
                { std::lock_guard<std::mutex> lk(c.send_mu); c.open = true; }
                printf("[STRATUM:%d%s] Connected to %s:%d!\n", c.idx, role_tag, c.host.c_str(), c.port);
                fflush(stdout);

                conn_send(c, "{\"id\":1,\"method\":\"mining.subscribe\",\"params\":[\"neb-combined/1.2.0\",\"neb-pool/1\"]}");
                conn_send(c, "{\"id\":2,\"method\":\"mining.authorize\",\"params\":[\"" + c.wallet_worker + "\",\"" + password + "\"]}");

                std::string buf;
                uint8_t tmp[8192];
                auto last_rx = std::chrono::steady_clock::now();
                while (!g_stop.load()) {
                    int n = c.sock.read_some(tmp, sizeof(tmp), 500);
                    if (n < 0) break;
                    if (n == 0) {
                        auto idle_s = std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::steady_clock::now() - last_rx).count();
                        if (idle_s >= 120) {
                            fprintf(stderr, "[STRATUM:%d %s] RX idle timeout (%llds) -> reconnecting\n",
                                    c.idx, c.host.c_str(), (long long)idle_s);
                            fflush(stderr);
                            break;
                        }
                        continue;
                    }
                    last_rx = std::chrono::steady_clock::now();
                    buf.append((const char*)tmp, (size_t)n);
                    bool line_overflow = false;
                    size_t nl;
                    while ((nl = buf.find('\n')) != std::string::npos) {
                        if (nl > MAX_STRATUM_LINE) {
                            line_overflow = true;
                            break;
                        }
                        std::string line = buf.substr(0, nl);
                        buf.erase(0, nl + 1);
                        if (!line.empty() && line.back() == '\r') line.pop_back();
                        if (!line.empty()) handle_stratum_line(st, c, line);
                    }
                    if (line_overflow || buf.size() > MAX_STRATUM_LINE) {
                        fprintf(stderr, "[STRATUM:%d %s] RX line buffer exceeded %zu bytes -> reconnecting\n",
                                c.idx, c.host.c_str(), MAX_STRATUM_LINE);
                        fflush(stderr);
                        break;
                    }
                }
                { std::lock_guard<std::mutex> lk(c.send_mu); c.open = false; }
                c.sock.close_sock();
                {
                    std::lock_guard<std::mutex> lk(st.job_mu);
                    c.reset_session();
                    c.conn_epoch.fetch_add(1u);
                    if (c.is_late_solo) {
                        c.has_solo_job = false;
                        c.conn_solo_valid.store(false);
                        c.conn_solo_gen++;
                        st.solo_job_gen++;
                        if (st.active_solo_conn == c.idx) {
                            st.solo_job_valid.store(false);
                            st.active_solo_conn = -1;
                            if (st.mining_solo_active.load()) {
                                CombinedEngine *eng_ab = g_eng_for_abort.load();
                                if (eng_ab) comb_set_abort(eng_ab, 1u);
                            }
                            st.job_cv.notify_all();
                            printf("[STRATUM:%d SOLO %s] Disconnected -> yielding solo slot until reconnect\n",
                                   c.idx, c.host.c_str());
                            fflush(stdout);
                        }
                    } else if (st.active_conn == c.idx) {
                        st.mine_active.store(false);
                        st.job_gen++;
                        st.active_conn = -1;
                        if (!st.mining_solo_active.load()) {
                            CombinedEngine *eng_ab = g_eng_for_abort.load();
                            if (eng_ab) comb_set_abort(eng_ab, 1u);
                        }
                        st.job_cv.notify_all();
                        printf("[STRATUM:%d %s] Disconnected -> yielding GPU until reconnect\n",
                               c.idx, c.host.c_str());
                        fflush(stdout);
                    }
                }
                if (!g_stop.load()) sleep_ms(2000);
            }
        });
    }

    struct PendingShare {
        int conn_idx = 0;
        bool is_late_solo = false;
        StratumProto proto = StratumProto::UNKNOWN;
        uint64_t conn_epoch = 0;
        uint64_t job_gen = 0;
        uint32_t expiry = 0;
        bool is_combined = false;
        int single_slot = 1;
        uint32_t height = 0;
        std::string job_id;
        double pool_diff_gh = 0.0;
        uint32_t ntime = 0;
        std::vector<uint8_t> ex2;
        uint8_t wh0[32] = {0};
        uint8_t wh1[32] = {0};
        uint8_t hdr80[80] = {0};
        uint8_t target_le[32] = {0};
        uint32_t hit_nonce = 0;
    };
    std::mutex sub_mu;
    std::condition_variable sub_cv;
    std::deque<PendingShare> sub_q;

    std::thread verify_thr([&]() {
        struct ShareKey {
            uint8_t body_root[32];
            uint32_t ntime;
            uint32_t nonce;
            bool valid = false;
        };
        std::array<ShareKey, 256> dedup_ring{};
        size_t dedup_pos = 0;

        while (true) {
            PendingShare item;
            {
                std::unique_lock<std::mutex> lk(sub_mu);
                sub_cv.wait(lk, [&]() { return !sub_q.empty() || g_stop.load(); });
                if (sub_q.empty() && g_stop.load()) break;
                item = std::move(sub_q.front());
                sub_q.pop_front();
            }
            if (g_stop.load()) break;
            if (item.is_late_solo) {
                auto &sc = *st.conns[item.conn_idx];
                if (!sc.conn_solo_valid.load() || item.job_gen != sc.conn_solo_gen.load()) continue;
            } else {
                if (item.job_gen != st.job_gen.load()) continue;
            }
            if (item.expiry > 0 && (uint64_t)std::time(nullptr) >= (uint64_t)item.expiry) continue;

            bool is_dup = false;
            for (const auto &dk : dedup_ring) {
                if (dk.valid && dk.ntime == item.ntime && dk.nonce == item.hit_nonce &&
                    memcmp(dk.body_root, item.hdr80 + 36, 32) == 0) {
                    is_dup = true;
                    break;
                }
            }
            if (is_dup) {
                fprintf(stderr, "[SHARE:%d] Skipped duplicate share h=%u job=%s nonce=%u\n",
                        item.conn_idx, item.height, item.job_id.c_str(), item.hit_nonce);
                fflush(stderr);
                continue;
            }

            uint8_t tkt[32];
            bool ok = item.is_combined
                ? comb_verify_cpu_combined(eng, item.wh0, item.wh1, item.hdr80, item.hit_nonce, item.target_le, tkt)
                : comb_verify_cpu_single(eng, item.single_slot, item.wh1, item.hdr80, item.hit_nonce, item.target_le, tkt);
            if (ok) {
                ShareKey &slot = dedup_ring[dedup_pos];
                memcpy(slot.body_root, item.hdr80 + 36, 32);
                slot.ntime = item.ntime;
                slot.nonce = item.hit_nonce;
                slot.valid = true;
                dedup_pos = (dedup_pos + 1) % dedup_ring.size();

                if (item.is_late_solo) {
                    auto &sc = *st.conns[item.conn_idx];
                    if (!sc.conn_solo_valid.load() || item.job_gen != sc.conn_solo_gen.load() ||
                        (item.expiry > 0 && (uint64_t)std::time(nullptr) >= (uint64_t)item.expiry)) {
                        continue;
                    }
                } else {
                    if (item.job_gen != st.job_gen.load() ||
                        (item.expiry > 0 && (uint64_t)std::time(nullptr) >= (uint64_t)item.expiry)) {
                        continue;
                    }
                }
                if (st.conns[item.conn_idx]->conn_epoch.load() != item.conn_epoch) {
                    fprintf(stderr, "[SHARE:%d%s] Dropped share h=%u job=%s (session reconnected)\n",
                            item.conn_idx, item.is_late_solo ? " SOLO" : "", item.height, item.job_id.c_str());
                    fflush(stderr);
                    continue;
                }

                uint64_t rid = st.req_id++;
                st.shares_submitted++;
                std::string ex2_hex = bytes_to_hex(item.ex2.data(), item.ex2.size());
                const std::string &sub_wallet = st.conns[item.conn_idx]->wallet_worker;
                char sub[1024];
                if (item.proto == StratumProto::STRATUM_V1) {
                    snprintf(sub, sizeof(sub),
                             "{\"id\":%llu,\"method\":\"mining.submit\",\"params\":[\"%s\",\"%s\",\"%s\",\"%08x\",\"%08x\"]}",
                             (unsigned long long)rid, sub_wallet.c_str(),
                             item.job_id.c_str(), ex2_hex.c_str(), item.ntime, item.hit_nonce);
                } else {
                    snprintf(sub, sizeof(sub),
                             "{\"id\":%llu,\"method\":\"mining.submit\",\"params\":[\"%s\",\"%s\",\"%s\",%u,%u]}",
                             (unsigned long long)rid, sub_wallet.c_str(),
                             item.job_id.c_str(), ex2_hex.c_str(), item.ntime, item.hit_nonce);
                }
                conn_send(*st.conns[item.conn_idx], sub);
                printf("[SHARE:%d%s] Submitted VERIFIED %s share h=%u job=%s diff=%.4fG nonce=%u\n",
                       item.conn_idx, item.is_late_solo ? " SOLO" : "",
                       item.is_combined ? "COMBINED" : "SINGLE",
                       item.height, item.job_id.c_str(), item.pool_diff_gh, item.hit_nonce);
                fflush(stdout);
            } else {
                fprintf(stderr, "[WARN] CPU ref rejected GPU candidate nonce=%u (h=%u)!\n", item.hit_nonce, item.height);
                fflush(stderr);
            }
        }
    });

    uint64_t ex2_counter = 1;
    {
        std::random_device rd;
        uint64_t r0 = ((uint64_t)rd() << 32) ^ (uint64_t)rd();
        uint64_t r1 = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
        uint64_t z = r0 ^ (r1 * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)getpid() << 16);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        ex2_counter = (z ^ (z >> 31)) | 1ULL;
    }
    auto last_stat_t = std::chrono::steady_clock::now();
    SmartDualCfg sd_cfg;
    EffCalib eff_calib;
    eff_calib.load(calib_path);
    if (ext_neb_scale_cli > 0.1) eff_calib.init_ext_default(ext_neb_scale_cli);
    bool sd_mining_neb = false;
    bool sd_mining_solo = false;
    bool ext_disabled_fallback = false;
    int ext_fail_streak = 0;
    uint64_t seen_solo_gen = 0;
    auto sd_last_reload = std::chrono::steady_clock::now() - std::chrono::seconds(60);
    auto sd_last_log = std::chrono::steady_clock::now() - std::chrono::seconds(60);
    uint32_t sd_last_log_h = 0;
    DualChoice sd_last_log_choice = DualChoice::HOLD_PEARL;
    SlotMCache slot_m_cache[2];
    uint64_t stat_eval = 0, stat_scan = 0;

    while (!g_stop.load()) {
        st.mining_solo_active.store(false);
        if (!st.mine_active.load()) {
            sd_mining_neb = false;
            sd_mining_solo = false;
            ext_neb_stop();
            pearl_resume();
            std::unique_lock<std::mutex> lk(st.job_mu);
            st.job_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                return g_stop.load() || st.mine_active.load();
            });
            continue;
        }

        NebJob job;
        { std::lock_guard<std::mutex> lk(st.job_mu); job = st.cur_job; }
        if (job.ex1.empty()) { ext_neb_stop(); pearl_resume(); sleep_ms(20); continue; }

        // Wait until required model(s) are cached; never freeze Pearl indefinitely and honor job.expiry!
        uint8_t packed0[13000], packed1[13000];
        bool models_ready = false;
        bool resumed_during_wait = false;
        auto wait_start = std::chrono::steady_clock::now();
        while (!g_stop.load() && st.mine_active.load() && st.job_gen.load() == job.gen) {
            if (job.is_combined) {
                if (st.models.get(job.comb_slots[0], job.wh_comb[0], packed0) &&
                    st.models.get(job.comb_slots[1], job.wh_comb[1], packed1)) {
                    models_ready = true; break;
                }
            } else {
                if (st.models.get(job.single_slot, job.wh_single, packed1)) {
                    models_ready = true; break;
                }
            }
            if (job.expiry > 0 && (uint64_t)std::time(nullptr) >= (uint64_t)job.expiry) {
                {
                    std::lock_guard<std::mutex> lk(st.job_mu);
                    if (st.job_gen.load() == job.gen) {
                        st.mine_active.store(false);
                        if (st.active_conn == job.conn_idx) st.active_conn = -1;
                        printf("[JOB] Job %s h=%u expired while waiting for model(s) -> yielding GPU\n",
                               job.job_id.c_str(), job.height);
                        fflush(stdout);
                    }
                }
                ext_neb_stop();
                pearl_resume();
                break;
            }
            if (!resumed_during_wait) {
                auto waited_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - wait_start).count();
                if (waited_ms >= 200) {
                    resumed_during_wait = true;
                    ext_neb_stop();
                    pearl_resume();
                    printf("[JOB] Waiting >200ms for model(s) on h=%u job=%s -> resumed Pearl\n",
                           job.height, job.job_id.c_str());
                    fflush(stdout);
                }
            }
            std::unique_lock<std::mutex> lk(st.job_mu);
            st.job_cv.wait_for(lk, std::chrono::milliseconds(20));
        }
        if (!models_ready || g_stop.load() || !st.mine_active.load() || st.job_gen.load() != job.gen) continue;

        NebJob active_job = job;
        bool use_solo_job = false;
        uint32_t sd_M0 = 0, sd_M1 = 0;
        double raw_eff_est = 0.0;
        double sd_eff_est = 0.0;
        double sd_solo_eff_est = 0.0;

        const bool ext_pps_avail = !ext_disabled_fallback && !ext_neb_cmd.empty();
        const bool ext_solo_avail = !ext_disabled_fallback && !ext_neb_solo_cmd.empty();
        auto refresh_models_and_eff = [&](const NebJob &jref) {
            if (!jref.is_combined) return;
            uint8_t p0[13000], p1[13000];
            if (st.models.get(jref.comb_slots[0], jref.wh_comb[0], p0) &&
                st.models.get(jref.comb_slots[1], jref.wh_comb[1], p1)) {
                sd_M0 = slot_m_cache[0].get_or_compute(eng, 0, jref.wh_comb[0], p0);
                sd_M1 = slot_m_cache[1].get_or_compute(eng, 1, jref.wh_comb[1], p1);
                raw_eff_est = comb_estimate_eff_mhs_from_M(eng, req_strategy, sd_M0, sd_M1);
                sd_eff_est = eff_calib.apply(ext_pps_avail, sd_M0, raw_eff_est, sd_cfg.light_m0_max);
                sd_solo_eff_est = eff_calib.apply(ext_solo_avail, sd_M0, raw_eff_est, sd_cfg.light_m0_max);
            }
        };

        auto eval_dual = [&](const NebJob &cur_j, NebJob *out_solo_snap, uint32_t *out_newest11) -> DualEval {
            uint32_t now_u = (uint32_t)std::time(nullptr);
            uint32_t eff_lf = st.has_late_from_cli ? st.late_from_cli : sd_cfg.late_from;
            uint32_t ring_ts = 0;
            uint64_t solo_gen_now = 0;
            NebJob best_solo;
            bool best_solo_valid = false;
            int best_shift = -1;
            int best_idx = 999999;

            uint32_t n11 = 0;
            {
                std::lock_guard<std::mutex> lk(st.job_mu);
                ring_ts = st.block_times.newest11();
                solo_gen_now = st.solo_job_gen.load();
                n11 = resolve_newest11_ts(cur_j.height, sd_cfg, ring_ts);
                for (const auto &sp : st.conns) {
                    if (!sp->is_late_solo || !sp->has_solo_job || sp->latest_solo_job.ex1.empty()) continue;
                    const NebJob &sj = sp->latest_solo_job;
                    if (!sj.is_combined || sj.height != cur_j.height || sj.net_diff_gh <= 0.0) continue;
                    if (sj.expiry > 0u && now_u >= sj.expiry) continue;
                    int sh = (int)neb_late_shift(sj.height, n11, sj.time_start, eff_lf);
                    if (sh > best_shift || (sh == best_shift && sp->idx < best_idx)) {
                        best_shift = sh;
                        best_idx = sp->idx;
                        best_solo = sj;
                        best_solo_valid = true;
                    }
                }
            }
            seen_solo_gen = solo_gen_now;
            if (out_newest11) *out_newest11 = n11;
            if (best_solo_valid && out_solo_snap) *out_solo_snap = best_solo;

            DualEval de = evaluate_dual_decision(
                sd_eff_est, cur_j.height, sd_M0, cur_j.net_diff_gh,
                best_solo_valid, best_solo_valid ? best_solo.is_combined : false,
                best_solo_valid ? best_solo.height : 0u,
                best_solo_valid ? best_solo.time_start : 0u,
                best_solo_valid ? best_solo.net_diff_gh : 0.0,
                n11, now_u, eff_lf, sd_cfg, sd_mining_neb, sd_mining_solo, sd_solo_eff_est);
            if (de.choice == DualChoice::MINE_LATE_SOLO && !ext_solo_avail) {
                uint8_t sp0[13000], sp1[13000];
                if (!best_solo_valid ||
                    !st.models.get(best_solo.comb_slots[0], best_solo.wh_comb[0], sp0) ||
                    !st.models.get(best_solo.comb_slots[1], best_solo.wh_comb[1], sp1)) {
                    const double enter_eff = (sd_M0 > 0u && sd_M0 <= sd_cfg.light_m0_max) ? sd_cfg.enter_edge_light : sd_cfg.enter_edge;
                    const double thr_pps = sd_mining_neb ? sd_cfg.exit_edge : enter_eff;
                    de.choice = (de.pps_usd_day >= sd_cfg.prl_usd_day * thr_pps)
                        ? DualChoice::MINE_PPS : DualChoice::HOLD_PEARL;
                }
            }
            return de;
        };

        DualChoice chosen_mode = DualChoice::MINE_PPS;
        NebJob solo_snap;
        uint32_t n11_ts = 0;

        if (!smart_dual_file.empty() && job.is_combined) {
            auto now_sd = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(now_sd - sd_last_reload).count() >= 10.0) {
                if (reload_smart_dual_cfg(smart_dual_file, sd_cfg) && sd_cfg.ext_neb_scale > 0.5 && ext_neb_scale_cli <= 0.1) {
                    eff_calib.init_ext_default(sd_cfg.ext_neb_scale);
                }
                sd_last_reload = now_sd;
            }
            sd_M0 = slot_m_cache[0].get_or_compute(eng, 0, job.wh_comb[0], packed0);
            sd_M1 = slot_m_cache[1].get_or_compute(eng, 1, job.wh_comb[1], packed1);
            raw_eff_est = comb_estimate_eff_mhs_from_M(eng, req_strategy, sd_M0, sd_M1);
            sd_eff_est = eff_calib.apply(ext_pps_avail, sd_M0, raw_eff_est, sd_cfg.light_m0_max);
            sd_solo_eff_est = eff_calib.apply(ext_solo_avail, sd_M0, raw_eff_est, sd_cfg.light_m0_max);

            DualEval de = eval_dual(job, &solo_snap, &n11_ts);
            if (de.choice == DualChoice::HOLD_PEARL) {
                sd_mining_neb = false;
                sd_mining_solo = false;
                ext_neb_stop();
                pearl_resume(job.height);
                auto tlog = std::chrono::steady_clock::now();
                double ratio = (sd_cfg.prl_usd_day > 0.0) ? (de.pps_usd_day / sd_cfg.prl_usd_day) : 0.0;
                double cf = eff_calib.factor(ext_pps_avail, sd_M0, sd_cfg.light_m0_max);
                if (sd_last_log_h != job.height || sd_last_log_choice != DualChoice::HOLD_PEARL ||
                    std::chrono::duration<double>(tlog - sd_last_log).count() >= 30.0) {
                    printf("[SMART] h=%u M0=%u M1=%u eff=%.1f (raw=%.1f x%.2f) diff=%.1fG age=%us late=%u pps=$%.2f/d solo=$%.2f/d vs prl=$%.2f/d (ratio=%.3f, en=%d) -> HOLD PEARL\n",
                           job.height, sd_M0, sd_M1, sd_eff_est, raw_eff_est, cf, job.net_diff_gh, de.block_age_s, de.late_shift,
                           de.pps_usd_day, de.solo_usd_day, sd_cfg.prl_usd_day, ratio, sd_cfg.enabled ? 1 : 0);
                    fflush(stdout);
                    sd_last_log = tlog;
                    sd_last_log_h = job.height;
                    sd_last_log_choice = DualChoice::HOLD_PEARL;
                }
                while (!g_stop.load() && st.mine_active.load() && st.job_gen.load() == job.gen) {
                    if (g_pearl_paused.load()) pearl_resume(job.height);
                    if (job.expiry > 0 && (uint64_t)std::time(nullptr) >= (uint64_t)job.expiry) {
                        std::lock_guard<std::mutex> lk(st.job_mu);
                        if (st.job_gen.load() == job.gen) st.mine_active.store(false);
                        break;
                    }
                    uint64_t before_solo = seen_solo_gen;
                    {
                        std::unique_lock<std::mutex> lk(st.job_mu);
                        st.job_cv.wait_for(lk, std::chrono::seconds(g_pearl_paused.load() ? 1 : 5), [&]() {
                            return g_stop.load() || !st.mine_active.load() ||
                                   st.job_gen.load() != job.gen || st.solo_job_gen.load() != before_solo;
                        });
                    }
                    if (g_stop.load() || !st.mine_active.load() || st.job_gen.load() != job.gen) break;
                    if (g_pearl_paused.load()) pearl_resume(job.height);
                    auto tnow = std::chrono::steady_clock::now();
                    if (std::chrono::duration<double>(tnow - sd_last_reload).count() >= 10.0) {
                        if (reload_smart_dual_cfg(smart_dual_file, sd_cfg) && sd_cfg.ext_neb_scale > 0.5 && ext_neb_scale_cli <= 0.1) {
                            eff_calib.init_ext_default(sd_cfg.ext_neb_scale);
                        }
                        sd_eff_est = eff_calib.apply(ext_pps_avail, sd_M0, raw_eff_est, sd_cfg.light_m0_max);
                        sd_solo_eff_est = eff_calib.apply(ext_solo_avail, sd_M0, raw_eff_est, sd_cfg.light_m0_max);
                        sd_last_reload = tnow;
                    }
                    de = eval_dual(job, &solo_snap, &n11_ts);
                    if (de.choice != DualChoice::HOLD_PEARL) break;
                }
                if (g_stop.load() || !st.mine_active.load() || st.job_gen.load() != job.gen) continue;
                if (de.choice == DualChoice::HOLD_PEARL) continue;
            }

            chosen_mode = de.choice;
            if (de.choice == DualChoice::MINE_LATE_SOLO) {
                sd_mining_neb = false;
                sd_mining_solo = true;
                printf("[SMART] h=%u M0=%u M1=%u eff=%.1f diff=%.1fG age=%us late=%u (x%u) solo=$%.2f/d vs pps=$%.2f/d vs prl=$%.2f/d (pool=%s, backend=%s) -> MINE LATE SOLO\n",
                       solo_snap.height, sd_M0, sd_M1, sd_solo_eff_est, solo_snap.net_diff_gh,
                       de.block_age_s, de.late_shift, (1u << de.late_shift),
                       de.solo_usd_day, de.pps_usd_day, sd_cfg.prl_usd_day,
                       st.conns[solo_snap.conn_idx]->host.c_str(),
                       ext_solo_avail ? "EXT" : "NATIVE");
                fflush(stdout);
                sd_last_log = std::chrono::steady_clock::now();
                sd_last_log_h = solo_snap.height;
                sd_last_log_choice = DualChoice::MINE_LATE_SOLO;
            } else {
                sd_mining_neb = true;
                sd_mining_solo = false;
                double ratio = (sd_cfg.prl_usd_day > 0.0) ? (de.pps_usd_day / sd_cfg.prl_usd_day) : 0.0;
                printf("[SMART] h=%u M0=%u M1=%u eff=%.1f diff=%.1fG age=%us late=%u pps=$%.2f/d vs prl=$%.2f/d (ratio=%.3f, backend=%s) -> MINE NEB\n",
                       job.height, sd_M0, sd_M1, sd_eff_est, job.net_diff_gh, de.block_age_s, de.late_shift,
                       de.pps_usd_day, sd_cfg.prl_usd_day, ratio, ext_pps_avail ? "EXT" : "NATIVE");
                fflush(stdout);
                sd_last_log = std::chrono::steady_clock::now();
                sd_last_log_h = job.height;
                sd_last_log_choice = DualChoice::MINE_PPS;
            }
        } else if (!smart_dual_file.empty() && !job.is_combined) {
            reload_smart_dual_cfg(smart_dual_file, sd_cfg);
        }

        std::string wanted_ext_cmd;
        if (chosen_mode == DualChoice::MINE_LATE_SOLO) {
            if (!ext_neb_solo_cmd.empty() && solo_snap.conn_idx >= 0 && solo_snap.conn_idx < (int)st.conns.size()) {
                const auto &sc = st.conns[solo_snap.conn_idx];
                wanted_ext_cmd = resolve_ext_solo_cmd(ext_neb_solo_cmd, sc->host, sc->port, sc->use_tls);
            }
        } else {
            wanted_ext_cmd = ext_neb_cmd;
        }
        if (!ext_disabled_fallback && !wanted_ext_cmd.empty() && !smart_dual_file.empty() && job.is_combined) {
            if (!pearl_pause(job.height)) {
                sd_mining_neb = false;
                sd_mining_solo = false;
                fprintf(stderr, "[SWITCH] ABORT EXT NEB on h=%u: PeakMiner pause failed -> keeping Pearl\n", job.height);
                fflush(stderr);
                sleep_ms(500);
                continue;
            }
            if (!ext_neb_start(wanted_ext_cmd)) {
                ext_fail_streak++;
                if (ext_fail_streak >= 3) {
                    ext_disabled_fallback = true;
                    fprintf(stderr, "[EXT] Failed to start 3 times -> falling back to native PQminer GPU engine!\n");
                    fflush(stderr);
                } else {
                    pearl_resume(job.height);
                    sleep_ms(1000);
                }
                continue;
            }

            auto ext_block_start = std::chrono::steady_clock::now();
            auto last_ext_poll = ext_block_start;
            NebJob cur_watch = job;
            uint64_t watch_gen = job.gen;
            uint64_t watch_solo_gen = seen_solo_gen;
            bool aborted_for_switch = false;

            while (!g_stop.load() && ext_neb_running()) {
                {
                    std::unique_lock<std::mutex> lk(st.job_mu);
                    st.job_cv.wait_for(lk, std::chrono::seconds(1), [&]() {
                        return g_stop.load() ||
                               st.job_gen.load() != watch_gen ||
                               st.solo_job_gen.load() != watch_solo_gen;
                    });
                }
                if (g_stop.load()) break;

                auto tnow = std::chrono::steady_clock::now();
                bool block_changed = (st.job_gen.load() != watch_gen);
                bool solo_changed = (st.solo_job_gen.load() != watch_solo_gen);
                if (solo_changed) {
                    watch_solo_gen = st.solo_job_gen.load();
                }

                if (block_changed) {
                    uint32_t prev_h = cur_watch.height;
                    {
                        std::lock_guard<std::mutex> lk(st.job_mu);
                        cur_watch = st.cur_job;
                        watch_gen = cur_watch.gen;
                    }
                    if (cur_watch.height != prev_h) {
                        ext_block_start = tnow;
                    }
                    refresh_models_and_eff(cur_watch);
                }
                if (std::chrono::duration<double>(tnow - sd_last_reload).count() >= 10.0) {
                    reload_smart_dual_cfg(smart_dual_file, sd_cfg);
                    sd_eff_est = eff_calib.apply(ext_pps_avail, sd_M0, raw_eff_est, sd_cfg.light_m0_max);
                    sd_solo_eff_est = eff_calib.apply(ext_solo_avail, sd_M0, raw_eff_est, sd_cfg.light_m0_max);
                    sd_last_reload = tnow;
                }

                double blk_elapsed = std::chrono::duration<double>(tnow - ext_block_start).count();
                if (ext_neb_api_port > 0 && blk_elapsed >= 18.0 &&
                    std::chrono::duration<double>(tnow - last_ext_poll).count() >= 20.0) {
                    last_ext_poll = tnow;
                    double live_mhs = 0.0;
                    if (ext_neb_read_mhs(ext_neb_api_port, live_mhs)) {
                        double new_f = eff_calib.update(true, sd_M0, raw_eff_est, live_mhs, calib_path, sd_cfg.light_m0_max);
                        sd_eff_est = eff_calib.apply(ext_pps_avail, sd_M0, raw_eff_est, sd_cfg.light_m0_max);
                        sd_solo_eff_est = eff_calib.apply(ext_solo_avail, sd_M0, raw_eff_est, sd_cfg.light_m0_max);
                        printf("[EXT] h=%u M0=%u live=%.1f MH/s (raw=%.1f calib=%.3f est=%.1f)\n",
                               cur_watch.height, sd_M0, live_mhs, raw_eff_est, new_f, sd_eff_est);
                        fflush(stdout);
                        ext_fail_streak = 0;
                    }
                }

                if (block_changed || solo_changed ||
                    std::chrono::duration<double>(tnow - sd_last_reload).count() < 1.5) {
                    NebJob eval_solo_snap;
                    DualEval de_now = eval_dual(cur_watch, &eval_solo_snap, &n11_ts);
                    if (de_now.choice == DualChoice::HOLD_PEARL) {
                        sd_mining_neb = false;
                        sd_mining_solo = false;
                        ext_neb_stop();
                        pearl_resume(cur_watch.height);
                        printf("[SMART] h=%u M0=%u diff=%.1fG pps=$%.2f/d vs prl=$%.2f/d -> EXIT EXT NEB, RESUME PEARL\n",
                               cur_watch.height, sd_M0, cur_watch.net_diff_gh, de_now.pps_usd_day, sd_cfg.prl_usd_day);
                        fflush(stdout);
                        aborted_for_switch = true;
                        break;
                    }
                    std::string next_cmd;
                    if (de_now.choice == DualChoice::MINE_LATE_SOLO && !ext_neb_solo_cmd.empty() &&
                        eval_solo_snap.conn_idx >= 0 && eval_solo_snap.conn_idx < (int)st.conns.size()) {
                        const auto &sc = st.conns[eval_solo_snap.conn_idx];
                        next_cmd = resolve_ext_solo_cmd(ext_neb_solo_cmd, sc->host, sc->port, sc->use_tls);
                    } else if (de_now.choice == DualChoice::MINE_PPS) {
                        next_cmd = ext_neb_cmd;
                    }
                    if (de_now.choice != chosen_mode || next_cmd != wanted_ext_cmd) {
                        if (next_cmd != wanted_ext_cmd) {
                            ext_neb_stop();
                        }
                        aborted_for_switch = true;
                        break;
                    }
                }
            }
            if (!aborted_for_switch && !g_stop.load()) {
                // External backend exited unexpectedly
                ext_fail_streak++;
                fprintf(stderr, "[EXT] Backend exited unexpectedly (streak=%d)\n", ext_fail_streak);
                fflush(stderr);
                if (ext_fail_streak >= 3) {
                    ext_disabled_fallback = true;
                    fprintf(stderr, "[EXT] Too many exits -> falling back to native PQminer GPU engine!\n");
                    fflush(stderr);
                } else {
                    sleep_ms(1000);
                }
            }
            continue;
        }

        // Ensure external backend is stopped before native GPU engine runs
        ext_neb_stop();

        if (chosen_mode == DualChoice::MINE_LATE_SOLO) {
            uint8_t sp0[13000], sp1[13000];
            if (st.models.get(solo_snap.comb_slots[0], solo_snap.wh_comb[0], sp0) &&
                st.models.get(solo_snap.comb_slots[1], solo_snap.wh_comb[1], sp1)) {
                memcpy(packed0, sp0, 13000);
                memcpy(packed1, sp1, 13000);
                active_job = std::move(solo_snap);
                use_solo_job = true;
                st.mining_solo_active.store(true);
            } else {
                continue;
            }
        }

        if (!pearl_pause(active_job.height)) {
            st.mining_solo_active.store(false);
            sd_mining_neb = false;
            sd_mining_solo = false;
            fprintf(stderr, "[SWITCH] ABORT NEB on h=%u: PeakMiner pause failed -> keeping Pearl (zero GPU contention)\n", active_job.height);
            fflush(stderr);
            sleep_ms(500);
            continue;
        }

        auto yield_on_build_fail = [&](const char *reason, double rc) {
            st.mining_solo_active.store(false);
            sd_mining_neb = false;
            sd_mining_solo = false;
            fprintf(stderr, "[BUILD] ERROR: %s (rc=%.1f) on h=%u job=%s -> resuming Pearl & yielding job\n",
                    reason, rc, active_job.height, active_job.job_id.c_str());
            fflush(stderr);
            {
                std::lock_guard<std::mutex> lk(st.job_mu);
                if (use_solo_job) {
                    st.conns[active_job.conn_idx]->conn_solo_valid.store(false);
                } else {
                    if (st.job_gen.load() == active_job.gen) st.mine_active.store(false);
                }
            }
            pearl_resume(active_job.height);
            sleep_ms(50);
        };

        CombinedStrategy active_strat = COMB_SINGLE_SLOT1;
        if (active_job.is_combined) {
            // 1) Build lightweight GPU-Direct gradients FIRST (~5ms + ~1.6ms), zero wasted D_PAIR!
            uint32_t M0 = 0, M1 = 0;
            double ms0 = comb_build_slot_gpu(eng, 0, packed0, active_job.wh_comb[0], false, &M0);
            if (ms0 < 0.0) { yield_on_build_fail("comb_build_slot_gpu(slot0)", ms0); continue; }
            double ms1 = comb_build_slot_gpu(eng, 1, packed1, active_job.wh_comb[1], false, &M1);
            if (ms1 < 0.0) { yield_on_build_fail("comb_build_slot_gpu(slot1)", ms1); continue; }
            // 2) Resolve best strategy from actual (M0, M1)
            active_strat = comb_resolve_strategy(eng, req_strategy);
            // 3) Lazily build D_PAIR ONLY if the resolved strategy benefits from it!
            const bool need_p0 = (active_strat == COMB_HYBRID_K4_K2 || active_strat == COMB_HYBRID_K3_K2 ||
                                  active_strat == COMB_LUT_K2_K2    || active_strat == COMB_CROSS_L ||
                                  active_strat == COMB_HYBRID_K2_K4 || active_strat == COMB_LUT_K2_K3 ||
                                  active_strat == COMB_HYBRID_K3_K3 || active_strat == COMB_HYBRID_K4_K3 ||
                                  active_strat == COMB_CROSS_43     || active_strat == COMB_IE3_M0_LUT3);
            const bool need_p1 = (active_strat == COMB_HYBRID_K4_K2 || active_strat == COMB_HYBRID_K3_K2 ||
                                  active_strat == COMB_LUT_K2_K2    || active_strat == COMB_CROSS_L ||
                                  active_strat == COMB_HYBRID_K2_K4 || active_strat == COMB_LUT_K2_K3 ||
                                  active_strat == COMB_HYBRID_K3_K3 || active_strat == COMB_HYBRID_K4_K3 ||
                                  active_strat == COMB_CROSS_43     || active_strat == COMB_IE3_M0_LUT3 ||
                                  active_strat == COMB_HONEST);
            if (need_p0) {
                double p0 = comb_build_slot_gpu(eng, 0, packed0, active_job.wh_comb[0], true, &M0);
                if (p0 < 0.0) { yield_on_build_fail("comb_build_slot_gpu(slot0 pair)", p0); continue; }
                if (p0 > 0.0) ms0 += p0;
            }
            if (need_p1) {
                double p1 = comb_build_slot_gpu(eng, 1, packed1, active_job.wh_comb[1], true, &M1);
                if (p1 < 0.0) { yield_on_build_fail("comb_build_slot_gpu(slot1 pair)", p1); continue; }
                if (p1 > 0.0) ms1 += p1;
            }
            if (ms0 > 0.0 || ms1 > 0.0) {
                printf("[BUILD%s] h=%u Slot0=%.2fms (M0=%u) Slot1=%.2fms (M1=%u) | strategy=%s\n",
                       use_solo_job ? " SOLO" : "",
                       active_job.height, ms0, M0, ms1, M1, comb_strategy_name(active_strat));
                fflush(stdout);
            }
        } else {
            uint32_t M1 = 0;
            double ms1 = comb_build_slot_gpu(eng, 1, packed1, active_job.wh_single, true, &M1);
            if (ms1 < 0.0) { yield_on_build_fail("comb_build_slot_gpu(pre-fork slot1)", ms1); continue; }
            if (ms1 > 0.0) {
                printf("[BUILD] Pre-fork Slot1=%.2fms (M1=%u)\n", ms1, M1);
                fflush(stdout);
            }
        }

        uint32_t batch = user_batch;
        if (batch == 0) {
            switch (active_strat) {
                case COMB_HONEST:       batch = 524288u;   break;
                case COMB_HYBRID_K4_K2: batch = 134217728u; break;
                case COMB_CROSS_L:      batch = 134217728u; break;
                case COMB_HYBRID_K2_K4: batch = 33554432u; break;
                case COMB_HYBRID_K3_K2: batch = 33554432u; break;
                case COMB_HYBRID_K4_K1: batch = 33554432u; break;
                case COMB_LUT_K2_K2:    batch = 33554432u; break;
                case COMB_LUT_K2_K3:    batch = 268435456u; break;
                case COMB_HYBRID_K3_K3: batch = 67108864u; break;
                case COMB_HYBRID_K4_K3: batch = 67108864u; break;
                case COMB_CROSS_43:     batch = 67108864u; break;
                case COMB_IE3_M0_LUT3:  batch = 134217728u; break;
                case COMB_LUT_K1_K1:    batch = 268435456u; break;
                default:                batch = 33554432u; break;
            }
        }

        uint64_t next_nonce = 0;
        std::vector<uint8_t> ex2(active_job.ex2_size, 0);
        uint8_t hdr80[80];
        auto roll_hdr = [&]() {
            uint64_t ec = ex2_counter++;
            for (uint32_t b = 0; b < active_job.ex2_size && b < 8; ++b) ex2[b] = (uint8_t)((ec >> (8 * b)) & 0xFFu);
            build_neb_header80(active_job, active_job.ex1, ex2, active_job.time_start, hdr80);
            comb_set_job(eng, hdr80, active_job.target_le);
            next_nonce = 0;
        };

        comb_set_abort(eng, 0u);
        roll_hdr();
        std::vector<uint32_t> hits;
        auto native_block_start = std::chrono::steady_clock::now();
        uint64_t blk_eval = 0;

        auto active_job_alive = [&]() -> bool {
            if (g_stop.load()) return false;
            if (use_solo_job) {
                auto &sc = *st.conns[active_job.conn_idx];
                return sc.conn_solo_valid.load() &&
                       sc.conn_solo_gen.load() == active_job.gen &&
                       st.last_seen_height_atomic.load() <= active_job.height;
            }
            return st.mine_active.load() && st.job_gen.load() == active_job.gen;
        };

        while (active_job_alive()) {
            if (active_job.expiry > 0 && (uint64_t)std::time(nullptr) >= (uint64_t)active_job.expiry) {
                std::lock_guard<std::mutex> lk(st.job_mu);
                if (use_solo_job) {
                    auto &sc = *st.conns[active_job.conn_idx];
                    if (sc.conn_solo_gen.load() == active_job.gen) {
                        sc.has_solo_job = false;
                        sc.conn_solo_valid.store(false);
                        if (st.active_solo_conn == active_job.conn_idx) {
                            st.solo_job_valid.store(false);
                            st.active_solo_conn = -1;
                        }
                        printf("[JOB SOLO] Job %s h=%u expired (exp=%u) -> yielding solo slot\n",
                               active_job.job_id.c_str(), active_job.height, active_job.expiry);
                        fflush(stdout);
                    }
                } else if (st.job_gen.load() == active_job.gen) {
                    st.mine_active.store(false);
                    if (st.active_conn == active_job.conn_idx) st.active_conn = -1;
                    printf("[JOB] Job %s h=%u expired (exp=%u) -> yielding GPU\n",
                           active_job.job_id.c_str(), active_job.height, active_job.expiry);
                    fflush(stdout);
                }
                break;
            }
            if (!smart_dual_file.empty() && active_job.is_combined) {
                auto tnow = std::chrono::steady_clock::now();
                const bool solo_changed = (st.solo_job_gen.load() != seen_solo_gen);
                if (solo_changed || std::chrono::duration<double>(tnow - sd_last_reload).count() >= 15.0) {
                    if (!solo_changed) {
                        reload_smart_dual_cfg(smart_dual_file, sd_cfg);
                        sd_last_reload = tnow;
                    }
                    DualEval de = eval_dual(job, nullptr, nullptr);
                    if (de.choice == DualChoice::HOLD_PEARL) {
                        sd_mining_neb = false;
                        sd_mining_solo = false;
                        comb_gpu_sync(eng);
                        pearl_resume(active_job.height);
                        printf("[SMART] h=%u market update: pps=$%.2f/d solo=$%.2f/d vs prl=$%.2f/d*%.2f (en=%d) -> EXIT NEB, RESUME PEARL\n",
                               active_job.height, de.pps_usd_day, de.solo_usd_day, sd_cfg.prl_usd_day,
                               sd_cfg.exit_edge, sd_cfg.enabled ? 1 : 0);
                        fflush(stdout);
                        break;
                    }
                    if (!use_solo_job && de.choice == DualChoice::MINE_LATE_SOLO) {
                        printf("[SMART] h=%u late=%u solo=$%.2f/d > pps=$%.2f/d -> SWITCH PPS TO LATE SOLO\n",
                               active_job.height, de.late_shift, de.solo_usd_day, de.pps_usd_day);
                        fflush(stdout);
                        comb_gpu_sync(eng);
                        break;
                    }
                    if (use_solo_job && de.choice == DualChoice::MINE_PPS) {
                        sd_mining_solo = false;
                        comb_gpu_sync(eng);
                        break;
                    }
                }
            }
            if (next_nonce + batch > 0x100000000ull) roll_hdr();
            uint64_t ev = 0;
            uint64_t sc = comb_mine_batch(eng, active_strat, (uint32_t)next_nonce, batch, hits, &ev);
            next_nonce += sc;
            stat_scan += sc;
            stat_eval += ev;
            blk_eval += ev;

            if (!hits.empty() && active_job_alive()) {
                std::lock_guard<std::mutex> lk(sub_mu);
                while (!sub_q.empty() && (sub_q.front().is_late_solo != use_solo_job || sub_q.front().job_gen != active_job.gen)) {
                    sub_q.pop_front();
                }
                for (uint32_t hn : hits) {
                    if (sub_q.size() >= 64u) break;
                    PendingShare ps;
                    ps.conn_idx = active_job.conn_idx;
                    ps.is_late_solo = use_solo_job;
                    ps.proto = active_job.proto;
                    ps.conn_epoch = active_job.conn_epoch;
                    ps.job_gen = active_job.gen;
                    ps.expiry = active_job.expiry;
                    ps.is_combined = active_job.is_combined;
                    ps.single_slot = active_job.single_slot;
                    ps.height = active_job.height;
                    ps.job_id = active_job.job_id;
                    ps.pool_diff_gh = active_job.pool_diff_gh;
                    ps.ntime = active_job.time_start;
                    ps.ex2 = ex2;
                    if (active_job.is_combined) {
                        memcpy(ps.wh0, active_job.wh_comb[0], 32);
                        memcpy(ps.wh1, active_job.wh_comb[1], 32);
                    } else {
                        memcpy(ps.wh1, active_job.wh_single, 32);
                    }
                    memcpy(ps.hdr80, hdr80, 80);
                    memcpy(ps.target_le, active_job.target_le, 32);
                    ps.hit_nonce = hn;
                    sub_q.push_back(std::move(ps));
                }
                sub_cv.notify_one();
            }

            auto now = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(now - last_stat_t).count();
            if (dt >= 10.0) {
                printf("[STATS%s] h=%u mode=%s | raw=%.1f MH/s | EFF=%.2f MH/s | A=%llu R=%llu\n",
                       use_solo_job ? " SOLO" : "",
                       active_job.height, comb_strategy_name(active_strat),
                       (double)stat_scan / dt / 1e6,
                       (double)stat_eval / dt / 1e6,
                       (unsigned long long)st.shares_accepted.load(),
                       (unsigned long long)st.shares_rejected.load());
                fflush(stdout);
                stat_scan = 0; stat_eval = 0; last_stat_t = now;
            }
        }
        st.mining_solo_active.store(false);
        comb_gpu_sync(eng);
        double blk_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - native_block_start).count();
        if (!smart_dual_file.empty() && active_job.is_combined && blk_sec >= 15.0 && blk_eval > 0 && raw_eff_est > 10.0) {
            double meas_mhs = (double)blk_eval / blk_sec / 1e6;
            eff_calib.update(false, sd_M0, raw_eff_est, meas_mhs, calib_path, sd_cfg.light_m0_max);
        }
    }

    ext_neb_stop();

    pearl_resume();
    pearl_stop_child();
    g_eng_for_abort.store(nullptr);
    sub_cv.notify_all();
    if (verify_thr.joinable()) verify_thr.join();
    for (auto &t : stratum_thrs) if (t.joinable()) t.join();
#ifndef _WIN32
    SSL_CTX_free(ssl_ctx);
#else
    WSACleanup();
#endif
    comb_destroy(eng);
    return g_fatal_exit.load();
}
