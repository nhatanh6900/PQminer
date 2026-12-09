#include "control_server.h"
#include "nvml_monitor.h"
#include "pearl_blake3.h"
#include "pearl_core.h"
#include "pearl_gpu.h"
#include "stratum_client.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace pearl;

static constexpr const char *APP_VERSION = "pqminer-v3-hop/1.0.0";

// -----------------------------------------------------------------------------
// Global signal hooks (async-signal-safe)
// -----------------------------------------------------------------------------
static std::atomic<bool> g_stop{false};
static ControlServer *g_ctl_for_sig = nullptr;

static void on_sig_term(int) {
    g_stop.store(true);
}
static void on_sig_usr1(int) {
    if (g_ctl_for_sig) g_ctl_for_sig->notify_signal_pause();
}
static void on_sig_usr2(int) {
    if (g_ctl_for_sig) g_ctl_for_sig->notify_signal_resume();
}

// -----------------------------------------------------------------------------
// Logger (stdout + optional -f log file)
// -----------------------------------------------------------------------------
class Logger {
public:
    void set_file(const std::string &path) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!path.empty()) {
            file_.open(path, std::ios::out | std::ios::app);
        }
    }

    void log(const std::string &level, const std::string &msg) {
        auto now = std::time(nullptr);
        struct tm tm_buf{};
        localtime_r(&now, &tm_buf);
        char ts[32];
        std::strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", &tm_buf);
        std::string line = std::string(ts) + "  " + level + " " + msg + "\n";

        std::lock_guard<std::mutex> lk(mtx_);
        std::fwrite(line.data(), 1, line.size(), stdout);
        std::fflush(stdout);
        if (file_.is_open()) {
            file_.write(line.data(), static_cast<std::streamsize>(line.size()));
            file_.flush();
        }
    }

private:
    std::mutex mtx_;
    std::ofstream file_;
};

// -----------------------------------------------------------------------------
// CLI options (native + 100% drop-in PeakMiner compatibility)
// -----------------------------------------------------------------------------
struct CliOptions {
    std::vector<std::string> pools;
    std::string user;
    std::string pass = "x";
    std::vector<int> gpus = {0};
    uint16_t api_port = 12001;
    std::string api_key;
    std::string ctl_sock = "/tmp/pqminer-v3-hop.sock";
    std::string log_file;
    int report_interval_s = 15;
    int opt_k = 0;
    int opt_m = 0;
    int opt_n = 0;
    int force_backend = -1; // -1=auto, 0=sm120, 1=sm80, 2=sm75
    bool tls_insecure = false;
    bool start_paused = false;
    bool drop_stale = true;
    bool abort_on_new_job = true;
    bool blocking_sync = true;
    int l2_persist_mode = -1; // -1=auto, 0=off, 1=on
    bool skip_startup_gate = false;
    bool bench = false;
    double bench_secs = 10.0;
    bool self_test = false;
    bool gpu_test = false;
    bool hop_test = false;
    int hop_cycles = 10;
    bool show_help = false;
    bool show_version = false;
};

static void print_help() {
    std::printf(
        "%s — Ultra-Low-Latency Hopping Pearl v3 Miner (0%% dev fee, multi-arch sm_75/86/89/120a)\n"
        "\nUsage:\n"
        "  pqminer-v3-hop -o stratum+ssl://sg.pearl.herominers.com:1200 -u <WALLET.WORKER> [options]\n"
        "\nPool & Worker Options (PeakMiner-compatible aliases in parentheses):\n"
        "  --pool, -o <url>          Pool URL (repeatable for failover; stratum+ssl:// or stratum+tcp://)\n"
        "  --user, -u <wallet.wrk>   Wallet address (.worker optional)\n"
        "  --pass, -p <pass>         Pool password (default: x)\n"
        "  --gpu, -d <ids>           Comma-separated CUDA device IDs (default: 0)\n"
        "  --interval, -i <sec>      Hashrate print interval in seconds (default: 15)\n"
        "  --log-file, -f <path>     Also append logs to file\n"
        "  --tls-insecure            Skip TLS certificate verification\n"
        "  -c <coin>, --keepalive, --no-color, --no-tips   Accepted for PeakMiner drop-in compatibility\n"
        "\nHopping Control Plane Options:\n"
        "  --api-port, -a <port>     Local HTTP API on 127.0.0.1:<port> (default: 12001; 0 disables)\n"
        "                            Endpoints: GET /summary, POST /pause, POST /resume,\n"
        "                                       POST /control/pause, POST /control/resume\n"
        "  --api-key <key>           Optional X-API-Key required for HTTP pause/resume\n"
        "  --ctl-sock <path>         Unix domain socket control path (default: /tmp/pqminer-v3-hop.sock; \"none\" disables)\n"
        "                            Commands: PAUSE, RESUME, SUMMARY, STATUS, PING\n"
        "  --start-paused            Connect & keep Stratum warm, start with GPU paused until RESUME\n"
        "  --no-abort-on-new-job     Finish current GEMM before switching on new block\n"
        "  POSIX Signals:            SIGUSR1 = instant clean pause, SIGUSR2 = instant resume\n"
        "\nTuning & Diagnostics:\n"
        "  --k <2048|4096|8192|16384> Override common dimension k\n"
        "  --m <rows>                Override search matrix A rows (logicalM = searchM + 1)\n"
        "  --n <cols>                Override matrix B rows\n"
        "  --backend <auto|sm120|sm80|sm75>  Force CUDA kernel backend\n"
        "  --sync-mode <blocking|adaptive>   CUDA host sync mode (default: blocking for ~0%% CPU)\n"
        "  --no-l2-persist           Disable sm_80+ L2 persistence pinning for A'\n"
        "  --l2-persist              Force-enable sm_80+ L2 persistence pinning for A'\n"
        "  --skip-startup-gate       Skip golden-vector GPU-vs-CPU parity gate at startup\n"
        "  --bench [--seconds N]     Offline throughput benchmark (no pool)\n"
        "  --hop-test [--cycles N]   Measure real zero-copy GPU pause/resume latency\n"
        "  --self-test               Run CPU crypto/Merkle/verifier self-test\n"
        "  --gpu-test                Run GPU-vs-CPU parity & immediate d_abort test\n"
        "  --version, --help\n",
        APP_VERSION);
}

static bool parse_gpu_list(const std::string &s, std::vector<int> &out, std::string &err) {
    out.clear();
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        try {
            size_t idx = 0;
            int id = std::stoi(tok, &idx);
            if (idx != tok.size() || id < 0) {
                err = "invalid GPU id: " + tok;
                return false;
            }
            out.push_back(id);
        } catch (...) {
            err = "invalid GPU id: " + tok;
            return false;
        }
    }
    if (out.empty()) out.push_back(0);
    return true;
}

static bool parse_int_checked(const std::string &opt_name, const std::string &s, int &out,
                              int min_val, int max_val, std::string &err) {
    try {
        size_t idx = 0;
        long long v = std::stoll(s, &idx);
        if (idx != s.size() || v < min_val || v > max_val) {
            err = "invalid value for " + opt_name + ": " + s;
            return false;
        }
        out = static_cast<int>(v);
        return true;
    } catch (...) {
        err = "invalid integer for " + opt_name + ": " + s;
        return false;
    }
}

static bool parse_cli(int argc, char **argv, CliOptions &opt, std::string &err) {
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto need_val = [&](std::string &v) -> bool {
            if (i + 1 >= argc) { err = "missing value for " + a; return false; }
            v = argv[++i];
            return true;
        };
        std::string v;
        int iv = 0;
        if (a == "--help" || a == "-h") opt.show_help = true;
        else if (a == "--version" || a == "-V") opt.show_version = true;
        else if (a == "--pool" || a == "-o") { if (!need_val(v)) return false; opt.pools.push_back(v); }
        else if (a == "--user" || a == "-u") { if (!need_val(v)) return false; opt.user = v; }
        else if (a == "--pass" || a == "-p") { if (!need_val(v)) return false; opt.pass = v; }
        else if (a == "--gpu" || a == "-d") {
            if (!need_val(v) || !parse_gpu_list(v, opt.gpus, err)) return false;
        }
        else if (a == "--api-port" || a == "-a") {
            if (!need_val(v) || !parse_int_checked(a, v, iv, 0, 65535, err)) return false;
            opt.api_port = static_cast<uint16_t>(iv);
        }
        else if (a == "--api-key") { if (!need_val(v)) return false; opt.api_key = v; }
        else if (a == "--ctl-sock") { if (!need_val(v)) return false; opt.ctl_sock = (v == "none" || v == "off") ? "" : v; }
        else if (a == "--log-file" || a == "-f") { if (!need_val(v)) return false; opt.log_file = v; }
        else if (a == "--interval" || a == "-i") {
            if (!need_val(v) || !parse_int_checked(a, v, iv, 1, 86400, err)) return false;
            opt.report_interval_s = iv;
        }
        else if (a == "--k") {
            if (!need_val(v) || !parse_int_checked(a, v, iv, 1, 65536, err)) return false;
            opt.opt_k = iv;
        }
        else if (a == "--m") {
            if (!need_val(v) || !parse_int_checked(a, v, iv, 1, 16777216, err)) return false;
            opt.opt_m = iv;
        }
        else if (a == "--n") {
            if (!need_val(v) || !parse_int_checked(a, v, iv, 1, 16777216, err)) return false;
            opt.opt_n = iv;
        }
        else if (a == "--backend") {
            if (!need_val(v)) return false;
            if (v == "auto") opt.force_backend = -1;
            else if (v == "sm120" || v == "0") opt.force_backend = 0;
            else if (v == "sm80" || v == "sm86" || v == "sm89" || v == "1") opt.force_backend = 1;
            else if (v == "sm75" || v == "2") opt.force_backend = 2;
            else { err = "unknown --backend: " + v; return false; }
        }
        else if (a == "--tls-insecure") opt.tls_insecure = true;
        else if (a == "--start-paused") opt.start_paused = true;
        else if (a == "--no-drop-stale") opt.drop_stale = false;
        else if (a == "--no-abort-on-new-job") opt.abort_on_new_job = false;
        else if (a == "--no-l2-persist") opt.l2_persist_mode = 0;
        else if (a == "--l2-persist") opt.l2_persist_mode = 1;
        else if (a == "--skip-startup-gate") opt.skip_startup_gate = true;
        else if (a == "--sync-mode") {
            if (!need_val(v)) return false;
            if (v == "blocking") opt.blocking_sync = true;
            else if (v == "adaptive" || v == "spin") opt.blocking_sync = false;
            else { err = "unknown --sync-mode: " + v; return false; }
        }
        else if (a == "--bench") opt.bench = true;
        else if (a == "--seconds") {
            if (!need_val(v)) return false;
            try {
                size_t idx = 0;
                double d = std::stod(v, &idx);
                if (idx != v.size() || !(d > 0.0) || d > 86400.0) { err = "invalid --seconds: " + v; return false; }
                opt.bench_secs = d;
            } catch (...) { err = "invalid --seconds: " + v; return false; }
        }
        else if (a == "--self-test") opt.self_test = true;
        else if (a == "--gpu-test") opt.gpu_test = true;
        else if (a == "--hop-test") opt.hop_test = true;
        else if (a == "--cycles") {
            if (!need_val(v) || !parse_int_checked(a, v, iv, 1, 100000, err)) return false;
            opt.hop_cycles = iv;
        }
        // PeakMiner drop-in compatibility flags
        else if (a == "-c" || a == "--coin") { if (!need_val(v)) return false; /* pearl */ }
        else if (a == "--keepalive" || a == "--no-color" || a == "--no-tips") { /* always on / clean */ }
        else {
            err = "unknown option: " + a;
            return false;
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// Built-in CPU self-test (matches PQMiner PearlSelfTest.cs vectors)
// -----------------------------------------------------------------------------
static bool run_cpu_self_test() {
    int fails = 0;
    auto check = [&](bool ok, const std::string &what) {
        if (!ok) {
            fails++;
            std::fprintf(stderr, "[SELF-TEST FAIL] %s\n", what.c_str());
        }
    };

    const uint8_t *key = reinterpret_cast<const uint8_t *>("whats the Elvish word for friend");
    struct Vec { size_t len; const char *h; const char *kh; };
    const Vec vecs[] = {
        {0, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262", "92b2b75604ed3c761f9d6f62392c8a9227ad0ea3f09573e783f1498a4ed60d26"},
        {1, "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213", "6d7878dfff2f485635d39013278ae14f1454b8c0a3a2d34bc1ab38228a80c95b"},
        {64, "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98", "ba8ced36f327700d213f120b1a207a3b8c04330528586f414d09f2f7d9ccb7e6"},
        {1024, "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7", "75c46f6f3d9eb4f55ecaaee480db732e6c2105546f1e675003687c31719c7ba4"},
        {3072, "b98cb0ff3623be03326b373de6b9095218513e64f1ee2edd2525c7ad1e5cffd2", "044a0e7b172a312dc02a4c9a818c036ffa2776368d7f528268d2e6b5df191770"},
        {7169, "a003fc7a51754a9b3c7fae0367ab3d782dccf28855a03d435f8cfe74605e7817", "ed9b1a922c046fdb3d423ae34e143b05ca1bf28b710432857bf738bcedbfa511"},
    };
    for (const auto &v : vecs) {
        std::vector<uint8_t> in(v.len);
        for (size_t i = 0; i < v.len; i++) in[i] = static_cast<uint8_t>(i % 251);
        auto h = b3_hash(in.data(), in.size());
        auto kh = b3_hash(in.data(), in.size(), key);
        check(hex_encode(h.data(), 32) == v.h, "blake3 len " + std::to_string(v.len));
        check(hex_encode(kh.data(), 32) == v.kh, "blake3 keyed len " + std::to_string(v.len));
    }

    check(hex_encode(PearlPow::seed_salt_a().data(), 32) ==
          "8249406ca0ed15169616f692fcf076f892dbdb2a7023b852f0d47719c390017b", "SEED_SALT_A");
    check(hex_encode(PearlPow::seed_salt_b().data(), 32) ==
          "11300632ec6301ca2be2af718b3f4d4f1ae9c63988e8cc044844301d71b89aa9", "SEED_SALT_B");

    std::array<uint8_t, 32> jk{}, ha{}, hb{};
    jk.fill(0x11); ha.fill(0xAA); hb.fill(0xBB);
    auto [sb, sa] = PearlPow::commitments(jk, ha, hb, 192, 320, true);
    check(hex_encode(sb.data(), 32) == "60ed9b73c5a9599b200b6cd563e7f0d5d9a67d2402d85fd4ef966c580080d0e5", "salted b_seed");
    check(hex_encode(sa.data(), 32) == "301784168005ec833ab0aa60006f7fe7faaa95307d8c1fc6819b2ffdd717eccf", "salted a_seed");

    if (fails == 0) {
        std::printf("[SELF-TEST] PASS: BLAKE3 vectors + Pearl v3 salts + commitment chain verified.\n");
        return true;
    }
    return false;
}

// -----------------------------------------------------------------------------
// Hopping Miner Orchestrator (multi-GPU + instant zero-copy pause/resume)
// -----------------------------------------------------------------------------
struct GpuSlotState {
    int device_id = 0;
    GpuInfo info;
    GpuProfile prof;
    std::unique_ptr<PearlGpu> gpu;

    std::atomic<bool> idle{true};
    std::atomic<uint64_t> hw_errors{0};
    std::atomic<uint64_t> total_macs{0};

    // Sliding window hashrate (15s)
    std::mutex rate_mtx;
    struct Sample { std::chrono::steady_clock::time_point t; uint64_t macs; };
    std::vector<Sample> samples;
    double current_ths = 0.0;

    void record_macs(uint64_t macs) {
        total_macs.fetch_add(macs);
        auto now = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lk(rate_mtx);
        samples.push_back({now, macs});
        auto cutoff = now - std::chrono::seconds(15);
        size_t drop = 0;
        while (drop < samples.size() && samples[drop].t < cutoff) drop++;
        if (drop > 0) samples.erase(samples.begin(), samples.begin() + static_cast<long>(drop));
        if (samples.size() >= 2) {
            double dt = std::chrono::duration<double>(samples.back().t - samples.front().t).count();
            uint64_t sum = 0;
            for (size_t i = 1; i < samples.size(); i++) sum += samples[i].macs;
            if (dt > 0.05) current_ths = static_cast<double>(sum) / (dt * 1e12);
        }
    }

    double hashrate_ths(bool paused) {
        if (paused) return 0.0;
        std::lock_guard<std::mutex> lk(rate_mtx);
        auto now = std::chrono::steady_clock::now();
        if (!samples.empty() && now - samples.back().t > std::chrono::seconds(10)) return 0.0;
        return current_ths;
    }
};

// -----------------------------------------------------------------------------
// Dedicated CPU Proof Verification & Submission Worker (off the GPU hot path!)
// -----------------------------------------------------------------------------
struct ProofTask {
    int device_id = 0;
    uint32_t tile_row = 0;
    uint32_t tile_col = 0;
    PlainProof proof;
    std::shared_ptr<const PearlJob> job;
    std::atomic<uint64_t> *hw_errors = nullptr;
};

class ProofWorker {
public:
    ProofWorker(StratumClient &stratum, Logger &logger)
        : stratum_(stratum), logger_(logger) {}
    ~ProofWorker() { stop(); }

    void start() {
        stop_.store(false);
        thread_ = std::thread(&ProofWorker::run, this);
    }

    void stop() {
        stop_.store(true);
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    void enqueue(ProofTask task) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            q_.push_back(std::move(task));
        }
        cv_.notify_one();
    }

private:
    void run() {
        while (true) {
            ProofTask task;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_.wait(lk, [&]() { return stop_.load() || !q_.empty(); });
                if (q_.empty()) {
                    if (stop_.load()) break;
                    continue;
                }
                task = std::move(q_.front());
                q_.erase(q_.begin());
            }
            if (!task.job) continue;
            U256 target_compact = task.job->target.compact_round_down();
            std::string verr = verify_plain_proof(task.job->header.data(), task.proof, target_compact, true);
            if (!verr.empty()) {
                if (task.hw_errors) task.hw_errors->fetch_add(1);
                logger_.log("ERROR", "GPU" + std::to_string(task.device_id) +
                            " tile (" + std::to_string(task.tile_row) + "," + std::to_string(task.tile_col) +
                            ") failed CPU verify: " + verr);
                continue;
            }
            auto raw = task.proof.serialize();
            logger_.log("INFO", "GPU" + std::to_string(task.device_id) + " share verified job=" + task.job->job_id +
                        " tile=(" + std::to_string(task.tile_row) + "," + std::to_string(task.tile_col) +
                        ") proof=" + std::to_string(raw.size() / 1024) + "KB");
            stratum_.submit_share(task.job, raw);
        }
    }

    StratumClient &stratum_;
    Logger &logger_;
    std::mutex mtx_;
    std::condition_variable cv_;
    std::vector<ProofTask> q_;
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

class HoppingCoordinator {
public:
    HoppingCoordinator(std::vector<std::unique_ptr<GpuSlotState>> &workers,
                       StratumClient &stratum,
                       NvmlMonitor &nvml,
                       Logger &logger,
                       bool start_paused)
        : workers_(workers),
          stratum_(stratum),
          nvml_(nvml),
          logger_(logger),
          paused_(start_paused),
          started_at_(std::chrono::steady_clock::now()) {
        if (start_paused) paused_since_ = started_at_;
    }

    bool is_paused() const { return paused_.load(std::memory_order_acquire); }

    // Called from ControlServer (HTTP / Unix socket / SIGUSR1)
    PauseReply request_pause() {
        std::lock_guard<std::mutex> op_lk(op_mtx_);
        auto t0 = std::chrono::steady_clock::now();
        PauseReply rep;
        rep.ok = true;
        rep.paused = true;

        if (paused_.load(std::memory_order_acquire)) {
            rep.count = pause_count_.load();
            rep.latency_us = 0;
            rep.note = "already_paused";
            return rep;
        }

        // 1. Set pause flag and fire zero-copy mapped d_abort on EVERY GPU simultaneously!
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            paused_.store(true, std::memory_order_release);
            for (auto &w : workers_) {
                if (w->gpu) w->gpu->set_abort(true);
            }
            paused_since_ = t0;
        }

        // 2. Wait for all GPU worker threads to finish draining (< 1ms typical!)
        bool all_idle = false;
        {
            std::unique_lock<std::mutex> lk(state_mtx_);
            all_idle = idle_cv_.wait_for(lk, std::chrono::milliseconds(500), [&]() {
                for (const auto &w : workers_) {
                    if (!w->idle.load(std::memory_order_acquire)) return false;
                }
                return true;
            });
        }

        auto t1 = std::chrono::steady_clock::now();
        int64_t lat_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
        uint64_t cnt = pause_count_.fetch_add(1) + 1;
        last_pause_us_.store(lat_us);
        int64_t prev_max = max_pause_us_.load();
        while (lat_us > prev_max && !max_pause_us_.compare_exchange_weak(prev_max, lat_us)) {}

        rep.ok = all_idle;
        rep.latency_us = lat_us;
        rep.count = cnt;
        if (!all_idle) {
            rep.note = "drain_timeout";
            logger_.log("ERROR", "[HOP] PAUSE drain timeout after " + std::to_string(lat_us) + " us");
            return rep;
        }
        char buf[128];
        std::snprintf(buf, sizeof(buf), "[HOP] PAUSED cleanly in %lld us (pause #%llu; Stratum TLS warm)",
                      static_cast<long long>(lat_us), static_cast<unsigned long long>(cnt));
        logger_.log("INFO", buf);
        return rep;
    }

    // Called from ControlServer (HTTP / Unix socket / SIGUSR2)
    PauseReply request_resume() {
        std::lock_guard<std::mutex> op_lk(op_mtx_);
        auto t0 = std::chrono::steady_clock::now();
        PauseReply rep;
        rep.ok = true;
        rep.paused = false;

        auto cur_job = stratum_.current_job();
        if (cur_job) {
            rep.job_id = cur_job->job_id;
            rep.height = cur_job->height;
        }

        if (!paused_.load(std::memory_order_acquire)) {
            rep.count = resume_count_.load();
            rep.latency_us = 0;
            rep.note = "already_running";
            return rep;
        }

        auto paused_dur = std::chrono::duration<double>(t0 - paused_since_).count();
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            total_paused_s_ += paused_dur;
            for (auto &w : workers_) {
                if (w->gpu) w->gpu->set_abort(false);
            }
            paused_.store(false, std::memory_order_release);
        }
        resume_cv_.notify_all();

        // Wait briefly for at least one worker to become active (if job exists)
        if (cur_job) {
            std::unique_lock<std::mutex> lk(state_mtx_);
            idle_cv_.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                for (const auto &w : workers_) {
                    if (!w->idle.load(std::memory_order_acquire)) return true;
                }
                return false;
            });
        }

        auto t1 = std::chrono::steady_clock::now();
        int64_t lat_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
        uint64_t cnt = resume_count_.fetch_add(1) + 1;
        last_resume_us_.store(lat_us);

        rep.latency_us = lat_us;
        rep.count = cnt;
        char buf[160];
        std::snprintf(buf, sizeof(buf), "[HOP] RESUMED cleanly in %lld us (resume #%llu; warm job=%s h=%lld)",
                      static_cast<long long>(lat_us), static_cast<unsigned long long>(cnt),
                      rep.job_id.empty() ? "none" : rep.job_id.c_str(),
                      static_cast<long long>(rep.height));
        logger_.log("INFO", buf);
        return rep;
    }

    void wait_while_paused(GpuSlotState &w) {
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            w.idle.store(true, std::memory_order_release);
        }
        idle_cv_.notify_all();

        std::unique_lock<std::mutex> lk(state_mtx_);
        resume_cv_.wait(lk, [&]() { return g_stop.load() || !paused_.load(std::memory_order_acquire); });
    }

    // Atomically claim GPU active state & clear d_abort ONLY if not paused/stopping.
    // Closes the TOCTOU window where request_pause() could return while set_job() or launch runs.
    bool try_enter_active(GpuSlotState &w) {
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            if (paused_.load(std::memory_order_acquire) || g_stop.load()) {
                w.idle.store(true, std::memory_order_release);
                idle_cv_.notify_all();
                return false;
            }
            if (w.gpu) w.gpu->set_abort(false);
            w.idle.store(false, std::memory_order_release);
        }
        idle_cv_.notify_all();
        return true;
    }

    void mark_idle(GpuSlotState &w, bool is_idle) {
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            w.idle.store(is_idle, std::memory_order_release);
        }
        idle_cv_.notify_all();
    }

    void wake_all_for_stop() {
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            for (auto &w : workers_) {
                if (w->gpu) w->gpu->set_abort(true);
            }
        }
        resume_cv_.notify_all();
        idle_cv_.notify_all();
    }

    bool clear_abort_if_running(GpuSlotState &w) {
        std::lock_guard<std::mutex> lk(state_mtx_);
        if (paused_.load(std::memory_order_acquire) || g_stop.load()) return false;
        if (w.gpu) w.gpu->set_abort(false);
        return true;
    }

    void pulse_abort_for_new_job() {
        std::lock_guard<std::mutex> lk(state_mtx_);
        if (!paused_.load(std::memory_order_acquire)) {
            for (auto &w : workers_) {
                if (w->gpu) w->gpu->set_abort(true);
            }
        }
    }

    std::string build_summary_json() {
        auto now = std::chrono::steady_clock::now();
        double uptime_s = std::chrono::duration<double>(now - started_at_).count();
        bool p = is_paused();
        auto st = stratum_.stats();
        auto job = stratum_.current_job();

        double total_ths = 0.0;
        uint64_t total_hw = 0;
        for (auto &w : workers_) {
            total_ths += w->hashrate_ths(p);
            total_hw += w->hw_errors.load();
        }

        double paused_s = 0.0;
        {
            std::lock_guard<std::mutex> lk(state_mtx_);
            paused_s = total_paused_s_ + (p ? std::chrono::duration<double>(now - paused_since_).count() : 0.0);
        }

        const char *state_str = p ? "paused" : (job ? "mining" : "waiting_job");
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3);
        oss << "{"
            << "\"version\":\"" << APP_VERSION << "\","
            << "\"coin\":\"pearl\","
            << "\"algo\":\"pearl-v3\","
            << "\"dev_fee_pct\":0.0,"
            << "\"paused\":" << (p ? "true" : "false") << ","
            << "\"state\":\"" << state_str << "\","
            << "\"uptime_s\":" << uptime_s << ","
            << "\"pool\":\"" << json_escape(st.active_pool) << "\","
            << "\"connected\":" << (st.connected ? "true" : "false") << ","
            << "\"ping_ms\":" << st.ping_ms << ","
            << "\"job_id\":\"" << (job ? json_escape(job->job_id) : "") << "\","
            << "\"height\":" << (job ? job->height : 0) << ","
            << "\"cert_version\":" << (job ? job->cert_version : 3) << ","
            << "\"difficulty\":" << (job ? job->difficulty : 0.0) << ","
            << "\"total_hashrate_ths\":" << total_ths << ","
            << "\"hashrate\":" << (total_ths * 1e12) << ","
            << "\"accepted\":" << st.accepted << ","
            << "\"rejected\":" << st.rejected << ","
            << "\"stale\":" << st.stale << ","
            << "\"hw_errors\":" << total_hw << ","
            << "\"jobs_received\":" << st.jobs_received << ","
            << "\"hopping\":{"
            << "\"pause_count\":" << pause_count_.load() << ","
            << "\"resume_count\":" << resume_count_.load() << ","
            << "\"last_pause_us\":" << last_pause_us_.load() << ","
            << "\"last_resume_us\":" << last_resume_us_.load() << ","
            << "\"max_pause_us\":" << max_pause_us_.load() << ","
            << "\"total_paused_s\":" << paused_s
            << "},"
            << "\"gpus\":[";
        for (size_t i = 0; i < workers_.size(); i++) {
            auto &w = workers_[i];
            auto tel = nvml_.get(i);
            if (i > 0) oss << ",";
            oss << "{"
                << "\"id\":" << w->device_id << ","
                << "\"name\":\"" << json_escape(w->info.name) << "\","
                << "\"arch\":\"sm_" << w->info.sm_major << w->info.sm_minor << "\","
                << "\"backend\":\"" << backend_name(w->prof.backend) << "\","
                << "\"sm_count\":" << w->info.sm_count << ","
                << "\"l2_mb\":" << (w->info.l2_bytes >> 20) << ","
                << "\"l2_persist_mb\":" << (w->gpu ? (w->gpu->l2_persist_bytes() >> 20) : 0) << ","
                << "\"double_buf_a\":" << ((w->gpu && w->gpu->double_buffered_a()) ? "true" : "false") << ","
                << "\"k\":" << w->prof.k << ","
                << "\"m\":" << w->prof.m << ","
                << "\"n\":" << w->prof.n << ","
                << "\"hashrate_ths\":" << w->hashrate_ths(p) << ","
                << "\"temp_c\":" << tel.temp_c << ","
                << "\"fan_pct\":" << tel.fan_pct << ","
                << "\"power_w\":" << tel.power_w << ","
                << "\"pclk_mhz\":" << tel.pclk_mhz << ","
                << "\"mclk_mhz\":" << tel.mclk_mhz << ","
                << "\"paused\":" << (p ? "true" : "false") << ","
                << "\"hw_errors\":" << w->hw_errors.load()
                << "}";
        }
        oss << "]}";
        return oss.str();
    }

private:
    std::vector<std::unique_ptr<GpuSlotState>> &workers_;
    StratumClient &stratum_;
    NvmlMonitor &nvml_;
    Logger &logger_;

    std::mutex op_mtx_;
    std::mutex state_mtx_;
    std::condition_variable resume_cv_;
    std::condition_variable idle_cv_;

    std::atomic<bool> paused_{false};
    std::atomic<uint64_t> pause_count_{0};
    std::atomic<uint64_t> resume_count_{0};
    std::atomic<int64_t> last_pause_us_{0};
    std::atomic<int64_t> last_resume_us_{0};
    std::atomic<int64_t> max_pause_us_{0};
    double total_paused_s_ = 0.0;
    std::chrono::steady_clock::time_point started_at_;
    std::chrono::steady_clock::time_point paused_since_;
};

// -----------------------------------------------------------------------------
// Offline Benchmark & Real GPU Hopping Latency Test
// -----------------------------------------------------------------------------
static int run_bench_mode(const CliOptions &opt) {
    auto gpus = enumerate_gpus();
    if (gpus.empty()) { std::fprintf(stderr, "No CUDA GPUs found.\n"); return 1; }
    int dev_id = opt.gpus[0];
    if (dev_id < 0 || dev_id >= static_cast<int>(gpus.size())) {
        std::fprintf(stderr, "Invalid GPU id %d\n", dev_id); return 1;
    }
    auto prof = resolve_gpu_profile(gpus[dev_id], opt.opt_k, opt.opt_m, opt.opt_n, opt.force_backend);
    std::printf("[BENCH] GPU%d %s (sm_%d%d, %d SM, L2 %zu MB) backend=%s k=%d M=%d N=%d [%s]\n",
                dev_id, gpus[dev_id].name.c_str(), gpus[dev_id].sm_major, gpus[dev_id].sm_minor,
                gpus[dev_id].sm_count, gpus[dev_id].l2_bytes >> 20,
                backend_name(prof.backend), prof.k, prof.m, prof.n, prof.source.c_str());

    PearlGpu gpu(dev_id, prof, opt.blocking_sync, opt.l2_persist_mode);
    uint8_t header[76];
    for (int i = 0; i < 76; i++) header[i] = static_cast<uint8_t>(i * 17 + 5);
    if (!gpu.set_job(header, 1)) {
        std::fprintf(stderr, "[BENCH] set_job aborted unexpectedly\n");
        return 1;
    }

    U256 hard_bound = U256::from_u64(1);
    // Warmup 1 attempt
    gpu.run_attempt(1, hard_bound);

    auto t0 = std::chrono::steady_clock::now();
    uint64_t nonce = 2;
    uint64_t total_macs = 0;
    int attempts = 0;

    if (gpu.pipelined()) {
        auto pending = gpu.launch_pipelined(nonce++, hard_bound);
        while (!g_stop.load()) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed >= opt.bench_secs) break;
            auto next = gpu.launch_pipelined(nonce++, hard_bound);
            auto res = gpu.collect_pipelined(pending);
            total_macs += res.macs_done;
            attempts++;
            pending = next;
        }
        auto res = gpu.collect_pipelined(pending);
        total_macs += res.macs_done;
        attempts++;
    } else {
        while (!g_stop.load()) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed >= opt.bench_secs) break;
            auto res = gpu.run_attempt(nonce++, hard_bound);
            total_macs += res.macs_done;
            attempts++;
        }
    }

    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double ths = static_cast<double>(total_macs) / (secs * 1e12);
    std::printf("[BENCH] Done: %d attempts in %.2fs -> %.2f TH/s (0%% dev fee)\n", attempts, secs, ths);
    return 0;
}

static int run_hop_test_mode(const CliOptions &opt) {
    auto gpus = enumerate_gpus();
    if (gpus.empty()) { std::fprintf(stderr, "No CUDA GPUs found.\n"); return 1; }
    int dev_id = opt.gpus[0];
    auto prof = resolve_gpu_profile(gpus[dev_id], opt.opt_k, opt.opt_m, opt.opt_n, opt.force_backend);
    std::printf("[HOP-TEST] GPU%d %s backend=%s k=%d M=%d N=%d cycles=%d\n",
                dev_id, gpus[dev_id].name.c_str(), backend_name(prof.backend),
                prof.k, prof.m, prof.n, opt.hop_cycles);

    PearlGpu gpu(dev_id, prof, opt.blocking_sync, opt.l2_persist_mode);
    uint8_t header[76];
    for (int i = 0; i < 76; i++) header[i] = static_cast<uint8_t>(i * 29 + 3);
    if (!gpu.set_job(header, 1)) {
        std::fprintf(stderr, "[HOP-TEST] initial set_job failed\n");
        return 1;
    }
    U256 hard_bound = U256::from_u64(1);
    gpu.run_attempt(1, hard_bound); // warmup

    // Test mid-set_job abort safety first (must abort cleanly & recover without corrupted B'!)
    {
        uint8_t header2[76];
        for (int i = 0; i < 76; i++) header2[i] = static_cast<uint8_t>(i * 31 + 7);
        std::thread aborter([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            gpu.set_abort(true);
        });
        auto sj_t0 = std::chrono::steady_clock::now();
        bool sj_ok = gpu.set_job(header2, 2);
        auto sj_t1 = std::chrono::steady_clock::now();
        aborter.join();
        int64_t sj_us = std::chrono::duration_cast<std::chrono::microseconds>(sj_t1 - sj_t0).count();
        std::printf("  mid-set_job abort test: completed=%s has_job=%s elapsed=%lld us\n",
                    sj_ok ? "yes(finished_before_1ms)" : "no(aborted_cleanly)",
                    gpu.has_job() ? "true" : "false",
                    static_cast<long long>(sj_us));
        gpu.set_abort(false);
        if (!gpu.set_job(header, 3)) {
            std::fprintf(stderr, "[HOP-TEST] FAIL: set_job recovery failed\n");
            return 1;
        }
    }

    int64_t min_us = INT64_MAX, max_us = 0, sum_us = 0;
    int aborted_cnt = 0;
    for (int c = 0; c < opt.hop_cycles; c++) {
        gpu.set_abort(false);
        auto p = gpu.launch_pipelined(100 + c, hard_bound);
        // Wait 5ms so GEMM is mid-flight at 100% Tensor Core load!
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        auto t0 = std::chrono::steady_clock::now();
        gpu.set_abort(true);
        auto res = gpu.collect_pipelined(p);
        auto t1 = std::chrono::steady_clock::now();
        int64_t us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
        if (res.aborted) aborted_cnt++;
        min_us = std::min(min_us, us);
        max_us = std::max(max_us, us);
        sum_us += us;
        std::printf("  cycle %2d: pause_abort=%lld us  aborted=%s  tiles_done=%u\n",
                    c + 1, static_cast<long long>(us), res.aborted ? "yes" : "no", res.tiles_done);
    }
    // Verify clean resume after final abort produces a full non-aborted attempt!
    gpu.set_abort(false);
    auto post_res = gpu.run_attempt(9999, hard_bound);
    if (post_res.aborted || post_res.tiles_done == 0) {
        std::fprintf(stderr, "[HOP-TEST] FAIL: post-resume attempt aborted=%d tiles=%u\n",
                     post_res.aborted ? 1 : 0, post_res.tiles_done);
        return 1;
    }
    std::printf("[HOP-TEST] PASS: pause latency min=%lld us  avg=%lld us  max=%lld us (aborted=%d/%d, post_resume_tiles=%u)\n",
                static_cast<long long>(min_us),
                static_cast<long long>(sum_us / opt.hop_cycles),
                static_cast<long long>(max_us),
                aborted_cnt, opt.hop_cycles, post_res.tiles_done);
    return 0;
}

// -----------------------------------------------------------------------------
// Main
// -----------------------------------------------------------------------------
int main(int argc, char **argv) {
    // Low-overhead CUDA driver defaults (do not overwrite explicit user env vars)
    setenv("CUDA_MODULE_LOADING", "LAZY", 0);
    setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 0);

    CliOptions opt;
    std::string err;
    if (!parse_cli(argc, argv, opt, err)) {
        std::fprintf(stderr, "Error: %s\nUse --help for usage.\n", err.c_str());
        return 2;
    }
    if (opt.show_help) { print_help(); return 0; }
    if (opt.show_version) { std::printf("%s\n", APP_VERSION); return 0; }

    std::signal(SIGINT, on_sig_term);
    std::signal(SIGTERM, on_sig_term);
    std::signal(SIGPIPE, SIG_IGN);

    if (opt.self_test) {
        bool ok = run_cpu_self_test();
        return ok ? 0 : 1;
    }
    if (opt.gpu_test) {
        std::string rep;
        bool ok = PearlGpu::run_gpu_parity_test(opt.gpus[0], opt.force_backend, rep, opt.opt_k);
        std::printf("[GPU-TEST] %s\n", rep.c_str());
        return ok ? 0 : 1;
    }
    if (opt.bench) return run_bench_mode(opt);
    if (opt.hop_test) return run_hop_test_mode(opt);

    if (opt.pools.empty() || opt.user.empty()) {
        std::fprintf(stderr, "Error: --pool/-o and --user/-u are required for mining (or use --bench/--self-test).\n");
        return 2;
    }

    std::vector<PoolEndpoint> endpoints;
    for (const auto &u : opt.pools) {
        PoolEndpoint ep;
        if (!parse_pool_url(u, ep, err)) {
            std::fprintf(stderr, "Error: %s\n", err.c_str());
            return 2;
        }
        endpoints.push_back(ep);
    }

    Logger logger;
    logger.set_file(opt.log_file);

    auto all_gpus = enumerate_gpus();
    if (all_gpus.empty()) {
        logger.log("ERROR", "No CUDA GPUs detected.");
        return 1;
    }

    // Bit-exact Golden-Vector Startup Gate: proves GPU math + d_abort before hashing live pool jobs!
    if (!opt.skip_startup_gate) {
        std::string gate_rep;
        if (!PearlGpu::run_gpu_parity_test(opt.gpus[0], opt.force_backend, gate_rep, opt.opt_k)) {
            logger.log("ERROR", "Golden-vector startup gate FAILED: " + gate_rep);
            return 1;
        }
        logger.log("INFO", "Golden-vector startup gate: " + gate_rep);
    }

    std::vector<std::unique_ptr<GpuSlotState>> workers;
    std::vector<std::string> pci_ids;
    for (int gid : opt.gpus) {
        if (gid < 0 || gid >= static_cast<int>(all_gpus.size())) {
            logger.log("ERROR", "Invalid GPU id: " + std::to_string(gid));
            return 1;
        }
        auto slot = std::make_unique<GpuSlotState>();
        slot->device_id = gid;
        slot->info = all_gpus[gid];
        slot->prof = resolve_gpu_profile(slot->info, opt.opt_k, opt.opt_m, opt.opt_n, opt.force_backend);
        slot->gpu = std::make_unique<PearlGpu>(gid, slot->prof, opt.blocking_sync, opt.l2_persist_mode);
        if (opt.start_paused) slot->gpu->set_abort(true);
        pci_ids.push_back(slot->info.pci_bus_id);

        char buf[320];
        std::snprintf(buf, sizeof(buf),
                      "GPU%d %s (sm_%d%d, %d SM, L2 %zu MB, L2_persist=%zu MB, dblA=%s, sync=%s) backend=%s k=%d M=%d+1 N=%d [%s]",
                      gid, slot->info.name.c_str(), slot->info.sm_major, slot->info.sm_minor,
                      slot->info.sm_count, slot->info.l2_bytes >> 20,
                      slot->gpu->l2_persist_bytes() >> 20,
                      slot->gpu->double_buffered_a() ? "yes" : "no",
                      opt.blocking_sync ? "blocking" : "adaptive",
                      backend_name(slot->prof.backend), slot->prof.k, slot->prof.m, slot->prof.n,
                      slot->prof.source.c_str());
        logger.log("INFO", buf);
        workers.push_back(std::move(slot));
    }

    NvmlMonitor nvml(pci_ids);
    nvml.start();

    StratumClient stratum(endpoints, opt.user, opt.pass, APP_VERSION, opt.tls_insecure, opt.drop_stale);
    stratum.set_log_callback([&](const std::string &lvl, const std::string &m) { logger.log(lvl, m); });

    ProofWorker proof_worker(stratum, logger);
    proof_worker.start();

    HoppingCoordinator hop(workers, stratum, nvml, logger, opt.start_paused);

    // Optional instant abort on new block header to keep stale shares == 0!
    std::atomic<uint64_t> latest_header_seq{0};
    std::array<uint8_t, 76> last_notified_header{};
    std::mutex notify_hdr_mtx;
    if (opt.abort_on_new_job) {
        stratum.set_job_callback([&](const PearlJob &job) {
            bool header_changed = false;
            {
                std::lock_guard<std::mutex> lk(notify_hdr_mtx);
                if (latest_header_seq.load() == 0 || job.header != last_notified_header) {
                    last_notified_header = job.header;
                    header_changed = true;
                }
            }
            if (header_changed) {
                latest_header_seq.store(job.seq, std::memory_order_release);
                hop.pulse_abort_for_new_job();
            }
        });
    }

    ControlCallbacks cbs;
    cbs.on_pause   = [&]() { return hop.request_pause(); };
    cbs.on_resume  = [&]() { return hop.request_resume(); };
    cbs.on_summary = [&]() { return hop.build_summary_json(); };
    cbs.is_paused  = [&]() { return hop.is_paused(); };

    ControlServer ctl(opt.api_port, opt.api_key, opt.ctl_sock, std::move(cbs));
    if (!ctl.start(err)) {
        logger.log("ERROR", "ControlServer failed: " + err);
        return 1;
    }
    g_ctl_for_sig = &ctl;
    std::signal(SIGUSR1, on_sig_usr1);
    std::signal(SIGUSR2, on_sig_usr2);

    {
        std::ostringstream oss;
        oss << APP_VERSION << " — coin=pearl algo=pearl-v3 dev_fee=0.0% wallet=" << opt.user
            << " devices=" << workers.size() << " start_paused=" << (opt.start_paused ? "true" : "false");
        logger.log("INFO", oss.str());
        if (ctl.bound_http_port() > 0) {
            logger.log("INFO", "HTTP control API listening on http://127.0.0.1:" +
                       std::to_string(ctl.bound_http_port()) + " (/summary, /pause, /resume, /control/pause, /control/resume)");
        }
        if (!ctl.unix_sock_path().empty()) {
            logger.log("INFO", "Unix control socket listening on " + ctl.unix_sock_path() +
                       " (PAUSE|RESUME|SUMMARY|PING)");
        }
    }

    stratum.start();

    // Launch GPU worker threads
    std::vector<std::thread> threads;
    for (size_t idx = 0; idx < workers.size(); idx++) {
        threads.emplace_back([&, idx]() {
            auto &w = *workers[idx];
            std::random_device rd;
            uint64_t counter = (static_cast<uint64_t>(rd()) & 0xFFFFFFull) << 16;

            std::shared_ptr<const PearlJob> active_job;
            std::array<uint8_t, 76> active_header{};
            bool has_active_header = false;

            bool has_pending = false;
            PendingAttempt pending{};
            std::shared_ptr<const PearlJob> pending_job;

            auto process_result = [&](const AttemptResult &res, const std::shared_ptr<const PearlJob> &job) {
                w.record_macs(res.macs_done);
                if (res.candidates.empty() || !job) return;
                // Extract Merkle proofs while trees match current job, then offload expensive CPU verification
                // + bincode/base64 + Stratum submission to dedicated ProofWorker thread (zero GPU stall!).
                for (const auto &c : res.candidates) {
                    ProofTask pt;
                    pt.device_id = w.device_id;
                    pt.tile_row = c.row;
                    pt.tile_col = c.col;
                    pt.proof = w.gpu->build_proof(res, c.row, c.col);
                    pt.job = job;
                    pt.hw_errors = &w.hw_errors;
                    proof_worker.enqueue(std::move(pt));
                }
            };

            auto drain_pending = [&]() {
                if (!has_pending) return;
                auto res = w.gpu->collect_pipelined(pending);
                has_pending = false;
                process_result(res, pending_job);
                pending_job.reset();
            };

            while (!g_stop.load()) {
                if (hop.is_paused()) {
                    drain_pending();
                    hop.wait_while_paused(w);
                    continue;
                }

                auto cur = stratum.current_job();
                if (!cur) {
                    drain_pending();
                    hop.mark_idle(w, true);
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    continue;
                }

                if (!active_job || cur->seq != active_job->seq || !w.gpu->has_job()) {
                    bool need_set_job = (!has_active_header || cur->header != active_header || !w.gpu->has_job());
                    if (need_set_job) {
                        drain_pending();
                        if (!hop.try_enter_active(w)) continue;
                        if (!w.gpu->set_job(cur->header.data(), cur->seq)) {
                            // Aborted mid-set_job (by /pause or newer block): do NOT mark active_header valid!
                            has_active_header = false;
                            active_job.reset();
                            continue;
                        }
                        active_header = cur->header;
                        has_active_header = true;
                    }
                    active_job = cur;
                }

                // Re-check if a newer job arrived before clearing any new-job abort pulse
                if (auto latest = stratum.current_job(); latest && latest->seq != active_job->seq) {
                    continue;
                }

                // Atomically ensure active state & clear any transient new-job abort pulse
                if (!hop.try_enter_active(w)) {
                    drain_pending();
                    continue;
                }

                U256 target_compact = active_job->target.compact_round_down();
                U256 bound = PearlPow::bound(target_compact, w.gpu->config());
                uint64_t nonce = ((static_cast<uint64_t>(idx) & 0xFFull) << 40) | (counter++ & ((1ull << 40) - 1));

                if (w.gpu->pipelined()) {
                    auto next = w.gpu->launch_pipelined(nonce, bound);
                    if (has_pending) {
                        auto res = w.gpu->collect_pipelined(pending);
                        process_result(res, pending_job);
                    }
                    pending = next;
                    pending_job = active_job;
                    has_pending = true;
                } else {
                    auto res = w.gpu->run_attempt(nonce, bound);
                    process_result(res, active_job);
                }
            }
            drain_pending();
            hop.mark_idle(w, true);
        });
    }

    // Periodic status reporter loop (reads cached NVML telemetry — never touches NVML on GPU hot path!)
    auto last_report = std::chrono::steady_clock::now();
    bool warned_sm120_mclk = false;
    while (!g_stop.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration_cast<std::chrono::seconds>(now - last_report).count() >= opt.report_interval_s) {
            last_report = now;
            bool p = hop.is_paused();
            auto st = stratum.stats();
            auto job = stratum.current_job();
            double total_ths = 0.0;
            double total_w = 0.0;
            for (size_t i = 0; i < workers.size(); i++) {
                total_ths += workers[i]->hashrate_ths(p);
                auto tel = nvml.get(i);
                total_w += tel.power_w;
                if (!warned_sm120_mclk && !p && workers[i]->info.sm_major >= 12 &&
                    tel.valid && tel.mclk_mhz > 0 && tel.mclk_mhz <= 1000) {
                    warned_sm120_mclk = true;
                    logger.log("WARN", "GPU" + std::to_string(workers[i]->device_id) +
                               " (Blackwell sm_120) detected at mclk=" + std::to_string(tel.mclk_mhz) +
                               "MHz; keep full P0 GDDR7 clocks on RTX 50-series (810MHz lock is only for RTX 20/30/40)");
                }
            }
            char buf[320];
            std::snprintf(buf, sizeof(buf),
                          "status=%s  total=%.2f TH/s  pwr=%.0fW  shares=%llu/%llu/%llu(ok/rej/stale)  pool=%s  ping=%.0fms  job=%s",
                          p ? "PAUSED" : (job ? "MINING" : "WAIT_JOB"),
                          total_ths, total_w,
                          static_cast<unsigned long long>(st.accepted),
                          static_cast<unsigned long long>(st.rejected),
                          static_cast<unsigned long long>(st.stale),
                          st.active_pool.empty() ? "-" : st.active_pool.c_str(),
                          st.ping_ms,
                          job ? job->job_id.c_str() : "-");
            logger.log("INFO", buf);
        }
    }

    logger.log("INFO", "Shutting down cleanly...");
    hop.wake_all_for_stop();
    g_ctl_for_sig = nullptr;
    ctl.stop();
    for (auto &t : threads) {
        if (t.joinable()) t.join();
    }
    proof_worker.stop();
    stratum.stop();
    nvml.stop();
    return 0;
}
