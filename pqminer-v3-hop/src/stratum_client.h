#pragma once

#include "pearl_core.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

namespace pearl {

struct PoolEndpoint {
    std::string raw_url;
    std::string host;
    uint16_t port = 0;
    bool use_tls = false;
};

bool parse_pool_url(const std::string &url, PoolEndpoint &out, std::string &err);

struct PearlJob {
    uint64_t seq = 0;
    std::string job_id;
    std::array<uint8_t, 76> header{};
    U256 target;
    int64_t height = 0;
    int cert_version = 3;
    std::chrono::steady_clock::time_point received_at;
    double difficulty = 0.0;
};

struct StratumStats {
    bool connected = false;
    std::string active_pool;
    uint64_t accepted = 0;
    uint64_t rejected = 0;
    uint64_t stale = 0;
    double ping_ms = 0.0;
    int64_t last_share_unix = 0;
    uint64_t jobs_received = 0;
    uint64_t reconnects = 0;
};

class StratumClient {
public:
    using LogFn = std::function<void(const std::string &level, const std::string &msg)>;
    using JobNotifyFn = std::function<void(const PearlJob &job)>;

    StratumClient(std::vector<PoolEndpoint> pools,
                  std::string user,
                  std::string pass,
                  std::string agent = "PQMiner-V3-Hop/1.0",
                  bool tls_insecure = false,
                  bool drop_stale_presubmit = true);
    ~StratumClient();

    StratumClient(const StratumClient &) = delete;
    StratumClient &operator=(const StratumClient &) = delete;

    void set_log_callback(LogFn fn) { log_fn_ = std::move(fn); }
    void set_job_callback(JobNotifyFn fn) { job_fn_ = std::move(fn); }

    void start();
    void stop();

    std::shared_ptr<const PearlJob> current_job() const;
    StratumStats stats() const;

    // Enqueue a verified PlainProof for async submission on the warm Stratum connection.
    void submit_share(const std::shared_ptr<const PearlJob> &job,
                      const std::vector<uint8_t> &plain_proof_bytes);

private:
    struct PendingShare {
        std::string job_id;
        std::string plain_proof_b64;
        uint64_t job_seq = 0;
    };

    struct InFlightSubmit {
        uint64_t req_id = 0;
        std::string job_id;
        std::chrono::steady_clock::time_point sent_at;
    };

    void run_loop();
    void log(const std::string &level, const std::string &msg);
    bool handle_line(const std::string &line, const PoolEndpoint &ep,
                     bool &authorized, bool &auth_failed, bool &retry_obj_auth,
                     uint64_t auth_id, std::chrono::steady_clock::time_point auth_sent,
                     std::vector<InFlightSubmit> &inflight);
    bool handle_notify(const std::string &params_json);

    std::vector<PoolEndpoint> pools_;
    std::string user_;
    std::string pass_;
    std::string agent_;
    bool tls_insecure_ = false;
    bool drop_stale_presubmit_ = true;

    LogFn log_fn_;
    JobNotifyFn job_fn_;

    std::atomic<bool> stop_{false};
    std::thread io_thread_;

    mutable std::mutex job_mtx_;
    std::shared_ptr<const PearlJob> current_job_;
    uint64_t next_job_seq_ = 1;

    mutable std::mutex stats_mtx_;
    StratumStats stats_;

    std::mutex submit_mtx_;
    std::queue<PendingShare> submit_q_;
};

// Lightweight JSON extraction helpers (also unit-tested directly)
bool json_extract_string(const std::string &obj, const std::string &key, std::string &out);
bool json_extract_int64(const std::string &obj, const std::string &key, int64_t &out);
bool json_extract_subobject(const std::string &obj, const std::string &key, std::string &out);
std::string json_escape(const std::string &s);

} // namespace pearl
