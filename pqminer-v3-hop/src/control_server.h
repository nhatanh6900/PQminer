#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>

namespace pearl {

struct PauseReply {
    bool ok = true;
    bool paused = true;
    int64_t latency_us = 0;
    uint64_t count = 0;
    std::string job_id;
    int64_t height = 0;
    std::string note;
};

struct ControlCallbacks {
    std::function<PauseReply()> on_pause;
    std::function<PauseReply()> on_resume;
    std::function<std::string()> on_summary;
    std::function<bool()> is_paused;
};

class ControlServer {
public:
    ControlServer(uint16_t http_port,
                  std::string api_key,
                  std::string unix_sock_path,
                  ControlCallbacks cbs);
    ~ControlServer();

    ControlServer(const ControlServer &) = delete;
    ControlServer &operator=(const ControlServer &) = delete;

    bool start(std::string &err);
    void stop();

    uint16_t bound_http_port() const { return bound_http_port_; }
    const std::string &unix_sock_path() const { return unix_sock_path_; }

    // Async-signal-safe trigger (may be called from SIGUSR1/SIGUSR2 handler)
    void notify_signal_pause();
    void notify_signal_resume();

private:
    void serve_loop();
    void handle_http_client(int cfd);
    void handle_unix_client(int cfd);
    std::string format_pause_json(const PauseReply &r) const;

    uint16_t http_port_ = 0;
    uint16_t bound_http_port_ = 0;
    std::string api_key_;
    std::string unix_sock_path_;
    ControlCallbacks cbs_;

    int http_fd_ = -1;
    int unix_fd_ = -1;
    int wake_pipe_[2] = {-1, -1};

    std::atomic<bool> stop_{false};
    std::thread thread_;
};

} // namespace pearl
