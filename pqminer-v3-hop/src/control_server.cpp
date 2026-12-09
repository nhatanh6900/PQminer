#include "control_server.h"
#include "stratum_client.h"

#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>

namespace pearl {

ControlServer::ControlServer(uint16_t http_port,
                             std::string api_key,
                             std::string unix_sock_path,
                             ControlCallbacks cbs)
    : http_port_(http_port),
      api_key_(std::move(api_key)),
      unix_sock_path_(std::move(unix_sock_path)),
      cbs_(std::move(cbs)) {}

ControlServer::~ControlServer() { stop(); }

bool ControlServer::start(std::string &err) {
    if (pipe(wake_pipe_) != 0) {
        err = "pipe() failed";
        return false;
    }
    fcntl(wake_pipe_[0], F_SETFL, O_NONBLOCK);
    fcntl(wake_pipe_[1], F_SETFL, O_NONBLOCK);

    if (http_port_ > 0) {
        http_fd_ = socket(AF_INET, SOCK_STREAM, 0);
        if (http_fd_ < 0) {
            err = "http socket() failed";
            stop();
            return false;
        }
        int one = 1;
        setsockopt(http_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(http_port_);
        if (::bind(http_fd_, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
            err = "http bind 127.0.0.1:" + std::to_string(http_port_) + " failed: " + std::strerror(errno);
            stop();
            return false;
        }
        if (::listen(http_fd_, 16) != 0) {
            err = "http listen() failed";
            stop();
            return false;
        }
        socklen_t alen = sizeof(addr);
        if (getsockname(http_fd_, reinterpret_cast<struct sockaddr *>(&addr), &alen) == 0) {
            bound_http_port_ = ntohs(addr.sin_port);
        }
        fcntl(http_fd_, F_SETFL, O_NONBLOCK);
    }

    if (!unix_sock_path_.empty()) {
        unix_fd_ = socket(AF_UNIX, SOCK_STREAM, 0);
        if (unix_fd_ < 0) {
            err = "unix socket() failed";
            stop();
            return false;
        }
        ::unlink(unix_sock_path_.c_str());
        struct sockaddr_un uaddr{};
        uaddr.sun_family = AF_UNIX;
        if (unix_sock_path_.size() >= sizeof(uaddr.sun_path)) {
            err = "unix socket path too long";
            stop();
            return false;
        }
        std::strncpy(uaddr.sun_path, unix_sock_path_.c_str(), sizeof(uaddr.sun_path) - 1);
        if (::bind(unix_fd_, reinterpret_cast<struct sockaddr *>(&uaddr), sizeof(uaddr)) != 0) {
            err = "unix bind " + unix_sock_path_ + " failed: " + std::strerror(errno);
            stop();
            return false;
        }
        if (::listen(unix_fd_, 16) != 0) {
            err = "unix listen() failed";
            stop();
            return false;
        }
        fcntl(unix_fd_, F_SETFL, O_NONBLOCK);
    }

    stop_.store(false);
    thread_ = std::thread(&ControlServer::serve_loop, this);
    return true;
}

void ControlServer::stop() {
    stop_.store(true);
    if (wake_pipe_[1] >= 0) {
        char c = 'Q';
        ssize_t ignored = ::write(wake_pipe_[1], &c, 1);
        (void)ignored;
    }
    if (thread_.joinable()) thread_.join();
    if (http_fd_ >= 0) { ::close(http_fd_); http_fd_ = -1; }
    if (unix_fd_ >= 0) {
        ::close(unix_fd_);
        unix_fd_ = -1;
        if (!unix_sock_path_.empty()) ::unlink(unix_sock_path_.c_str());
    }
    if (wake_pipe_[0] >= 0) { ::close(wake_pipe_[0]); wake_pipe_[0] = -1; }
    if (wake_pipe_[1] >= 0) { ::close(wake_pipe_[1]); wake_pipe_[1] = -1; }
}

void ControlServer::notify_signal_pause() {
    if (wake_pipe_[1] >= 0) {
        char c = 'P';
        ssize_t ignored = ::write(wake_pipe_[1], &c, 1);
        (void)ignored;
    }
}

void ControlServer::notify_signal_resume() {
    if (wake_pipe_[1] >= 0) {
        char c = 'R';
        ssize_t ignored = ::write(wake_pipe_[1], &c, 1);
        (void)ignored;
    }
}

std::string ControlServer::format_pause_json(const PauseReply &r) const {
    std::ostringstream oss;
    oss << "{\"ok\":" << (r.ok ? "true" : "false")
        << ",\"paused\":" << (r.paused ? "true" : "false")
        << ",\"latency_us\":" << r.latency_us
        << ",\"count\":" << r.count;
    if (!r.job_id.empty()) {
        oss << ",\"job_id\":\"" << json_escape(r.job_id) << "\""
            << ",\"height\":" << r.height;
    }
    if (!r.note.empty()) {
        oss << ",\"note\":\"" << json_escape(r.note) << "\"";
    }
    oss << "}";
    return oss.str();
}

static void write_all_fd(int fd, const std::string &s) {
    size_t sent = 0;
    while (sent < s.size()) {
        ssize_t n = ::send(fd, s.data() + sent, s.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            break;
        }
        sent += static_cast<size_t>(n);
    }
}

static void send_http(int fd, int status, const char *status_text, const std::string &body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    write_all_fd(fd, oss.str());
}

static std::string trim_upper(std::string s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    size_t i = 0;
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) i++;
    s = s.substr(i);
    for (char &c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

static std::string extract_header_icase(const std::string &req, const std::string &name_lower) {
    size_t pos = req.find('\n');
    if (pos == std::string::npos) return "";
    pos += 1;
    while (pos < req.size()) {
        size_t end = req.find('\n', pos);
        if (end == std::string::npos) end = req.size();
        size_t line_end = (end > pos && req[end - 1] == '\r') ? (end - 1) : end;
        if (line_end == pos) break;
        std::string line = req.substr(pos, line_end - pos);
        auto colon = line.find(':');
        if (colon != std::string::npos) {
            std::string k = line.substr(0, colon);
            for (char &c : k) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (k == name_lower) {
                std::string v = line.substr(colon + 1);
                size_t s = 0;
                while (s < v.size() && (v[s] == ' ' || v[s] == '\t')) s++;
                while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) v.pop_back();
                return v.substr(s);
            }
        }
        if (end >= req.size()) break;
        pos = end + 1;
    }
    return "";
}

void ControlServer::handle_http_client(int cfd) {
    struct timeval tv{1, 0};
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int one = 1;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    char buf[4096];
    std::string req;
    size_t hdr_end = std::string::npos;
    size_t sep_len = 0;
    while (req.size() < 8192) {
        ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        req.append(buf, static_cast<size_t>(n));
        size_t crlfcrlf = req.find("\r\n\r\n");
        size_t lflf = req.find("\n\n");
        if (crlfcrlf != std::string::npos && (lflf == std::string::npos || crlfcrlf < lflf)) {
            hdr_end = crlfcrlf;
            sep_len = 4;
            break;
        }
        if (lflf != std::string::npos) {
            hdr_end = lflf;
            sep_len = 2;
            break;
        }
    }
    if (req.empty()) { ::close(cfd); return; }

    // Drain any declared Content-Length POST body (e.g. "{}" from neb-combined-miner / curl / urllib)
    // so closing cfd never triggers a TCP RST while unread body bytes sit in the socket recv buffer.
    if (hdr_end != std::string::npos) {
        std::string cl_s = extract_header_icase(req, "content-length");
        if (!cl_s.empty()) {
            size_t content_len = 0;
            try {
                long long v = std::stoll(cl_s);
                if (v > 0) content_len = std::min<size_t>(static_cast<size_t>(v), 8192);
            } catch (...) {}
            size_t target_len = hdr_end + sep_len + content_len;
            while (req.size() < target_len) {
                ssize_t n = ::recv(cfd, buf, std::min(sizeof(buf), target_len - req.size()), 0);
                if (n <= 0) break;
                req.append(buf, static_cast<size_t>(n));
            }
        }
    }

    // Parse request line: METHOD PATH HTTP/...
    size_t eol = req.find('\n');
    std::string first = (eol == std::string::npos) ? req : req.substr(0, eol);
    if (!first.empty() && first.back() == '\r') first.pop_back();

    std::istringstream iss(first);
    std::string method, path;
    iss >> method >> path;
    auto qpos = path.find('?');
    if (qpos != std::string::npos) path = path.substr(0, qpos);

    auto check_auth = [&]() -> bool {
        if (api_key_.empty()) return true;
        std::string provided = extract_header_icase(req, "x-api-key");
        if (provided == api_key_) return true;
        std::string auth = extract_header_icase(req, "authorization");
        if (auth.size() > 7) {
            std::string pfx = auth.substr(0, 7);
            for (char &c : pfx) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (pfx == "bearer " && auth.substr(7) == api_key_) return true;
        }
        return false;
    };

    if (path == "/summary" || path == "/status" || path == "/health" || path == "/") {
        std::string body = cbs_.on_summary ? cbs_.on_summary() : "{}";
        send_http(cfd, 200, "OK", body);
    } else if (path == "/pause" || path == "/control/pause") {
        if (!check_auth()) {
            send_http(cfd, 401, "Unauthorized", "{\"ok\":false,\"error\":\"invalid X-API-Key\"}");
        } else {
            PauseReply r = cbs_.on_pause ? cbs_.on_pause() : PauseReply{};
            send_http(cfd, r.ok ? 200 : 503, r.ok ? "OK" : "Service Unavailable", format_pause_json(r));
        }
    } else if (path == "/resume" || path == "/control/resume") {
        if (!check_auth()) {
            send_http(cfd, 401, "Unauthorized", "{\"ok\":false,\"error\":\"invalid X-API-Key\"}");
        } else {
            PauseReply r = cbs_.on_resume ? cbs_.on_resume() : PauseReply{};
            send_http(cfd, r.ok ? 200 : 503, r.ok ? "OK" : "Service Unavailable", format_pause_json(r));
        }
    } else {
        send_http(cfd, 404, "Not Found", "{\"ok\":false,\"error\":\"not found\"}");
    }
    ::shutdown(cfd, SHUT_WR);
    ::close(cfd);
}

void ControlServer::handle_unix_client(int cfd) {
    struct timeval tv{1, 0};
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    char buf[1024];
    std::string data;
    while (data.size() < 4096) {
        ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        data.append(buf, static_cast<size_t>(n));
        if (data.find('\n') != std::string::npos) break;
    }

    std::string cmd = trim_upper(data);
    std::string reply;
    if (cmd == "PAUSE") {
        PauseReply r = cbs_.on_pause ? cbs_.on_pause() : PauseReply{};
        reply = format_pause_json(r) + "\n";
    } else if (cmd == "RESUME") {
        PauseReply r = cbs_.on_resume ? cbs_.on_resume() : PauseReply{};
        reply = format_pause_json(r) + "\n";
    } else if (cmd == "SUMMARY" || cmd == "STATUS") {
        reply = (cbs_.on_summary ? cbs_.on_summary() : std::string("{}")) + "\n";
    } else if (cmd == "PING") {
        bool paused = cbs_.is_paused ? cbs_.is_paused() : false;
        reply = std::string("{\"ok\":true,\"pong\":true,\"paused\":") + (paused ? "true" : "false") + "}\n";
    } else {
        reply = "{\"ok\":false,\"error\":\"unknown command (use PAUSE|RESUME|SUMMARY|STATUS|PING)\"}\n";
    }
    write_all_fd(cfd, reply);
    ::close(cfd);
}

void ControlServer::serve_loop() {
    while (!stop_.load()) {
        std::vector<struct pollfd> fds;
        fds.push_back({wake_pipe_[0], POLLIN, 0});
        int http_idx = -1, unix_idx = -1;
        if (http_fd_ >= 0) { http_idx = static_cast<int>(fds.size()); fds.push_back({http_fd_, POLLIN, 0}); }
        if (unix_fd_ >= 0) { unix_idx = static_cast<int>(fds.size()); fds.push_back({unix_fd_, POLLIN, 0}); }

        int pr = ::poll(fds.data(), fds.size(), 100);
        if (pr <= 0) continue;

        if (fds[0].revents & POLLIN) {
            char buf[64];
            ssize_t n = ::read(wake_pipe_[0], buf, sizeof(buf));
            for (ssize_t i = 0; i < n; i++) {
                if (buf[i] == 'P' && cbs_.on_pause) cbs_.on_pause();
                else if (buf[i] == 'R' && cbs_.on_resume) cbs_.on_resume();
            }
        }
        if (http_idx >= 0 && (fds[http_idx].revents & POLLIN)) {
            while (true) {
                int cfd = ::accept(http_fd_, nullptr, nullptr);
                if (cfd < 0) break;
                handle_http_client(cfd);
            }
        }
        if (unix_idx >= 0 && (fds[unix_idx].revents & POLLIN)) {
            while (true) {
                int cfd = ::accept(unix_fd_, nullptr, nullptr);
                if (cfd < 0) break;
                handle_unix_client(cfd);
            }
        }
    }
}

} // namespace pearl
