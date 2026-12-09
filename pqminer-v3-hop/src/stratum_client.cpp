#include "stratum_client.h"

#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <openssl/err.h>
#include <openssl/ssl.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <ctime>
#include <sstream>

namespace pearl {

// -----------------------------------------------------------------------------
// Pool URL parser
// -----------------------------------------------------------------------------
bool parse_pool_url(const std::string &url, PoolEndpoint &out, std::string &err) {
    if (url.empty()) { err = "empty pool url"; return false; }
    out = PoolEndpoint{};
    out.raw_url = url;
    std::string rest = url;

    auto pos = rest.find("://");
    if (pos != std::string::npos) {
        std::string scheme = rest.substr(0, pos);
        std::transform(scheme.begin(), scheme.end(), scheme.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (scheme == "stratum+ssl" || scheme == "stratum+tls" || scheme == "ssl" || scheme == "tls") {
            out.use_tls = true;
        } else if (scheme == "stratum+tcp" || scheme == "tcp" || scheme == "stratum") {
            out.use_tls = false;
        } else {
            err = "unsupported pool scheme: " + scheme;
            return false;
        }
        rest = rest.substr(pos + 3);
    }

    // Strip any trailing path
    auto slash = rest.find('/');
    if (slash != std::string::npos) rest = rest.substr(0, slash);

    auto colon = rest.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= rest.size()) {
        err = "missing port in pool url: " + url;
        return false;
    }
    out.host = rest.substr(0, colon);
    try {
        int p = std::stoi(rest.substr(colon + 1));
        if (p <= 0 || p > 65535) { err = "port out of range"; return false; }
        out.port = static_cast<uint16_t>(p);
    } catch (...) {
        err = "invalid port in pool url: " + url;
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Lightweight JSON helpers
// -----------------------------------------------------------------------------
std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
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

static size_t find_json_key_value_start(const std::string &json, const std::string &key) {
    std::string needle = "\"" + key + "\"";
    bool in_str = false;
    int depth = 0;
    for (size_t i = 0; i < json.size(); i++) {
        char c = json[i];
        if (in_str) {
            if (c == '\\') { i++; continue; }
            if (c == '"') in_str = false;
            continue;
        }
        if (c == '{' || c == '[') { depth++; continue; }
        if (c == '}' || c == ']') { depth--; continue; }
        if (c == '"') {
            if (depth == 1 && i + needle.size() <= json.size() &&
                json.compare(i, needle.size(), needle) == 0) {
                size_t j = i + needle.size();
                while (j < json.size() && std::isspace(static_cast<unsigned char>(json[j]))) j++;
                if (j < json.size() && json[j] == ':') {
                    j++;
                    while (j < json.size() && std::isspace(static_cast<unsigned char>(json[j]))) j++;
                    return j;
                }
            }
            in_str = true;
        }
    }
    return std::string::npos;
}

bool json_extract_string(const std::string &obj, const std::string &key, std::string &out) {
    size_t pos = find_json_key_value_start(obj, key);
    if (pos == std::string::npos || pos >= obj.size() || obj[pos] != '"') return false;
    pos++;
    out.clear();
    while (pos < obj.size()) {
        char c = obj[pos++];
        if (c == '"') return true;
        if (c == '\\' && pos < obj.size()) {
            char e = obj[pos++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                default:   out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool json_extract_int64(const std::string &obj, const std::string &key, int64_t &out) {
    size_t pos = find_json_key_value_start(obj, key);
    if (pos == std::string::npos || pos >= obj.size()) return false;
    if (obj[pos] == '"') {
        std::string s;
        if (!json_extract_string(obj, key, s)) return false;
        try { out = std::stoll(s); return true; } catch (...) { return false; }
    }
    size_t end = pos;
    if (end < obj.size() && (obj[end] == '-' || obj[end] == '+')) end++;
    while (end < obj.size() && std::isdigit(static_cast<unsigned char>(obj[end]))) end++;
    if (end == pos) return false;
    try { out = std::stoll(obj.substr(pos, end - pos)); return true; } catch (...) { return false; }
}

bool json_extract_subobject(const std::string &obj, const std::string &key, std::string &out) {
    size_t pos = find_json_key_value_start(obj, key);
    if (pos == std::string::npos || pos >= obj.size() || obj[pos] != '{') return false;
    int depth = 0;
    bool in_str = false;
    for (size_t i = pos; i < obj.size(); i++) {
        char c = obj[i];
        if (in_str) {
            if (c == '\\') { i++; continue; }
            if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') { in_str = true; continue; }
        if (c == '{') depth++;
        else if (c == '}') {
            depth--;
            if (depth == 0) {
                out = obj.substr(pos, i - pos + 1);
                return true;
            }
        }
    }
    return false;
}

static std::string json_extract_raw_value(const std::string &obj, const std::string &key) {
    size_t pos = find_json_key_value_start(obj, key);
    if (pos == std::string::npos || pos >= obj.size()) return "";
    char c0 = obj[pos];
    if (c0 == '{' || c0 == '[') {
        char close_c = (c0 == '{') ? '}' : ']';
        int depth = 0;
        bool in_str = false;
        for (size_t i = pos; i < obj.size(); i++) {
            char c = obj[i];
            if (in_str) {
                if (c == '\\') { i++; continue; }
                if (c == '"') in_str = false;
                continue;
            }
            if (c == '"') { in_str = true; continue; }
            if (c == c0) depth++;
            else if (c == close_c) {
                depth--;
                if (depth == 0) return obj.substr(pos, i - pos + 1);
            }
        }
        return "";
    }
    if (c0 == '"') {
        std::string s;
        if (json_extract_string(obj, key, s)) return "\"" + s + "\"";
        return "";
    }
    size_t end = pos;
    while (end < obj.size() && obj[end] != ',' && obj[end] != '}' && !std::isspace(static_cast<unsigned char>(obj[end]))) {
        end++;
    }
    return obj.substr(pos, end - pos);
}

static bool contains_icase(const std::string &hay, const std::string &needle) {
    if (needle.empty()) return true;
    auto it = std::search(hay.begin(), hay.end(), needle.begin(), needle.end(),
                          [](char a, char b) {
                              return std::tolower(static_cast<unsigned char>(a)) ==
                                     std::tolower(static_cast<unsigned char>(b));
                          });
    return it != hay.end();
}

// -----------------------------------------------------------------------------
// Transport wrapper (TCP or OpenSSL TLS)
// -----------------------------------------------------------------------------
struct Transport {
    int fd = -1;
    SSL_CTX *ctx = nullptr;
    SSL *ssl = nullptr;

    ~Transport() { close_all(); }

    void close_all() {
        if (ssl) { SSL_shutdown(ssl); SSL_free(ssl); ssl = nullptr; }
        if (ctx) { SSL_CTX_free(ctx); ctx = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
    }

    bool connect_to(const PoolEndpoint &ep, bool tls_insecure, std::string &err) {
        close_all();
        struct addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        std::string port_s = std::to_string(ep.port);
        int gai = getaddrinfo(ep.host.c_str(), port_s.c_str(), &hints, &res);
        if (gai != 0 || !res) {
            err = std::string("DNS resolve failed: ") + gai_strerror(gai);
            return false;
        }

        int sock = -1;
        for (struct addrinfo *p = res; p != nullptr; p = p->ai_next) {
            sock = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
            if (sock < 0) continue;

            // Connect with 8s timeout via non-blocking connect + poll
            int flags = fcntl(sock, F_GETFL, 0);
            fcntl(sock, F_SETFL, flags | O_NONBLOCK);
            int rc = ::connect(sock, p->ai_addr, p->ai_addrlen);
            if (rc < 0 && errno != EINPROGRESS) {
                ::close(sock);
                sock = -1;
                continue;
            }
            if (rc != 0) {
                struct pollfd pfd{sock, POLLOUT, 0};
                int pr = ::poll(&pfd, 1, 8000);
                int so_err = 0;
                socklen_t slen = sizeof(so_err);
                if (pr <= 0 || getsockopt(sock, SOL_SOCKET, SO_ERROR, &so_err, &slen) < 0 || so_err != 0) {
                    ::close(sock);
                    sock = -1;
                    continue;
                }
            }
            // Restore blocking mode for TLS handshake (with socket timeouts), then switch back if needed
            fcntl(sock, F_SETFL, flags);
            struct timeval tv{8, 0};
            setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

            int one = 1;
            setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            setsockopt(sock, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
#ifdef TCP_KEEPIDLE
            int idle = 15, intvl = 5, cnt = 3;
            setsockopt(sock, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
            setsockopt(sock, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl));
            setsockopt(sock, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
#endif
            break;
        }
        freeaddrinfo(res);
        if (sock < 0) {
            err = "TCP connect failed";
            return false;
        }
        fd = sock;

        if (ep.use_tls) {
            ctx = SSL_CTX_new(TLS_client_method());
            if (!ctx) { err = "SSL_CTX_new failed"; close_all(); return false; }
            if (!tls_insecure) {
                SSL_CTX_set_default_verify_paths(ctx);
                SSL_CTX_set_verify(ctx, SSL_VERIFY_PEER, nullptr);
            } else {
                SSL_CTX_set_verify(ctx, SSL_VERIFY_NONE, nullptr);
            }
            ssl = SSL_new(ctx);
            if (!ssl) { err = "SSL_new failed"; close_all(); return false; }
            SSL_set_tlsext_host_name(ssl, ep.host.c_str());
            SSL_set_fd(ssl, fd);
            if (SSL_connect(ssl) != 1) {
                unsigned long e = ERR_get_error();
                char ebuf[256];
                ERR_error_string_n(e, ebuf, sizeof(ebuf));
                err = std::string("TLS handshake failed: ") + ebuf;
                close_all();
                return false;
            }
        }

        // Set non-blocking for responsive poll loop
        int flags = fcntl(fd, F_GETFL, 0);
        fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        return true;
    }

    bool send_all(const std::string &data) {
        size_t sent = 0;
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
        while (sent < data.size()) {
            if (std::chrono::steady_clock::now() > deadline) return false;
            ssize_t n = 0;
            if (ssl) {
                n = SSL_write(ssl, data.data() + sent, static_cast<int>(data.size() - sent));
                if (n <= 0) {
                    int se = SSL_get_error(ssl, static_cast<int>(n));
                    if (se == SSL_ERROR_WANT_WRITE || se == SSL_ERROR_WANT_READ) {
                        struct pollfd pfd{fd, static_cast<short>(se == SSL_ERROR_WANT_READ ? POLLIN : POLLOUT), 0};
                        ::poll(&pfd, 1, 100);
                        continue;
                    }
                    return false;
                }
            } else {
                n = ::send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
                if (n < 0) {
                    if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
                        struct pollfd pfd{fd, POLLOUT, 0};
                        ::poll(&pfd, 1, 100);
                        continue;
                    }
                    return false;
                }
                if (n == 0) return false;
            }
            sent += static_cast<size_t>(n);
        }
        return true;
    }

    // Returns >0 bytes read, 0 if no data ready right now, -1 on EOF/error.
    ssize_t recv_some(char *buf, size_t cap) {
        if (ssl) {
            int n = SSL_read(ssl, buf, static_cast<int>(cap));
            if (n > 0) return n;
            int se = SSL_get_error(ssl, n);
            if (se == SSL_ERROR_WANT_READ || se == SSL_ERROR_WANT_WRITE) return 0;
            return -1;
        }
        ssize_t n = ::recv(fd, buf, cap, 0);
        if (n > 0) return n;
        if (n == 0) return -1;
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) return 0;
        return -1;
    }

    bool has_buffered_tls() const {
        return ssl && SSL_pending(ssl) > 0;
    }
};

// -----------------------------------------------------------------------------
// StratumClient
// -----------------------------------------------------------------------------
StratumClient::StratumClient(std::vector<PoolEndpoint> pools,
                             std::string user,
                             std::string pass,
                             std::string agent,
                             bool tls_insecure,
                             bool drop_stale_presubmit)
    : pools_(std::move(pools)),
      user_(std::move(user)),
      pass_(std::move(pass)),
      agent_(std::move(agent)),
      tls_insecure_(tls_insecure),
      drop_stale_presubmit_(drop_stale_presubmit) {}

StratumClient::~StratumClient() { stop(); }

void StratumClient::start() {
    if (io_thread_.joinable()) return;
    stop_.store(false);
    io_thread_ = std::thread(&StratumClient::run_loop, this);
}

void StratumClient::stop() {
    stop_.store(true);
    if (io_thread_.joinable()) io_thread_.join();
}

void StratumClient::log(const std::string &level, const std::string &msg) {
    if (log_fn_) log_fn_(level, msg);
}

std::shared_ptr<const PearlJob> StratumClient::current_job() const {
    std::lock_guard<std::mutex> lk(job_mtx_);
    return current_job_;
}

StratumStats StratumClient::stats() const {
    std::lock_guard<std::mutex> lk(stats_mtx_);
    return stats_;
}

void StratumClient::submit_share(const std::shared_ptr<const PearlJob> &job,
                                 const std::vector<uint8_t> &plain_proof_bytes) {
    if (!job) return;
    PendingShare ps;
    ps.job_id = job->job_id;
    ps.job_seq = job->seq;
    ps.plain_proof_b64 = base64_encode(plain_proof_bytes.data(), plain_proof_bytes.size());
    std::lock_guard<std::mutex> lk(submit_mtx_);
    submit_q_.push(std::move(ps));
}

static std::string make_auth_msg(uint64_t id, bool object_dialect,
                                 const std::string &user, const std::string &pass,
                                 const std::string &agent) {
    std::ostringstream oss;
    if (object_dialect) {
        std::string wallet = user, worker;
        auto dot = user.find('.');
        if (dot != std::string::npos && dot > 0) {
            wallet = user.substr(0, dot);
            worker = user.substr(dot + 1);
        }
        oss << "{\"id\":" << id << ",\"method\":\"mining.authorize\",\"params\":{"
            << "\"wallet\":\"" << json_escape(wallet) << "\","
            << "\"worker\":\"" << json_escape(worker) << "\","
            << "\"pass\":\"" << json_escape(pass) << "\","
            << "\"agent\":\"" << json_escape(agent) << "\"}}\n";
    } else {
        oss << "{\"id\":" << id << ",\"method\":\"mining.authorize\",\"params\":["
            << "\"" << json_escape(user) << "\",\"" << json_escape(pass) << "\"]}\n";
    }
    return oss.str();
}

bool StratumClient::handle_notify(const std::string &params_json) {
    std::string job_id, header_hex, target_hex;
    if (!json_extract_string(params_json, "job_id", job_id) ||
        !json_extract_string(params_json, "header", header_hex) ||
        !json_extract_string(params_json, "target", target_hex)) {
        log("WARN", "mining.notify missing job_id/header/target");
        return false;
    }

    std::vector<uint8_t> hdr_bytes;
    if (!hex_decode(header_hex, hdr_bytes) || hdr_bytes.size() != 76) {
        log("WARN", "mining.notify header must be 76 bytes");
        return false;
    }

    U256 target;
    try {
        target = U256::from_be_hex(target_hex);
    } catch (...) {
        log("WARN", "mining.notify invalid target hex");
        return false;
    }
    if (target.is_zero()) {
        log("WARN", "mining.notify zero share target");
        return false;
    }

    int64_t height = 0;
    int64_t cert_v = 3;
    json_extract_int64(params_json, "height", height);
    json_extract_int64(params_json, "cert_version", cert_v);

    if (cert_v != 3) {
        log("WARN", "pool sent cert_version=" + std::to_string(cert_v) +
            " (this miner targets Pearl v3 cert_version=3; pausing work)");
        std::lock_guard<std::mutex> lk(job_mtx_);
        current_job_.reset();
        return false;
    }

    auto job = std::make_shared<PearlJob>();
    job->job_id = job_id;
    std::memcpy(job->header.data(), hdr_bytes.data(), 76);
    job->target = target;
    job->height = height;
    job->cert_version = static_cast<int>(cert_v);
    job->received_at = std::chrono::steady_clock::now();
    job->difficulty = target.difficulty();

    bool diff_or_height_changed = false;
    {
        std::lock_guard<std::mutex> lk(job_mtx_);
        if (!current_job_ || current_job_->height != job->height || current_job_->target != job->target) {
            diff_or_height_changed = true;
        }
        job->seq = next_job_seq_++;
        current_job_ = job;
    }
    {
        std::lock_guard<std::mutex> lk(stats_mtx_);
        stats_.jobs_received++;
    }

    if (diff_or_height_changed) {
        char buf[192];
        double work_ph = job->difficulty * 4294967296.0 / 1e15;
        std::snprintf(buf, sizeof(buf), "new job %s height=%lld diff=%.2f PH (raw=%.0f) cert_v=%d",
                      job->job_id.c_str(), static_cast<long long>(job->height),
                      work_ph, job->difficulty, job->cert_version);
        log("INFO", buf);
    }
    if (job_fn_) job_fn_(*job);
    return true;
}

bool StratumClient::handle_line(const std::string &line, const PoolEndpoint &ep,
                                bool &authorized, bool &auth_failed, bool &retry_obj_auth,
                                uint64_t auth_id, std::chrono::steady_clock::time_point auth_sent,
                                std::vector<InFlightSubmit> &inflight) {
    if (line.empty()) return true;

    std::string method;
    if (json_extract_string(line, "method", method)) {
        if (method == "mining.notify") {
            std::string params_obj;
            if (json_extract_subobject(line, "params", params_obj)) {
                handle_notify(params_obj);
            } else {
                log("WARN", "mining.notify without JSON object params (unsupported dialect)");
            }
        } else if (method == "mining.set_difficulty") {
            log("DEBUG", "pool sent mining.set_difficulty");
        }
        return true;
    }

    int64_t id = -1;
    if (!json_extract_int64(line, "id", id)) return true;

    std::string err_raw = json_extract_raw_value(line, "error");
    bool has_err = (!err_raw.empty() && err_raw != "null" && err_raw != "false");
    std::string res_raw = json_extract_raw_value(line, "result");

    if (static_cast<uint64_t>(id) == auth_id) {
        auto now = std::chrono::steady_clock::now();
        double rtt = std::chrono::duration<double, std::milli>(now - auth_sent).count();
        if (has_err) {
            if (contains_icase(err_raw, "object")) {
                retry_obj_auth = true;
                return true;
            }
            log("ERROR", "authorize rejected on " + ep.host + ":" + std::to_string(ep.port) + " -> " + err_raw);
            auth_failed = true;
            return false;
        }
        authorized = true;
        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            stats_.connected = true;
            stats_.active_pool = ep.host + ":" + std::to_string(ep.port);
            stats_.ping_ms = rtt;
        }
        char buf[192];
        std::snprintf(buf, sizeof(buf), "authorized %s:%u ping=%.0fms", ep.host.c_str(), ep.port, rtt);
        log("INFO", buf);
        return true;
    }

    // Match in-flight share submit
    for (auto it = inflight.begin(); it != inflight.end(); ++it) {
        if (static_cast<int64_t>(it->req_id) == id) {
            auto now = std::chrono::steady_clock::now();
            double rtt = std::chrono::duration<double, std::milli>(now - it->sent_at).count();
            bool accepted = false;
            if (!has_err) {
                if (res_raw == "true") {
                    accepted = true;
                } else if (!res_raw.empty() && res_raw[0] == '{') {
                    std::string status_s;
                    if (json_extract_string(res_raw, "status", status_s) &&
                        status_s.size() == 2 && contains_icase(status_s, "ok")) {
                        accepted = true;
                    } else if (json_extract_raw_value(res_raw, "accepted") == "true") {
                        accepted = true;
                    }
                }
            }
            if (accepted) {
                uint64_t acc = 0, rej = 0;
                {
                    std::lock_guard<std::mutex> lk(stats_mtx_);
                    stats_.accepted++;
                    stats_.ping_ms = rtt;
                    stats_.last_share_unix = static_cast<int64_t>(std::time(nullptr));
                    acc = stats_.accepted;
                    rej = stats_.rejected;
                }
                char buf[160];
                std::snprintf(buf, sizeof(buf), "ACCEPTED job=%s lat=%.0fms [A=%llu R=%llu]",
                              it->job_id.c_str(), rtt,
                              static_cast<unsigned long long>(acc),
                              static_cast<unsigned long long>(rej));
                log("INFO", buf);
            } else {
                std::string reason = has_err ? err_raw : res_raw;
                bool is_stale = contains_icase(reason, "stale") || contains_icase(reason, "job not found");
                {
                    std::lock_guard<std::mutex> lk(stats_mtx_);
                    if (is_stale) stats_.stale++;
                    else stats_.rejected++;
                }
                log("WARN", std::string(is_stale ? "STALE" : "REJECTED") +
                    " job=" + it->job_id + " reason=" + reason);
            }
            inflight.erase(it);
            return true;
        }
    }
    return true;
}

void StratumClient::run_loop() {
    if (pools_.empty()) return;
    size_t pool_idx = 0;
    int backoff_s = 1;

    while (!stop_.load()) {
        const auto &ep = pools_[pool_idx % pools_.size()];
        Transport tr;
        std::string err;
        log("INFO", "connecting " + ep.raw_url + " ...");
        if (!tr.connect_to(ep, tls_insecure_, err)) {
            log("WARN", "connect failed (" + ep.raw_url + "): " + err);
            pool_idx++;
            {
                std::lock_guard<std::mutex> lk(stats_mtx_);
                stats_.connected = false;
                stats_.reconnects++;
            }
            for (int i = 0; i < backoff_s * 20 && !stop_.load(); i++) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            backoff_s = std::min(backoff_s * 2, 15);
            continue;
        }

        backoff_s = 1;
        uint64_t next_id = 1;
        bool obj_dialect = contains_icase(ep.host, "herominers");

        // Send subscribe (non-fatal if pool ignores) + authorize
        std::string sub_msg = "{\"id\":" + std::to_string(next_id++) +
                              ",\"method\":\"mining.subscribe\",\"params\":[\"" +
                              json_escape(agent_) + "\"]}\n";
        uint64_t auth_id = next_id++;
        auto auth_sent = std::chrono::steady_clock::now();
        std::string auth_msg = make_auth_msg(auth_id, obj_dialect, user_, pass_, agent_);

        if (!tr.send_all(sub_msg) || !tr.send_all(auth_msg)) {
            log("WARN", "failed sending login to " + ep.raw_url);
            pool_idx++;
            continue;
        }

        bool authorized = false;
        bool auth_failed = false;
        bool retry_obj_auth = false;
        std::string rx_buf;
        rx_buf.reserve(8192);
        std::vector<InFlightSubmit> inflight;
        auto last_rx = std::chrono::steady_clock::now();
        auto last_ping = last_rx;

        while (!stop_.load() && !auth_failed) {
            // If server asked for object-format authorize, immediately retry once
            if (retry_obj_auth) {
                retry_obj_auth = false;
                obj_dialect = true;
                auth_id = next_id++;
                auth_sent = std::chrono::steady_clock::now();
                if (!tr.send_all(make_auth_msg(auth_id, true, user_, pass_, agent_))) break;
            }

            // Drain outgoing verified shares
            if (authorized) {
                std::queue<PendingShare> local_q;
                {
                    std::lock_guard<std::mutex> lk(submit_mtx_);
                    local_q.swap(submit_q_);
                }
                auto cur = current_job();
                while (!local_q.empty()) {
                    auto ps = std::move(local_q.front());
                    local_q.pop();
                    if (drop_stale_presubmit_ && cur && ps.job_id != cur->job_id) {
                        std::lock_guard<std::mutex> lk(stats_mtx_);
                        stats_.stale++;
                        log("DEBUG", "dropped stale share pre-submit for job " + ps.job_id);
                        continue;
                    }
                    uint64_t sid = next_id++;
                    std::ostringstream oss;
                    oss << "{\"id\":" << sid << ",\"method\":\"mining.submit\",\"params\":{"
                        << "\"worker\":\"" << json_escape(user_) << "\","
                        << "\"job_id\":\"" << json_escape(ps.job_id) << "\","
                        << "\"plain_proof\":\"" << ps.plain_proof_b64 << "\"}}\n";
                    if (!tr.send_all(oss.str())) {
                        auth_failed = true;
                        break;
                    }
                    inflight.push_back({sid, ps.job_id, std::chrono::steady_clock::now()});
                }
                if (auth_failed) break;
            }

            // Poll for incoming data (short 50ms tick keeps share submit & stop responsive!)
            bool readable = tr.has_buffered_tls();
            if (!readable) {
                struct pollfd pfd{tr.fd, POLLIN, 0};
                int pr = ::poll(&pfd, 1, 50);
                if (pr < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                if (pr > 0) {
                    readable = (pfd.revents & POLLIN) != 0;
                    if (!readable && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) break;
                }
            }

            if (readable) {
                char tmp[4096];
                ssize_t n = tr.recv_some(tmp, sizeof(tmp));
                if (n < 0) {
                    log("WARN", "pool disconnected: " + ep.raw_url);
                    break;
                }
                if (n > 0) {
                    last_rx = std::chrono::steady_clock::now();
                    rx_buf.append(tmp, static_cast<size_t>(n));
                    size_t nl = 0;
                    while ((nl = rx_buf.find('\n')) != std::string::npos) {
                        std::string line = rx_buf.substr(0, nl);
                        if (!line.empty() && line.back() == '\r') line.pop_back();
                        rx_buf.erase(0, nl + 1);
                        if (!handle_line(line, ep, authorized, auth_failed, retry_obj_auth,
                                         auth_id, auth_sent, inflight)) {
                            break;
                        }
                    }
                }
            }

            auto now = std::chrono::steady_clock::now();
            if (!authorized && now - auth_sent > std::chrono::seconds(20)) {
                log("WARN", "authorize timeout on " + ep.raw_url);
                break;
            }
            // Keepalive heartbeat when quiet > 90s (important during long NEB hops!)
            if (authorized && now - last_rx > std::chrono::seconds(90) &&
                now - last_ping > std::chrono::seconds(45)) {
                last_ping = now;
                std::string ping = "{\"id\":" + std::to_string(next_id++) +
                                   ",\"method\":\"mining.subscribe\",\"params\":[\"" +
                                   json_escape(agent_) + "\"]}\n";
                if (!tr.send_all(ping)) break;
            }
            // Hard read timeout if completely dead for > 240s
            if (now - last_rx > std::chrono::seconds(240)) {
                log("WARN", "pool idle timeout (>240s) on " + ep.raw_url);
                break;
            }
        }

        {
            std::lock_guard<std::mutex> lk(job_mtx_);
            current_job_.reset();
        }
        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            stats_.connected = false;
            if (!stop_.load()) stats_.reconnects++;
        }
        if (!stop_.load()) {
            pool_idx++;
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
    }
}

} // namespace pearl
