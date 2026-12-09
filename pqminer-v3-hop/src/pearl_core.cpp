#include "pearl_core.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>

namespace pearl {

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------
static inline uint32_t rotl32(uint32_t x, uint32_t n) {
    return (x << n) | (x >> (32u - n));
}

static inline void append_le16(std::vector<uint8_t> &out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

static inline void append_le32(std::vector<uint8_t> &out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

static inline void append_le64(std::vector<uint8_t> &out, uint64_t v) {
    for (int i = 0; i < 8; i++) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

static inline uint64_t read_le64_checked(const uint8_t *data, size_t len, size_t &pos) {
    if (pos + 8 > len) throw std::runtime_error("unexpected EOF reading u64");
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= static_cast<uint64_t>(data[pos + i]) << (8 * i);
    pos += 8;
    return v;
}

static inline uint32_t read_le32_u(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

static inline void write_le32_u(uint8_t *p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

// -----------------------------------------------------------------------------
// U256
// -----------------------------------------------------------------------------
bool U256::is_zero() const {
    for (int i = 0; i < 8; i++) if (w[i] != 0) return false;
    return true;
}

int U256::bit_length() const {
    for (int i = 7; i >= 0; i--) {
        if (w[i] != 0) {
            uint32_t x = w[i];
            int b = 0;
            while (x) { x >>= 1; b++; }
            return i * 32 + b;
        }
    }
    return 0;
}

U256 U256::max_val() {
    U256 r;
    for (int i = 0; i < 8; i++) r.w[i] = 0xFFFFFFFFu;
    return r;
}

U256 U256::from_u64(uint64_t v) {
    U256 r;
    r.w[0] = static_cast<uint32_t>(v & 0xFFFFFFFFu);
    r.w[1] = static_cast<uint32_t>(v >> 32);
    return r;
}

U256 U256::from_le_bytes(const uint8_t bytes[32]) {
    U256 r;
    for (int i = 0; i < 8; i++) r.w[i] = read_le32_u(bytes + i * 4);
    return r;
}

U256 U256::from_be_hex(const std::string &hex_in) {
    std::string s = hex_in;
    if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s = s.substr(2);
    if (s.size() > 64) {
        // Strip leading zeros if longer than 64 hex chars
        size_t nz = s.find_first_not_of('0');
        if (nz == std::string::npos) return U256::zero();
        s = s.substr(nz);
        if (s.size() > 64) throw std::runtime_error("hex value exceeds 256 bits");
    }
    if (s.size() < 64) s = std::string(64 - s.size(), '0') + s;
    std::vector<uint8_t> be;
    if (!hex_decode(s, be) || be.size() != 32) {
        throw std::runtime_error("invalid 256-bit hex string");
    }
    uint8_t le[32];
    for (int i = 0; i < 32; i++) le[i] = be[31 - i];
    return from_le_bytes(le);
}

U256 U256::shl(int bits) const {
    if (bits <= 0) return *this;
    if (bits >= 256) return U256::zero();
    U256 r;
    int ws = bits / 32;
    int bs = bits % 32;
    for (int i = 7; i >= 0; i--) {
        uint32_t v = 0;
        if (i - ws >= 0) {
            v = w[i - ws] << bs;
            if (bs > 0 && i - ws - 1 >= 0) v |= w[i - ws - 1] >> (32 - bs);
        }
        r.w[i] = v;
    }
    return r;
}

U256 U256::shr(int bits) const {
    if (bits <= 0) return *this;
    if (bits >= 256) return U256::zero();
    U256 r;
    int ws = bits / 32;
    int bs = bits % 32;
    for (int i = 0; i < 8; i++) {
        uint32_t v = 0;
        if (i + ws < 8) {
            v = w[i + ws] >> bs;
            if (bs > 0 && i + ws + 1 < 8) v |= w[i + ws + 1] << (32 - bs);
        }
        r.w[i] = v;
    }
    return r;
}

U256 U256::from_nbits(uint32_t nbits) {
    int exponent = static_cast<int>(nbits >> 24);
    uint32_t mantissa = nbits & 0x00FFFFFFu;
    if (mantissa == 0 || exponent == 0 || (mantissa & 0x00800000u) != 0) return U256::zero();
    U256 t = U256::from_u64(mantissa);
    if (exponent <= 3) return t.shr(8 * (3 - exponent));
    return t.shl(8 * (exponent - 3));
}

U256 U256::compact_round_down() const {
    if (is_zero()) return U256::zero();
    int size = (bit_length() + 7) / 8;
    U256 m = (size <= 3) ? shl(8 * (3 - size)) : shr(8 * (size - 3));
    uint32_t mantissa = m.w[0];
    if ((mantissa & 0x00800000u) != 0) {
        mantissa >>= 8;
        size++;
    }
    uint32_t nbits = (static_cast<uint32_t>(size) << 24) | (mantissa & 0x00FFFFFFu);
    return from_nbits(nbits);
}

U256 U256::mul_u64_sat(uint64_t mult) const {
    if (mult == 0 || is_zero()) return U256::zero();
    uint64_t m_lo = mult & 0xFFFFFFFFull;
    uint64_t m_hi = mult >> 32;

    uint64_t acc[10] = {};
    for (int i = 0; i < 8; i++) {
        uint64_t p0 = static_cast<uint64_t>(w[i]) * m_lo;
        acc[i] += p0 & 0xFFFFFFFFull;
        acc[i + 1] += p0 >> 32;
        if (m_hi) {
            uint64_t p1 = static_cast<uint64_t>(w[i]) * m_hi;
            acc[i + 1] += p1 & 0xFFFFFFFFull;
            acc[i + 2] += p1 >> 32;
        }
    }
    for (int i = 0; i < 9; i++) {
        acc[i + 1] += acc[i] >> 32;
        acc[i] &= 0xFFFFFFFFull;
    }
    if (acc[8] != 0 || acc[9] != 0) return U256::max_val();
    U256 r;
    for (int i = 0; i < 8; i++) r.w[i] = static_cast<uint32_t>(acc[i]);
    return r;
}

double U256::to_double() const {
    double v = 0.0;
    for (int i = 7; i >= 0; i--) {
        v = v * 4294967296.0 + static_cast<double>(w[i]);
    }
    return v;
}

double U256::difficulty() const {
    double td = to_double();
    if (td <= 0.0) return 0.0;
    // (0xFFFF << 208) = 65535.0 * 2^208
    static const double diff1 = 65535.0 * std::ldexp(1.0, 208);
    return diff1 / td;
}

int U256::cmp(const U256 &o) const {
    for (int i = 7; i >= 0; i--) {
        if (w[i] < o.w[i]) return -1;
        if (w[i] > o.w[i]) return 1;
    }
    return 0;
}

// -----------------------------------------------------------------------------
// PeriodicPattern & PearlConfig
// -----------------------------------------------------------------------------
PeriodicPattern PeriodicPattern::from_list(const std::vector<uint32_t> &pattern) {
    if (pattern.empty() || pattern[0] != 0) {
        throw std::runtime_error("pattern must be non-empty and start at 0");
    }
    std::vector<uint32_t> p = pattern;
    std::vector<std::pair<uint32_t, uint32_t>> sh;
    while (p.size() > 1) {
        bool found = false;
        for (size_t period = 1; period < p.size(); period++) {
            if (p.size() % period != 0) continue;
            uint32_t s = p[period];
            bool periodic = true;
            for (size_t i = 0; i < p.size() - period && periodic; i++) {
                periodic = (p[i] + s == p[i + period]);
            }
            if (!periodic) continue;
            sh.push_back({s, static_cast<uint32_t>(p.size() / period)});
            p.resize(period);
            found = true;
            break;
        }
        if (!found) throw std::runtime_error("pattern is not periodic");
    }
    std::reverse(sh.begin(), sh.end());
    uint32_t per = sh.empty() ? 1u : (sh.back().first * sh.back().second);
    while (sh.size() < 3) sh.push_back({per, 1u});
    if (sh.size() > 3) throw std::runtime_error("pattern exceeds 3 periodic dimensions");
    PeriodicPattern res;
    for (int i = 0; i < 3; i++) res.shape[i] = sh[i];
    return res;
}

std::array<uint8_t, 6> PeriodicPattern::to_bytes() const {
    std::array<uint8_t, 6> data{};
    uint32_t min_stride = 1;
    for (int i = 0; i < 3; i++) {
        uint32_t stride = shape[i].first;
        uint32_t length = shape[i].second;
        data[2 * i]     = static_cast<uint8_t>(stride / min_stride - 1);
        data[2 * i + 1] = static_cast<uint8_t>(length - 1);
        min_stride = stride * length;
    }
    return data;
}

uint32_t PeriodicPattern::size() const {
    return shape[0].second * shape[1].second * shape[2].second;
}

std::vector<uint32_t> PeriodicPattern::to_list() const {
    std::vector<uint32_t> res = {0};
    for (const auto &sl : shape) {
        std::vector<uint32_t> next;
        next.reserve(res.size() * sl.second);
        for (uint32_t i = 0; i < sl.second; i++) {
            for (uint32_t r : res) next.push_back(r + i * sl.first);
        }
        res.swap(next);
    }
    return res;
}

std::array<uint8_t, 52> PearlConfig::to_bytes() const {
    std::array<uint8_t, 52> b{};
    write_le32_u(b.data(), common_dim);
    b[4] = static_cast<uint8_t>(rank & 0xFFu);
    b[5] = static_cast<uint8_t>((rank >> 8) & 0xFFu);
    b[6] = 0; b[7] = 0; // Int7xInt7ToInt32
    auto rp = rows_pattern.to_bytes();
    auto cp = cols_pattern.to_bytes();
    std::memcpy(b.data() + 8, rp.data(), 6);
    std::memcpy(b.data() + 14, cp.data(), 6);
    return b; // trailing 32 bytes stay zero (dense non-MoE)
}

PearlConfig PearlConfig::default_16x16(uint32_t k) {
    std::vector<uint32_t> v(16);
    for (uint32_t i = 0; i < 16; i++) v[i] = i;
    PearlConfig c;
    c.common_dim = k;
    c.rank = 128;
    c.rows_pattern = PeriodicPattern::from_list(v);
    c.cols_pattern = PeriodicPattern::from_list(v);
    return c;
}

PearlConfig PearlConfig::per_thread_8x16(uint32_t k) {
    std::vector<uint32_t> r, c;
    for (uint32_t i = 0; i < 8; i++) r.push_back(8 * i);
    for (uint32_t j = 0; j < 8; j++) { c.push_back(8 * j); c.push_back(8 * j + 1); }
    PearlConfig cfg;
    cfg.common_dim = k;
    cfg.rank = 128;
    cfg.rows_pattern = PeriodicPattern::from_list(r);
    cfg.cols_pattern = PeriodicPattern::from_list(c);
    return cfg;
}

PearlConfig PearlConfig::per_thread_12x16(uint32_t k) {
    std::vector<uint32_t> r, c;
    for (uint32_t i = 0; i < 12; i++) r.push_back(8 * i);
    for (uint32_t j = 0; j < 8; j++) { c.push_back(8 * j); c.push_back(8 * j + 1); }
    PearlConfig cfg;
    cfg.common_dim = k;
    cfg.rank = 128;
    cfg.rows_pattern = PeriodicPattern::from_list(r);
    cfg.cols_pattern = PeriodicPattern::from_list(c);
    return cfg;
}

PearlConfig PearlConfig::per_thread_8x24(uint32_t k) {
    std::vector<uint32_t> r, c;
    for (uint32_t i = 0; i < 8; i++) r.push_back(8 * i);
    for (uint32_t j = 0; j < 12; j++) { c.push_back(8 * j); c.push_back(8 * j + 1); }
    PearlConfig cfg;
    cfg.common_dim = k;
    cfg.rank = 128;
    cfg.rows_pattern = PeriodicPattern::from_list(r);
    cfg.cols_pattern = PeriodicPattern::from_list(c);
    return cfg;
}

// -----------------------------------------------------------------------------
// PearlPow
// -----------------------------------------------------------------------------
static std::array<uint8_t, 32> make_label(const char *s) {
    std::array<uint8_t, 32> b{};
    size_t n = std::strlen(s);
    if (n > 32) n = 32;
    std::memcpy(b.data(), s, n);
    return b;
}

const std::array<uint8_t, 32> &PearlPow::seed_salt_a() {
    static const auto v = []() {
        const char *s = "pearl/cert-v3/noise-seed/A";
        return b3_hash(reinterpret_cast<const uint8_t *>(s), std::strlen(s));
    }();
    return v;
}

const std::array<uint8_t, 32> &PearlPow::seed_salt_b() {
    static const auto v = []() {
        const char *s = "pearl/cert-v3/noise-seed/B";
        return b3_hash(reinterpret_cast<const uint8_t *>(s), std::strlen(s));
    }();
    return v;
}

const std::array<uint8_t, 32> &PearlPow::label_a() {
    static const auto v = make_label("A_tensor");
    return v;
}

const std::array<uint8_t, 32> &PearlPow::label_b() {
    static const auto v = make_label("B_tensor");
    return v;
}

std::array<uint8_t, 32> PearlPow::job_key(const uint8_t header76[76], const PearlConfig &cfg) {
    uint8_t msg[76 + 52];
    std::memcpy(msg, header76, 76);
    auto cb = cfg.to_bytes();
    std::memcpy(msg + 76, cb.data(), 52);
    return b3_hash(msg, sizeof(msg));
}

static std::array<uint8_t, 32> bind_root(const std::array<uint8_t, 32> &root,
                                         uint32_t dim,
                                         const std::array<uint8_t, 32> &salt) {
    uint8_t msg[64];
    std::memset(msg, 0, sizeof(msg));
    std::memcpy(msg, root.data(), 32);
    write_le32_u(msg + 32, dim);
    return b3_hash(msg, sizeof(msg), salt.data());
}

std::pair<std::array<uint8_t, 32>, std::array<uint8_t, 32>>
PearlPow::commitments(const std::array<uint8_t, 32> &job_key,
                      const std::array<uint8_t, 32> &hash_a,
                      const std::array<uint8_t, 32> &hash_b,
                      uint32_t m, uint32_t n, bool salted) {
    auto a = salted ? bind_root(hash_a, m, seed_salt_a()) : hash_a;
    auto b = salted ? bind_root(hash_b, n, seed_salt_b()) : hash_b;

    uint8_t buf[64];
    std::memcpy(buf, job_key.data(), 32);
    std::memcpy(buf + 32, b.data(), 32);
    auto b_seed = b3_hash(buf, 64);

    std::memcpy(buf, b_seed.data(), 32);
    std::memcpy(buf + 32, a.data(), 32);
    auto a_seed = b3_hash(buf, 64);
    return {b_seed, a_seed};
}

std::array<uint8_t, 32> PearlPow::random_hash(int64_t index,
                                              const std::array<uint8_t, 32> &label,
                                              const std::array<uint8_t, 32> &key,
                                              int prepend_index) {
    uint8_t msg[64];
    std::memset(msg, 0, sizeof(msg));
    write_le32_u(msg + prepend_index * 4, static_cast<uint32_t>(1 + index));
    std::memcpy(msg + 32, label.data(), 32);
    return b3_hash(msg, 64, key.data());
}

std::vector<int8_t> PearlPow::uniform_row(const std::array<uint8_t, 32> &label,
                                          const std::array<uint8_t, 32> &key,
                                          int64_t row, int cols) {
    std::vector<int8_t> res(cols);
    int64_t start = row * cols;
    for (int64_t block = start / 32; block * 32 < start + cols; block++) {
        auto h = random_hash(block, label, key, 0);
        for (int j = 0; j < 32; j++) {
            int64_t idx = block * 32 + j;
            if (idx >= start && idx < start + cols) {
                res[static_cast<size_t>(idx - start)] = static_cast<int8_t>(static_cast<int>(h[j] & 63u) - 32);
            }
        }
    }
    return res;
}

std::vector<std::pair<uint32_t, uint32_t>>
PearlPow::permutation(const std::array<uint8_t, 32> &label,
                      const std::array<uint8_t, 32> &key, int k, int rank) {
    std::vector<std::pair<uint32_t, uint32_t>> res(k);
    uint32_t mask = static_cast<uint32_t>(rank - 1);
    for (int i = 0; i * 8 < k; i++) {
        auto h = random_hash(i, label, key, 1);
        for (int j = 0; j < 8 && i * 8 + j < k; j++) {
            uint32_t r = read_le32_u(h.data() + j * 4);
            uint32_t first = r & mask;
            uint32_t second = first ^ (1u + static_cast<uint32_t>((static_cast<uint64_t>(mask) * r) >> 32));
            res[i * 8 + j] = {first, second};
        }
    }
    return res;
}

std::vector<int8_t> PearlPow::noise_row(const std::vector<int8_t> &uniform,
                                        const std::vector<std::pair<uint32_t, uint32_t>> &perm) {
    std::vector<int8_t> res(perm.size());
    for (size_t c = 0; c < perm.size(); c++) {
        res[c] = static_cast<int8_t>(static_cast<int>(uniform[perm[c].first]) -
                                     static_cast<int>(uniform[perm[c].second]));
    }
    return res;
}

std::array<uint32_t, 16> PearlPow::jackpot(int k, int r,
                                           const std::vector<std::vector<int8_t>> &strip_a,
                                           const std::vector<std::vector<int8_t>> &strip_b,
                                           const std::vector<std::vector<int8_t>> &noise_a,
                                           const std::vector<std::vector<int8_t>> &noise_b) {
    int h = static_cast<int>(strip_a.size());
    int w = static_cast<int>(strip_b.size());
    std::vector<int32_t> acc(static_cast<size_t>(h * w), 0);
    std::array<uint32_t, 16> msg{};
    for (int ll = r; ll <= k; ll += r) {
        for (int u = 0; u < h; u++) {
            for (int v = 0; v < w; v++) {
                int32_t s = acc[u * w + v];
                for (int l = ll - r; l < ll; l++) {
                    s += (static_cast<int32_t>(strip_a[u][l]) + static_cast<int32_t>(noise_a[u][l])) *
                         (static_cast<int32_t>(strip_b[v][l]) + static_cast<int32_t>(noise_b[v][l]));
                }
                acc[u * w + v] = s;
            }
        }
        uint32_t x = 0;
        for (int32_t val : acc) x ^= static_cast<uint32_t>(val);
        int tid = (ll / r - 1) % JACKPOT_SIZE;
        msg[tid] = rotl32(msg[tid], LROT_PER_TILE) ^ x;
    }
    return msg;
}

std::array<uint8_t, 32> PearlPow::jackpot_hash(const std::array<uint32_t, 16> &msg,
                                               const std::array<uint8_t, 32> &a_seed) {
    uint8_t bytes[64];
    b3_words_to_bytes(msg.data(), 16, bytes);
    return b3_hash(bytes, 64, a_seed.data());
}

U256 PearlPow::bound(const U256 &target, const PearlConfig &cfg) {
    uint64_t mult = static_cast<uint64_t>(cfg.h()) *
                    static_cast<uint64_t>(cfg.w()) *
                    static_cast<uint64_t>(cfg.dot_length() / cfg.rank) * 128ull;
    return target.mul_u64_sat(mult);
}

// -----------------------------------------------------------------------------
// MerkleTree & MerkleProof & PlainProof
// -----------------------------------------------------------------------------
void MerkleTree::init_from_leaves(const std::array<uint8_t, 32> &key,
                                  std::vector<uint32_t> leaf_cvs,
                                  ChunkFn chunk_fn) {
    if (leaf_cvs.size() < 16 || (leaf_cvs.size() % 8) != 0) {
        throw std::runtime_error("matrix must span at least two chunks");
    }
    b3_key_words(key.data(), key_);
    chunk_fn_ = std::move(chunk_fn);
    fetch_fn_ = nullptr;
    leaves_ = static_cast<int64_t>(leaf_cvs.size() / 8);
    layers_.clear();
    layers_.push_back(std::move(leaf_cvs));

    while (layers_.back().size() > 16) {
        const auto &prev = layers_.back();
        size_t n = prev.size() / 8;
        size_t m = (n + 1) / 2;
        std::vector<uint32_t> next(m * 8);
        for (size_t i = 0; i < m; i++) {
            if (2 * i + 1 < n) {
                b3_parent_cv(key_, B3_KEYED_HASH, &prev[(2 * i) * 8], &prev[(2 * i + 1) * 8], false, &next[i * 8]);
            } else {
                std::memcpy(&next[i * 8], &prev[(2 * i) * 8], 32);
            }
        }
        layers_.push_back(std::move(next));
    }
    compute_root();
}

void MerkleTree::init_from_layers(const std::array<uint8_t, 32> &key,
                                  std::vector<std::vector<uint32_t>> layers,
                                  int64_t leaves,
                                  ChunkFn chunk_fn,
                                  FetchFn fetch_fn) {
    if (leaves < 2 || layers.empty() || layers.back().size() != 16) {
        throw std::runtime_error("invalid tree layers");
    }
    int64_t nodes = leaves;
    for (size_t l = 0; l < layers.size(); l++, nodes = (nodes + 1) / 2) {
        if (!layers[l].empty() && static_cast<int64_t>(layers[l].size()) != nodes * 8) {
            throw std::runtime_error("tree level size mismatch");
        }
        if (layers[l].empty() && !fetch_fn) {
            throw std::runtime_error("missing tree level without fetch callback");
        }
    }
    b3_key_words(key.data(), key_);
    chunk_fn_ = std::move(chunk_fn);
    fetch_fn_ = std::move(fetch_fn);
    layers_ = std::move(layers);
    leaves_ = leaves;
    compute_root();
}

void MerkleTree::update_leaf(int64_t leaf, const uint32_t cv[8]) {
    if (fetch_fn_ || layers_.empty() || layers_[0].empty()) {
        throw std::runtime_error("cannot update_leaf when tree lives on GPU");
    }
    if (leaf < 0 || leaf >= leaves_) throw std::runtime_error("leaf out of range");
    std::memcpy(&layers_[0][static_cast<size_t>(leaf) * 8], cv, 32);
    int64_t idx = leaf;
    for (size_t level = 1; level < layers_.size(); level++) {
        idx /= 2;
        const auto &below = layers_[level - 1];
        uint32_t *dst = &layers_[level][static_cast<size_t>(idx) * 8];
        if (static_cast<size_t>(16 * idx + 8) < below.size()) {
            b3_parent_cv(key_, B3_KEYED_HASH,
                         &below[static_cast<size_t>(2 * idx) * 8],
                         &below[static_cast<size_t>(2 * idx + 1) * 8],
                         false, dst);
        } else {
            std::memcpy(dst, &below[static_cast<size_t>(2 * idx) * 8], 32);
        }
    }
    compute_root();
}

std::array<uint32_t, 8> MerkleTree::node_at(int level, int64_t idx) const {
    if (!layers_[level].empty()) {
        std::array<uint32_t, 8> out;
        std::memcpy(out.data(), &layers_[level][static_cast<size_t>(idx) * 8], 32);
        return out;
    }
    return fetch_fn_(level, idx);
}

void MerkleTree::compute_root() {
    const auto &top = layers_.back();
    uint32_t r[8];
    b3_parent_cv(key_, B3_KEYED_HASH, &top[0], &top[8], true, r);
    b3_words_to_bytes(r, 8, root_.data());
}

std::vector<int64_t> MerkleTree::leaf_indices_for_rows(const std::vector<int64_t> &rows, int64_t cols) {
    std::set<int64_t> s;
    for (int64_t row : rows) {
        int64_t first = (row * cols) / static_cast<int64_t>(B3_CHUNK_LEN);
        int64_t last  = ((row + 1) * cols - 1) / static_cast<int64_t>(B3_CHUNK_LEN);
        for (int64_t i = first; i <= last; i++) s.insert(i);
    }
    return std::vector<int64_t>(s.begin(), s.end());
}

MerkleProof MerkleTree::prove(const std::vector<int64_t> &leaf_indices) const {
    std::set<int64_t> unique(leaf_indices.begin(), leaf_indices.end());
    std::vector<std::array<uint8_t, 32>> siblings;
    std::set<int64_t> current = unique;
    int64_t level_len = leaves_;
    int level = 0;

    while (level_len > 1 && !current.empty()) {
        for (int64_t i : current) {
            if (i % 2 == 1) {
                if (current.find(i - 1) == current.end()) {
                    auto nd = node_at(level, i - 1);
                    std::array<uint8_t, 32> b;
                    b3_words_to_bytes(nd.data(), 8, b.data());
                    siblings.push_back(b);
                }
            } else if (current.find(i + 1) == current.end() && i + 1 < level_len) {
                auto nd = node_at(level, i + 1);
                std::array<uint8_t, 32> b;
                b3_words_to_bytes(nd.data(), 8, b.data());
                siblings.push_back(b);
            }
        }
        std::set<int64_t> next;
        for (int64_t i : current) next.insert(i / 2);
        current.swap(next);
        level_len = (level_len + 1) / 2;
        level++;
    }

    MerkleProof p;
    p.leaf_indices.assign(unique.begin(), unique.end());
    p.leaf_data.reserve(p.leaf_indices.size());
    for (int64_t idx : p.leaf_indices) p.leaf_data.push_back(chunk_fn_(idx));
    p.total_leaves = leaves_;
    p.root = root_;
    p.siblings = std::move(siblings);
    return p;
}

bool MerkleProof::compute_root(const std::array<uint8_t, 32> &key, std::array<uint8_t, 32> &out_root) const {
    if (leaf_indices.size() != leaf_data.size() || total_leaves < 2) return false;
    uint32_t kw[8];
    b3_key_words(key.data(), kw);

    std::map<int64_t, std::array<uint32_t, 8>> current;
    for (size_t i = 0; i < leaf_indices.size(); i++) {
        std::array<uint32_t, 8> cv{};
        b3_chunk_cv(kw, B3_KEYED_HASH, leaf_data[i].data(), leaf_data[i].size(),
                    static_cast<uint64_t>(leaf_indices[i]), false, cv.data());
        current[leaf_indices[i]] = cv;
    }

    int64_t level_len = total_leaves;
    size_t sib = 0;
    auto next_sib = [&](std::array<uint32_t, 8> &out) -> bool {
        if (sib >= siblings.size()) return false;
        b3_key_words(siblings[sib++].data(), out.data());
        return true;
    };

    while (level_len > 2) {
        std::map<int64_t, std::array<uint32_t, 8>> next;
        for (const auto &kv : current) {
            int64_t i = kv.first;
            const auto &cv = kv.second;
            if (i % 2 == 0) {
                auto it = current.find(i + 1);
                if (it != current.end()) {
                    std::array<uint32_t, 8> p{};
                    b3_parent_cv(kw, B3_KEYED_HASH, cv.data(), it->second.data(), false, p.data());
                    next[i / 2] = p;
                } else if (i + 1 < level_len) {
                    std::array<uint32_t, 8> r{}, p{};
                    if (!next_sib(r)) return false;
                    b3_parent_cv(kw, B3_KEYED_HASH, cv.data(), r.data(), false, p.data());
                    next[i / 2] = p;
                } else {
                    next[i / 2] = cv;
                }
            } else if (current.find(i - 1) == current.end()) {
                std::array<uint32_t, 8> l{}, p{};
                if (!next_sib(l)) return false;
                b3_parent_cv(kw, B3_KEYED_HASH, l.data(), cv.data(), false, p.data());
                next[i / 2] = p;
            }
        }
        current.swap(next);
        level_len = (level_len + 1) / 2;
    }

    std::array<uint32_t, 8> left{}, right{};
    auto it0 = current.find(0);
    if (it0 != current.end()) left = it0->second;
    else if (!next_sib(left)) return false;

    auto it1 = current.find(1);
    if (it1 != current.end()) right = it1->second;
    else if (!next_sib(right)) return false;

    if (sib != siblings.size()) return false;
    uint32_t r[8];
    b3_parent_cv(kw, B3_KEYED_HASH, left.data(), right.data(), true, r);
    b3_words_to_bytes(r, 8, out_root.data());
    return true;
}

std::vector<uint8_t> MerkleProof::extract_bytes(int64_t start, int length) const {
    std::vector<uint8_t> result(static_cast<size_t>(length), 0);
    int64_t end = start + length;
    int64_t copied = 0;
    for (size_t i = 0; i < leaf_indices.size(); i++) {
        int64_t ls = leaf_indices[i] * static_cast<int64_t>(B3_CHUNK_LEN);
        int64_t le = ls + static_cast<int64_t>(B3_CHUNK_LEN);
        if (ls < end && start < le) {
            int64_t cs = std::max(start, ls);
            int64_t ce = std::min(end, le);
            if (static_cast<size_t>(ce - ls) > leaf_data[i].size()) {
                throw std::runtime_error("leaf chunk truncated");
            }
            std::memcpy(result.data() + (cs - start), leaf_data[i].data() + (cs - ls),
                        static_cast<size_t>(ce - cs));
            copied += ce - cs;
        }
    }
    if (copied != length) throw std::runtime_error("leaves do not cover requested bytes");
    return result;
}

void MerkleProof::encode(std::vector<uint8_t> &out) const {
    append_le64(out, static_cast<uint64_t>(leaf_data.size()));
    for (const auto &leaf : leaf_data) {
        append_le64(out, static_cast<uint64_t>(leaf.size()));
        out.insert(out.end(), leaf.begin(), leaf.end());
    }
    append_le64(out, static_cast<uint64_t>(leaf_indices.size()));
    for (int64_t idx : leaf_indices) append_le64(out, static_cast<uint64_t>(idx));
    append_le64(out, static_cast<uint64_t>(total_leaves));
    out.insert(out.end(), root.begin(), root.end());
    append_le64(out, static_cast<uint64_t>(siblings.size()));
    for (const auto &s : siblings) out.insert(out.end(), s.begin(), s.end());
}

MerkleProof MerkleProof::decode(const uint8_t *data, size_t len, size_t &pos) {
    MerkleProof p;
    uint64_t n_leaves = read_le64_checked(data, len, pos);
    if (n_leaves > (1ull << 20)) throw std::runtime_error("too many leaves");
    p.leaf_data.resize(static_cast<size_t>(n_leaves));
    for (uint64_t i = 0; i < n_leaves; i++) {
        uint64_t blen = read_le64_checked(data, len, pos);
        if (pos + blen > len) throw std::runtime_error("truncated leaf data");
        p.leaf_data[i].assign(data + pos, data + pos + blen);
        pos += static_cast<size_t>(blen);
    }
    uint64_t n_idx = read_le64_checked(data, len, pos);
    if (n_idx > (1ull << 20)) throw std::runtime_error("too many leaf indices");
    p.leaf_indices.resize(static_cast<size_t>(n_idx));
    for (uint64_t i = 0; i < n_idx; i++) p.leaf_indices[i] = static_cast<int64_t>(read_le64_checked(data, len, pos));
    p.total_leaves = static_cast<int64_t>(read_le64_checked(data, len, pos));
    if (pos + 32 > len) throw std::runtime_error("truncated root");
    std::memcpy(p.root.data(), data + pos, 32);
    pos += 32;
    uint64_t n_sib = read_le64_checked(data, len, pos);
    if (n_sib > (1ull << 20)) throw std::runtime_error("too many siblings");
    p.siblings.resize(static_cast<size_t>(n_sib));
    for (uint64_t i = 0; i < n_sib; i++) {
        if (pos + 32 > len) throw std::runtime_error("truncated sibling");
        std::memcpy(p.siblings[i].data(), data + pos, 32);
        pos += 32;
    }
    return p;
}

std::vector<uint8_t> PlainProof::serialize() const {
    std::vector<uint8_t> out;
    out.reserve(65536);
    append_le64(out, static_cast<uint64_t>(m));
    append_le64(out, static_cast<uint64_t>(n));
    append_le64(out, static_cast<uint64_t>(k));
    append_le64(out, static_cast<uint64_t>(noise_rank));
    a.encode(out);
    append_le64(out, static_cast<uint64_t>(a_rows.size()));
    for (int64_t r : a_rows) append_le64(out, static_cast<uint64_t>(r));
    bt.encode(out);
    append_le64(out, static_cast<uint64_t>(bt_rows.size()));
    for (int64_t r : bt_rows) append_le64(out, static_cast<uint64_t>(r));
    out.push_back(0); // moe: None
    return out;
}

PlainProof PlainProof::deserialize(const std::vector<uint8_t> &bytes) {
    size_t pos = 0;
    const uint8_t *d = bytes.data();
    size_t len = bytes.size();
    PlainProof p;
    p.m = static_cast<int64_t>(read_le64_checked(d, len, pos));
    p.n = static_cast<int64_t>(read_le64_checked(d, len, pos));
    p.k = static_cast<int64_t>(read_le64_checked(d, len, pos));
    p.noise_rank = static_cast<int64_t>(read_le64_checked(d, len, pos));
    p.a = MerkleProof::decode(d, len, pos);
    uint64_t na = read_le64_checked(d, len, pos);
    p.a_rows.resize(static_cast<size_t>(na));
    for (uint64_t i = 0; i < na; i++) p.a_rows[i] = static_cast<int64_t>(read_le64_checked(d, len, pos));
    p.bt = MerkleProof::decode(d, len, pos);
    uint64_t nb = read_le64_checked(d, len, pos);
    p.bt_rows.resize(static_cast<size_t>(nb));
    for (uint64_t i = 0; i < nb; i++) p.bt_rows[i] = static_cast<int64_t>(read_le64_checked(d, len, pos));
    if (pos >= len) throw std::runtime_error("missing moe tag");
    if (d[pos++] != 0) throw std::runtime_error("MoE proofs are not supported");
    if (pos != len) throw std::runtime_error("trailing bytes in PlainProof");
    return p;
}

// -----------------------------------------------------------------------------
// Verifier
// -----------------------------------------------------------------------------
std::pair<PeriodicPattern, int64_t> to_pattern(const std::vector<int64_t> &indices) {
    if (indices.empty()) throw std::runtime_error("empty indices");
    int64_t offset = indices[0];
    std::vector<uint32_t> rel;
    rel.reserve(indices.size());
    for (int64_t idx : indices) {
        if (idx < offset) throw std::runtime_error("indices not sorted");
        rel.push_back(static_cast<uint32_t>(idx - offset));
    }
    PeriodicPattern pat = PeriodicPattern::from_list(rel);
    int64_t o = offset;
    for (int i = 2; i >= 0; i--) {
        int64_t stride = pat.shape[i].first;
        int64_t length = pat.shape[i].second;
        o %= (stride * length);
        if (o >= stride) {
            throw std::runtime_error("offset is not valid for the pattern");
        }
    }
    return {pat, offset};
}

std::string verify_plain_proof(const uint8_t header76[76],
                               const PlainProof &p,
                               const U256 &share_target,
                               bool salted) {
    try {
        int k = static_cast<int>(p.k);
        int rank = static_cast<int>(p.noise_rank);
        if (p.m <= 0 || p.n <= 0 || k <= 0 || rank <= 0) return "invalid matrix dimensions";
        int64_t exp_a = (p.m * p.k + static_cast<int64_t>(B3_CHUNK_LEN) - 1) / static_cast<int64_t>(B3_CHUNK_LEN);
        int64_t exp_b = (p.n * p.k + static_cast<int64_t>(B3_CHUNK_LEN) - 1) / static_cast<int64_t>(B3_CHUNK_LEN);
        if (p.a.total_leaves != exp_a || p.bt.total_leaves != exp_b) {
            return "declared tree sizes do not match m/n/k";
        }

        auto [rows_pat, t_rows] = to_pattern(p.a_rows);
        auto [cols_pat, t_cols] = to_pattern(p.bt_rows);
        PearlConfig cfg;
        cfg.common_dim = static_cast<uint32_t>(k);
        cfg.rank = static_cast<uint16_t>(rank);
        cfg.rows_pattern = rows_pat;
        cfg.cols_pattern = cols_pat;
        if (cfg.h() * cfg.w() < 32 || cfg.h() * cfg.w() > 256) return "hash tile size out of range";

        auto rl = rows_pat.to_list();
        auto cl = cols_pat.to_list();
        uint32_t max_r = *std::max_element(rl.begin(), rl.end());
        uint32_t max_c = *std::max_element(cl.begin(), cl.end());
        if (t_rows + max_r >= p.m || t_cols + max_c >= p.n) return "tile outside matrix";

        auto jk = PearlPow::job_key(header76, cfg);
        std::array<uint8_t, 32> root_a{}, root_b{};
        if (!p.a.compute_root(jk, root_a) || root_a != p.a.root) return "A Merkle proof does not match its root";
        if (!p.bt.compute_root(jk, root_b) || root_b != p.bt.root) return "B Merkle proof does not match its root";

        int dot = cfg.dot_length();
        std::vector<std::vector<int8_t>> sa, sb;
        sa.reserve(p.a_rows.size());
        sb.reserve(p.bt_rows.size());
        for (int64_t r : p.a_rows) {
            auto raw = p.a.extract_bytes(r * k, dot);
            std::vector<int8_t> row(dot);
            for (int i = 0; i < dot; i++) {
                int8_t v = static_cast<int8_t>(raw[i]);
                if (v < -64 || v > 64) return "A matrix value out of [-64, 64]";
                row[i] = v;
            }
            sa.push_back(std::move(row));
        }
        for (int64_t r : p.bt_rows) {
            auto raw = p.bt.extract_bytes(r * k, dot);
            std::vector<int8_t> row(dot);
            for (int i = 0; i < dot; i++) {
                int8_t v = static_cast<int8_t>(raw[i]);
                if (v < -64 || v > 64) return "B matrix value out of [-64, 64]";
                row[i] = v;
            }
            sb.push_back(std::move(row));
        }

        auto [b_seed, a_seed] = PearlPow::commitments(jk, p.a.root, p.bt.root,
                                                      static_cast<uint32_t>(p.m),
                                                      static_cast<uint32_t>(p.n), salted);
        auto perm_a = PearlPow::permutation(PearlPow::label_a(), a_seed, k, rank);
        auto perm_b = PearlPow::permutation(PearlPow::label_b(), b_seed, k, rank);

        std::vector<std::vector<int8_t>> na, nb;
        na.reserve(p.a_rows.size());
        nb.reserve(p.bt_rows.size());
        for (int64_t r : p.a_rows) {
            na.push_back(PearlPow::noise_row(PearlPow::uniform_row(PearlPow::label_a(), a_seed, r, rank), perm_a));
        }
        for (int64_t r : p.bt_rows) {
            nb.push_back(PearlPow::noise_row(PearlPow::uniform_row(PearlPow::label_b(), b_seed, r, rank), perm_b));
        }

        auto msg = PearlPow::jackpot(k, rank, sa, sb, na, nb);
        auto hash = PearlPow::jackpot_hash(msg, a_seed);
        U256 h_val = U256::from_le_bytes(hash.data());
        U256 bnd = PearlPow::bound(share_target, cfg);
        return (h_val <= bnd) ? "" : "jackpot hash above bound";
    } catch (const std::exception &ex) {
        return std::string("verify exception: ") + ex.what();
    }
}

// -----------------------------------------------------------------------------
// Hex & Base64
// -----------------------------------------------------------------------------
std::string hex_encode(const uint8_t *data, size_t len) {
    static const char *HEX = "0123456789abcdef";
    std::string out;
    out.resize(len * 2);
    for (size_t i = 0; i < len; i++) {
        out[2 * i]     = HEX[(data[i] >> 4) & 0xF];
        out[2 * i + 1] = HEX[data[i] & 0xF];
    }
    return out;
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

bool hex_decode(const std::string &hex, std::vector<uint8_t> &out) {
    if ((hex.size() & 1) != 0) return false;
    out.resize(hex.size() / 2);
    for (size_t i = 0; i < out.size(); i++) {
        int hi = hex_nibble(hex[2 * i]);
        int lo = hex_nibble(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

std::string base64_encode(const uint8_t *data, size_t len) {
    static const char *T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    size_t i = 0;
    while (i + 3 <= len) {
        uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                     (static_cast<uint32_t>(data[i + 1]) << 8) |
                     static_cast<uint32_t>(data[i + 2]);
        out.push_back(T[(v >> 18) & 63]);
        out.push_back(T[(v >> 12) & 63]);
        out.push_back(T[(v >> 6) & 63]);
        out.push_back(T[v & 63]);
        i += 3;
    }
    if (i < len) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) v |= static_cast<uint32_t>(data[i + 1]) << 8;
        out.push_back(T[(v >> 18) & 63]);
        out.push_back(T[(v >> 12) & 63]);
        out.push_back((i + 1 < len) ? T[(v >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

bool base64_decode(const std::string &in, std::vector<uint8_t> &out) {
    static const int8_t DT[128] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1
    };
    out.clear();
    if ((in.size() % 4) != 0) return false;
    out.reserve((in.size() / 4) * 3);
    for (size_t i = 0; i < in.size(); i += 4) {
        int v[4];
        for (int j = 0; j < 4; j++) {
            unsigned char c = static_cast<unsigned char>(in[i + j]);
            if (c >= 128) return false;
            v[j] = DT[c];
            if (v[j] == -1) return false;
        }
        if (v[0] < 0 || v[1] < 0) return false;
        out.push_back(static_cast<uint8_t>((v[0] << 2) | (v[1] >> 4)));
        if (v[2] != -2) {
            out.push_back(static_cast<uint8_t>(((v[1] & 0xF) << 4) | (v[2] >> 2)));
            if (v[3] != -2) {
                out.push_back(static_cast<uint8_t>(((v[2] & 0x3) << 6) | v[3]));
            }
        } else if (v[3] != -2) {
            return false;
        }
    }
    return true;
}

} // namespace pearl
