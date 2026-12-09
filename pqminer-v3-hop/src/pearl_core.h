#pragma once

#include "pearl_blake3.h"

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace pearl {

// 256-bit unsigned integer stored as 8 little-endian 32-bit limbs (w[7] is MSB).
struct U256 {
    uint32_t w[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    bool is_zero() const;
    int bit_length() const;
    static U256 zero() { return U256{}; }
    static U256 max_val();
    static U256 from_u64(uint64_t v);
    static U256 from_le_bytes(const uint8_t bytes[32]);
    static U256 from_be_hex(const std::string &hex);
    static U256 from_nbits(uint32_t nbits);

    U256 compact_round_down() const;
    U256 mul_u64_sat(uint64_t mult) const; // saturates at 2^256 - 1
    U256 shl(int bits) const;
    U256 shr(int bits) const;
    double to_double() const;
    double difficulty() const; // (0xFFFF << 208) / target

    int cmp(const U256 &o) const;
    bool operator==(const U256 &o) const { return cmp(o) == 0; }
    bool operator!=(const U256 &o) const { return cmp(o) != 0; }
    bool operator<(const U256 &o) const { return cmp(o) < 0; }
    bool operator<=(const U256 &o) const { return cmp(o) <= 0; }
    bool operator>(const U256 &o) const { return cmp(o) > 0; }
    bool operator>=(const U256 &o) const { return cmp(o) >= 0; }
};

struct PeriodicPattern {
    std::array<std::pair<uint32_t, uint32_t>, 3> shape; // (stride, length)

    static PeriodicPattern from_list(const std::vector<uint32_t> &pattern);
    std::array<uint8_t, 6> to_bytes() const;
    uint32_t size() const;
    std::vector<uint32_t> to_list() const;
};

struct PearlConfig {
    uint32_t common_dim = 2048;
    uint16_t rank = 128;
    PeriodicPattern rows_pattern;
    PeriodicPattern cols_pattern;

    int h() const { return static_cast<int>(rows_pattern.size()); }
    int w() const { return static_cast<int>(cols_pattern.size()); }
    int dot_length() const { return static_cast<int>(common_dim - (common_dim % rank)); }
    std::array<uint8_t, 52> to_bytes() const;

    static PearlConfig default_16x16(uint32_t k = 2048);
    static PearlConfig per_thread_8x16(uint32_t k = 2048);
    static PearlConfig per_thread_12x16(uint32_t k = 2048);
    static PearlConfig per_thread_8x24(uint32_t k = 2048);
};

struct PearlPow {
    static constexpr int JACKPOT_SIZE = 16;
    static constexpr int LROT_PER_TILE = 13;
    static constexpr int8_t CONSTANT64 = 64;

    // Borrow-free SWAR 4-byte expansion for constant64 (0x40) matrices:
    // For each byte x1, x2 in [0, 63]: (x1 | 0x40) - x2 == 64 + (x1 - 32) - (x2 - 32) in [1, 127].
    static inline uint32_t swar_expand_u32(uint32_t packed4_x1, uint32_t packed4_x2) {
        return (packed4_x1 | 0x40404040u) - packed4_x2;
    }

    static const std::array<uint8_t, 32> &seed_salt_a();
    static const std::array<uint8_t, 32> &seed_salt_b();
    static const std::array<uint8_t, 32> &label_a();
    static const std::array<uint8_t, 32> &label_b();

    static std::array<uint8_t, 32> job_key(const uint8_t header76[76], const PearlConfig &cfg);
    static std::pair<std::array<uint8_t, 32>, std::array<uint8_t, 32>>
    commitments(const std::array<uint8_t, 32> &job_key,
                const std::array<uint8_t, 32> &hash_a,
                const std::array<uint8_t, 32> &hash_b,
                uint32_t m, uint32_t n, bool salted = true);

    static std::array<uint8_t, 32> random_hash(int64_t index,
                                               const std::array<uint8_t, 32> &label,
                                               const std::array<uint8_t, 32> &key,
                                               int prepend_index);

    static std::vector<int8_t> uniform_row(const std::array<uint8_t, 32> &label,
                                           const std::array<uint8_t, 32> &key,
                                           int64_t row, int cols);

    static std::vector<std::pair<uint32_t, uint32_t>>
    permutation(const std::array<uint8_t, 32> &label,
                const std::array<uint8_t, 32> &key, int k, int rank);

    static std::vector<int8_t> noise_row(const std::vector<int8_t> &uniform,
                                         const std::vector<std::pair<uint32_t, uint32_t>> &perm);

    static std::array<uint32_t, 16> jackpot(int k, int r,
                                            const std::vector<std::vector<int8_t>> &strip_a,
                                            const std::vector<std::vector<int8_t>> &strip_b,
                                            const std::vector<std::vector<int8_t>> &noise_a,
                                            const std::vector<std::vector<int8_t>> &noise_b);

    static std::array<uint8_t, 32> jackpot_hash(const std::array<uint32_t, 16> &msg,
                                                const std::array<uint8_t, 32> &a_seed);

    static U256 bound(const U256 &target, const PearlConfig &cfg);
};

struct MerkleProof {
    std::vector<std::vector<uint8_t>> leaf_data;
    std::vector<int64_t> leaf_indices;
    int64_t total_leaves = 0;
    std::array<uint8_t, 32> root{};
    std::vector<std::array<uint8_t, 32>> siblings;

    bool compute_root(const std::array<uint8_t, 32> &key, std::array<uint8_t, 32> &out_root) const;
    std::vector<uint8_t> extract_bytes(int64_t start, int length) const;
    void encode(std::vector<uint8_t> &out) const;
    static MerkleProof decode(const uint8_t *data, size_t len, size_t &pos);
};

class MerkleTree {
public:
    using ChunkFn = std::function<std::vector<uint8_t>(int64_t)>;
    using FetchFn = std::function<std::array<uint32_t, 8>(int level, int64_t idx)>;

    MerkleTree() = default;

    // Build all layers on CPU from leaf CVs (flat: leaves * 8 words).
    void init_from_leaves(const std::array<uint8_t, 32> &key,
                          std::vector<uint32_t> leaf_cvs,
                          ChunkFn chunk_fn);

    // Wrap pre-built layers (some lower layers may be empty if fetch_fn is provided).
    void init_from_layers(const std::array<uint8_t, 32> &key,
                          std::vector<std::vector<uint32_t>> layers,
                          int64_t leaves,
                          ChunkFn chunk_fn,
                          FetchFn fetch_fn = nullptr);

    void update_leaf(int64_t leaf, const uint32_t cv[8]);
    void update_node(int start_level, int64_t idx, const uint32_t cv[8]);

    const std::array<uint8_t, 32> &root() const { return root_; }
    int64_t leaves() const { return leaves_; }

    static std::vector<int64_t> leaf_indices_for_rows(const std::vector<int64_t> &rows, int64_t cols);
    MerkleProof prove(const std::vector<int64_t> &leaf_indices) const;

private:
    std::array<uint32_t, 8> node_at(int level, int64_t idx) const;
    void compute_root();

    uint32_t key_[8] = {};
    ChunkFn chunk_fn_;
    FetchFn fetch_fn_;
    std::vector<std::vector<uint32_t>> layers_;
    std::array<uint8_t, 32> root_{};
    int64_t leaves_ = 0;
};

struct PlainProof {
    int64_t m = 0;
    int64_t n = 0;
    int64_t k = 0;
    int64_t noise_rank = 128;
    MerkleProof a;
    std::vector<int64_t> a_rows;
    MerkleProof bt;
    std::vector<int64_t> bt_rows;

    std::vector<uint8_t> serialize() const;
    static PlainProof deserialize(const std::vector<uint8_t> &bytes);
};

// Returns empty string when valid, otherwise human-readable error reason.
std::string verify_plain_proof(const uint8_t header76[76],
                               const PlainProof &p,
                               const U256 &share_target,
                               bool salted = true);

std::pair<PeriodicPattern, int64_t> to_pattern(const std::vector<int64_t> &indices);

// Compute the CV of node (level, idx) in a constant-byte Merkle tree of `total_leaves` leaves.
// Used by sparse Merkle trees to synthesize lower-level siblings on CPU with 0 GPU VRAM.
std::array<uint32_t, 8> compute_const_merkle_node(const uint32_t key[8],
                                                  uint8_t fill_byte,
                                                  int64_t total_leaves,
                                                  int level, int64_t idx);

// Utilities
std::string hex_encode(const uint8_t *data, size_t len);
bool hex_decode(const std::string &hex, std::vector<uint8_t> &out);
std::string base64_encode(const uint8_t *data, size_t len);
bool base64_decode(const std::string &in, std::vector<uint8_t> &out);

// Nonce helpers (matches PQMiner v3 PearlGpu.NonceBytes / PackNonce)
inline std::array<uint8_t, 8> nonce_bytes(uint64_t nonce) {
    std::array<uint8_t, 8> b{};
    for (int j = 0; j < 8; j++) b[j] = static_cast<uint8_t>((nonce >> (6 * j)) & 63u);
    return b;
}

inline uint64_t pack_nonce(const std::array<uint8_t, 8> &b) {
    uint64_t v = 0;
    for (int j = 0; j < 8; j++) v |= static_cast<uint64_t>(b[j]) << (8 * j);
    return v;
}

} // namespace pearl
