#include "pearl_blake3.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace pearl {

const uint32_t B3_IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static inline uint32_t read_le32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

static inline void write_le32(uint8_t *p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

static constexpr uint8_t B3_SCHED[7][16] = {
    { 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15},
    { 2,  6,  3, 10,  7,  0,  4, 13,  1, 11, 12,  5,  9, 14, 15,  8},
    { 3,  4, 10, 12, 13,  2,  7, 14,  6,  5,  9,  0, 11, 15,  8,  1},
    {10,  7, 12,  9, 14,  3, 13, 15,  4,  0, 11,  2,  5,  8,  1,  6},
    {12, 13,  9, 11, 15, 10, 14,  8,  7,  2,  5,  3,  0,  1,  6,  4},
    { 9, 14, 11,  5,  8, 12, 15,  1, 13,  3,  0, 10,  2,  6,  4,  7},
    {11, 15,  5,  0,  1,  9,  8,  6, 14, 10,  2, 12,  3,  4,  7, 13},
};

static inline void b3_g(uint32_t v[16], int a, int b, int c, int d, uint32_t x, uint32_t y) {
    v[a] = v[a] + v[b] + x;
    v[d] = rotr32(v[d] ^ v[a], 16);
    v[c] = v[c] + v[d];
    v[b] = rotr32(v[b] ^ v[c], 12);
    v[a] = v[a] + v[b] + y;
    v[d] = rotr32(v[d] ^ v[a], 8);
    v[c] = v[c] + v[d];
    v[b] = rotr32(v[b] ^ v[c], 7);
}

void b3_compress(const uint32_t cv[8], const uint32_t block[16],
                 uint64_t counter, uint32_t block_len, uint32_t flags,
                 uint32_t cv_out[8]) {
    uint32_t v[16];
    for (int i = 0; i < 8; i++) v[i] = cv[i];
    v[8]  = B3_IV[0];
    v[9]  = B3_IV[1];
    v[10] = B3_IV[2];
    v[11] = B3_IV[3];
    v[12] = static_cast<uint32_t>(counter);
    v[13] = static_cast<uint32_t>(counter >> 32);
    v[14] = block_len;
    v[15] = flags;

    for (int r = 0; r < 7; r++) {
        const uint8_t *s = B3_SCHED[r];
        b3_g(v, 0, 4,  8, 12, block[s[0]],  block[s[1]]);
        b3_g(v, 1, 5,  9, 13, block[s[2]],  block[s[3]]);
        b3_g(v, 2, 6, 10, 14, block[s[4]],  block[s[5]]);
        b3_g(v, 3, 7, 11, 15, block[s[6]],  block[s[7]]);
        b3_g(v, 0, 5, 10, 15, block[s[8]],  block[s[9]]);
        b3_g(v, 1, 6, 11, 12, block[s[10]], block[s[11]]);
        b3_g(v, 2, 7,  8, 13, block[s[12]], block[s[13]]);
        b3_g(v, 3, 4,  9, 14, block[s[14]], block[s[15]]);
    }
    for (int i = 0; i < 8; i++) {
        cv_out[i] = v[i] ^ v[i + 8];
    }
}

void b3_key_words(const uint8_t key32[32], uint32_t out[8]) {
    for (int i = 0; i < 8; i++) {
        out[i] = read_le32(key32 + i * 4);
    }
}

void b3_words_to_bytes(const uint32_t *words, size_t nwords, uint8_t *out) {
    for (size_t i = 0; i < nwords; i++) {
        write_le32(out + i * 4, words[i]);
    }
}

static void load_block(const uint8_t *data, size_t len, uint32_t block[16]) {
    uint8_t buf[64];
    std::memset(buf, 0, sizeof(buf));
    if (len > 0) std::memcpy(buf, data, len);
    for (int i = 0; i < 16; i++) {
        block[i] = read_le32(buf + i * 4);
    }
}

void b3_chunk_cv(const uint32_t key[8], uint32_t base_flags,
                 const uint8_t *chunk, size_t len, uint64_t chunk_index,
                 bool is_root, uint32_t cv_out[8]) {
    uint32_t cv[8];
    for (int i = 0; i < 8; i++) cv[i] = key[i];
    uint32_t block[16];
    size_t blocks = std::max<size_t>(1, (len + B3_BLOCK_LEN - 1) / B3_BLOCK_LEN);
    for (size_t b = 0; b < blocks; b++) {
        size_t start = b * B3_BLOCK_LEN;
        size_t blen = (start < len) ? std::min<size_t>(B3_BLOCK_LEN, len - start) : 0;
        load_block(blen > 0 ? chunk + start : nullptr, blen, block);
        uint32_t flags = base_flags;
        if (b == 0) flags |= B3_CHUNK_START;
        if (b + 1 == blocks) {
            flags |= B3_CHUNK_END;
            if (is_root) flags |= B3_ROOT;
        }
        b3_compress(cv, block, chunk_index, static_cast<uint32_t>(blen), flags, cv);
    }
    for (int i = 0; i < 8; i++) cv_out[i] = cv[i];
}

void b3_parent_cv(const uint32_t key[8], uint32_t base_flags,
                  const uint32_t left[8], const uint32_t right[8],
                  bool is_root, uint32_t cv_out[8]) {
    uint32_t block[16];
    for (int i = 0; i < 8; i++) block[i] = left[i];
    for (int i = 0; i < 8; i++) block[8 + i] = right[i];
    b3_compress(key, block, 0, B3_BLOCK_LEN,
                base_flags | B3_PARENT | (is_root ? B3_ROOT : 0u), cv_out);
}

std::array<uint8_t, 32> b3_hash(const uint8_t *data, size_t len, const uint8_t *key32) {
    uint32_t kw[8];
    uint32_t flags = 0;
    if (key32) {
        b3_key_words(key32, kw);
        flags = B3_KEYED_HASH;
    } else {
        for (int i = 0; i < 8; i++) kw[i] = B3_IV[i];
    }

    std::array<uint8_t, 32> out{};
    if (len <= B3_CHUNK_LEN) {
        uint32_t cv[8];
        b3_chunk_cv(kw, flags, data, len, 0, true, cv);
        b3_words_to_bytes(cv, 8, out.data());
        return out;
    }

    size_t chunks = (len + B3_CHUNK_LEN - 1) / B3_CHUNK_LEN;
    std::vector<uint32_t> cur(chunks * 8);
    for (size_t c = 0; c < chunks; c++) {
        size_t start = c * B3_CHUNK_LEN;
        size_t clen = std::min<size_t>(B3_CHUNK_LEN, len - start);
        b3_chunk_cv(kw, flags, data + start, clen, c, false, &cur[c * 8]);
    }
    while (cur.size() > 16) {
        size_t n = cur.size() / 8;
        size_t m = (n + 1) / 2;
        std::vector<uint32_t> next(m * 8);
        for (size_t i = 0; i < m; i++) {
            if (2 * i + 1 < n) {
                b3_parent_cv(kw, flags, &cur[(2 * i) * 8], &cur[(2 * i + 1) * 8], false, &next[i * 8]);
            } else {
                std::memcpy(&next[i * 8], &cur[(2 * i) * 8], 32);
            }
        }
        cur.swap(next);
    }
    uint32_t root[8];
    b3_parent_cv(kw, flags, &cur[0], &cur[8], true, root);
    b3_words_to_bytes(root, 8, out.data());
    return out;
}

} // namespace pearl
