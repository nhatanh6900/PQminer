#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace pearl {

static constexpr size_t B3_CHUNK_LEN = 1024;
static constexpr size_t B3_BLOCK_LEN = 64;
static constexpr size_t B3_OUT_LEN = 32;

static constexpr uint32_t B3_CHUNK_START = 1u;
static constexpr uint32_t B3_CHUNK_END = 2u;
static constexpr uint32_t B3_PARENT = 4u;
static constexpr uint32_t B3_ROOT = 8u;
static constexpr uint32_t B3_KEYED_HASH = 16u;

extern const uint32_t B3_IV[8];

void b3_compress(const uint32_t cv[8], const uint32_t block[16],
                 uint64_t counter, uint32_t block_len, uint32_t flags,
                 uint32_t cv_out[8]);

void b3_key_words(const uint8_t key32[32], uint32_t out[8]);
void b3_words_to_bytes(const uint32_t *words, size_t nwords, uint8_t *out);

void b3_chunk_cv(const uint32_t key[8], uint32_t base_flags,
                 const uint8_t *chunk, size_t len, uint64_t chunk_index,
                 bool is_root, uint32_t cv_out[8]);

void b3_parent_cv(const uint32_t key[8], uint32_t base_flags,
                  const uint32_t left[8], const uint32_t right[8],
                  bool is_root, uint32_t cv_out[8]);

std::array<uint8_t, 32> b3_hash(const uint8_t *data, size_t len,
                                const uint8_t *key32 = nullptr);

inline std::array<uint8_t, 32> b3_hash(const std::vector<uint8_t> &data,
                                       const std::array<uint8_t, 32> *key = nullptr) {
    return b3_hash(data.data(), data.size(), key ? key->data() : nullptr);
}

} // namespace pearl
