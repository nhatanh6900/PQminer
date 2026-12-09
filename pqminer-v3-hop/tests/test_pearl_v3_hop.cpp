#include "control_server.h"
#include "nvml_monitor.h"
#include "pearl_blake3.h"
#include "pearl_core.h"
#include "stratum_client.h"

#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <random>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace pearl;

static int g_pass = 0;
static int g_fail = 0;

static void check(bool ok, const std::string &name) {
    if (ok) {
        g_pass++;
    } else {
        g_fail++;
        std::fprintf(stderr, "  [FAIL] %s\n", name.c_str());
    }
}

// -----------------------------------------------------------------------------
// 1. BLAKE3 official test vectors (all 11 lengths, unkeyed & keyed)
// -----------------------------------------------------------------------------
static void test_blake3_vectors() {
    std::printf("[TEST 1] BLAKE3 official vectors (0..102400 bytes, unkeyed + keyed)...\n");
    const uint8_t *key = reinterpret_cast<const uint8_t *>("whats the Elvish word for friend");
    struct Vec { size_t len; const char *h; const char *kh; };
    const Vec vecs[] = {
        {0,      "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262", "92b2b75604ed3c761f9d6f62392c8a9227ad0ea3f09573e783f1498a4ed60d26"},
        {1,      "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213", "6d7878dfff2f485635d39013278ae14f1454b8c0a3a2d34bc1ab38228a80c95b"},
        {64,     "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98", "ba8ced36f327700d213f120b1a207a3b8c04330528586f414d09f2f7d9ccb7e6"},
        {1023,   "10108970eeda3eb932baac1428c7a2163b0e924c9a9e25b35bba72b28f70bd11", "c951ecdf03288d0fcc96ee3413563d8a6d3589547f2c2fb36d9786470f1b9d6e"},
        {1024,   "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7", "75c46f6f3d9eb4f55ecaaee480db732e6c2105546f1e675003687c31719c7ba4"},
        {1025,   "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444", "357dc55de0c7e382c900fd6e320acc04146be01db6a8ce7210b7189bd664ea69"},
        {2048,   "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a", "879cf1fa2ea0e79126cb1063617a05b6ad9d0b696d0d757cf053439f60a99dd1"},
        {3072,   "b98cb0ff3623be03326b373de6b9095218513e64f1ee2edd2525c7ad1e5cffd2", "044a0e7b172a312dc02a4c9a818c036ffa2776368d7f528268d2e6b5df191770"},
        {7169,   "a003fc7a51754a9b3c7fae0367ab3d782dccf28855a03d435f8cfe74605e7817", "ed9b1a922c046fdb3d423ae34e143b05ca1bf28b710432857bf738bcedbfa511"},
        {31744,  "62b6960e1a44bcc1eb1a611a8d6235b6b4b78f32e7abc4fb4c6cdcce94895c47", "efa53b389ab67c593dba624d898d0f7353ab99e4ac9d42302ee64cbf9939a419"},
        {102400, "bc3e3d41a1146b069abffad3c0d44860cf664390afce4d9661f7902e7943e085", "1c35d1a5811083fd7119f5d5d1ba027b4d01c0c6c49fb6ff2cf75393ea5db4a7"},
    };
    for (const auto &v : vecs) {
        std::vector<uint8_t> in(v.len);
        for (size_t i = 0; i < v.len; i++) in[i] = static_cast<uint8_t>(i % 251);
        auto h = b3_hash(in.data(), in.size());
        auto kh = b3_hash(in.data(), in.size(), key);
        check(hex_encode(h.data(), 32) == v.h, "b3 unkeyed len=" + std::to_string(v.len));
        check(hex_encode(kh.data(), 32) == v.kh, "b3 keyed len=" + std::to_string(v.len));
    }
}

// -----------------------------------------------------------------------------
// 2. Pearl v3 seed salts, commitments, U256 compact targets, patterns
// -----------------------------------------------------------------------------
static void test_pearl_core_vectors() {
    std::printf("[TEST 2] Pearl v3 salts, commitments, U256 targets, periodic patterns...\n");
    check(hex_encode(PearlPow::seed_salt_a().data(), 32) ==
          "8249406ca0ed15169616f692fcf076f892dbdb2a7023b852f0d47719c390017b", "SEED_SALT_A");
    check(hex_encode(PearlPow::seed_salt_b().data(), 32) ==
          "11300632ec6301ca2be2af718b3f4d4f1ae9c63988e8cc044844301d71b89aa9", "SEED_SALT_B");

    std::array<uint8_t, 32> jk{}, ha{}, hb{};
    jk.fill(0x11); ha.fill(0xAA); hb.fill(0xBB);
    auto [lb, la] = PearlPow::commitments(jk, ha, hb, 192, 320, false);
    check(hex_encode(lb.data(), 32) == "add6f7ea5feebf89c8a77e2ebfa0d82442e7dbb0046dbd48971861d12fcb0177", "legacy b_seed");
    check(hex_encode(la.data(), 32) == "483b07b6f73105030b9482255f37723f3fed69ae916724ee8291848b8c28794b", "legacy a_seed");

    auto [sb, sa] = PearlPow::commitments(jk, ha, hb, 192, 320, true);
    check(hex_encode(sb.data(), 32) == "60ed9b73c5a9599b200b6cd563e7f0d5d9a67d2402d85fd4ef966c580080d0e5", "salted b_seed");
    check(hex_encode(sa.data(), 32) == "301784168005ec833ab0aa60006f7fe7faaa95307d8c1fc6819b2ffdd717eccf", "salted a_seed");

    check(U256::from_nbits(0x1d00ffff) ==
          U256::from_be_hex("00000000ffff0000000000000000000000000000000000000000000000000000"),
          "nbits 0x1d00ffff");
    check(U256::from_nbits(0x1d800000).is_zero(), "nbits negative -> zero");

    // Live HeroMiners target from sg.pearl.herominers.com:1200 (~9.01 PH)
    U256 live_t = U256::from_be_hex("00000000000007fff80000000000000000000000000000000000000000000000");
    check(live_t.compact_round_down() == live_t, "HeroMiners target is exact compact");
    check(live_t.difficulty() > 1e6, "HeroMiners difficulty positive");

    // Bound saturation edge case
    auto cfg16 = PearlConfig::default_16x16(2048);
    check(hex_encode(cfg16.rows_pattern.to_bytes().data(), 6) == "000f00000000", "16x16 pattern bytes");
    check(PearlPow::bound(U256::max_val(), cfg16) == U256::max_val(), "bound saturation");

    // PerThread8x24 (used by sm_120a pearl_gemm16_hop) valid offset checks
    auto cfg8x24 = PearlConfig::per_thread_8x24(4096);
    check(cfg8x24.h() == 8 && cfg8x24.w() == 24 && cfg8x24.dot_length() == 4096, "PerThread8x24 k=4096 shape");
    for (int lane = 0; lane < 32; lane++) {
        int r0 = 256 + (lane >> 2);
        int c0 = 192 + 2 * (lane & 3);
        std::vector<int64_t> ar, br;
        for (uint32_t x : cfg8x24.rows_pattern.to_list()) ar.push_back(r0 + x);
        for (uint32_t x : cfg8x24.cols_pattern.to_list()) br.push_back(c0 + x);
        auto [rp, ro] = to_pattern(ar);
        auto [cp, co] = to_pattern(br);
        check(ro == r0 && co == c0 && rp.size() == 8 && cp.size() == 24,
              "PerThread8x24 valid lane offset " + std::to_string(lane));
    }
    // Invalid offset must throw
    bool threw = false;
    try {
        std::vector<int64_t> bad;
        for (uint32_t x : cfg8x24.cols_pattern.to_list()) bad.push_back(1 + x); // odd col offset invalid!
        to_pattern(bad);
    } catch (...) { threw = true; }
    check(threw, "invalid PerThread8x24 odd col offset rejected");
}

// -----------------------------------------------------------------------------
// 3. Merkle tree + PlainProof bincode + base64 + end-to-end CPU verify (K=2048 & K=4096)
// -----------------------------------------------------------------------------
static MerkleTree build_cpu_tree(const std::vector<uint8_t> &data, const std::array<uint8_t, 32> &key) {
    uint32_t kw[8];
    b3_key_words(key.data(), kw);
    size_t chunks = data.size() / B3_CHUNK_LEN;
    std::vector<uint32_t> cvs(chunks * 8);
    for (size_t c = 0; c < chunks; c++) {
        b3_chunk_cv(kw, B3_KEYED_HASH, data.data() + c * B3_CHUNK_LEN, B3_CHUNK_LEN, c, false, &cvs[c * 8]);
    }
    MerkleTree tree;
    tree.init_from_leaves(key, std::move(cvs), [data](int64_t i) {
        return std::vector<uint8_t>(data.begin() + static_cast<long>(i * B3_CHUNK_LEN),
                                    data.begin() + static_cast<long>((i + 1) * B3_CHUNK_LEN));
    });
    return tree;
}

static void test_merkle_and_e2e_verify() {
    std::printf("[TEST 3] Merkle trees, update_leaf, PlainProof bincode/base64, E2E CPU verify (K=2048 & K=4096)...\n");
    std::mt19937 rng(42);
    std::array<uint8_t, 32> key{};
    std::memcpy(key.data(), "whats the Elvish word for friend", 32);

    for (int chunks : {2, 3, 5, 8, 13, 33}) {
        std::vector<uint8_t> data(static_cast<size_t>(chunks) * B3_CHUNK_LEN);
        for (auto &b : data) b = static_cast<uint8_t>(rng() & 0xFF);
        auto tree = build_cpu_tree(data, key);
        auto direct = b3_hash(data, &key);
        check(tree.root() == direct, "merkle root == b3_hash chunks=" + std::to_string(chunks));

        std::vector<int64_t> idx = {0, chunks - 1};
        if (chunks > 3) idx.push_back(chunks / 2);
        auto proof = tree.prove(idx);
        std::array<uint8_t, 32> recomputed{};
        check(proof.compute_root(key, recomputed) && recomputed == tree.root(),
              "merkle multi-leaf proof chunks=" + std::to_string(chunks));

        // Test update_leaf(0) matches full rebuild
        data[0] ^= 0x3F;
        data[7] ^= 0x15;
        uint32_t kw[8], cv0[8];
        b3_key_words(key.data(), kw);
        b3_chunk_cv(kw, B3_KEYED_HASH, data.data(), B3_CHUNK_LEN, 0, false, cv0);
        tree.update_leaf(0, cv0);
        check(tree.root() == b3_hash(data, &key), "merkle update_leaf(0) parity chunks=" + std::to_string(chunks));
    }

    // End-to-end CPU verify for BOTH K=2048 (Default16x16) and K=4096 (PerThread8x24)
    for (int k : {2048, 4096}) {
        int m = (k == 2048) ? 48 : 64;
        int n = (k == 2048) ? 32 : 96;
        PearlConfig cfg = (k == 2048) ? PearlConfig::default_16x16(2048) : PearlConfig::per_thread_8x24(4096);
        uint8_t header[76];
        for (int i = 0; i < 76; i++) header[i] = static_cast<uint8_t>(rng() & 0xFF);

        std::vector<uint8_t> a(static_cast<size_t>(m * k), static_cast<uint8_t>(63));
        std::vector<uint8_t> bt(static_cast<size_t>(n * k), static_cast<uint8_t>(63));
        auto nb = nonce_bytes(0xABCDEF1234ull);
        std::memcpy(a.data(), nb.data(), 8);

        auto jk = PearlPow::job_key(header, cfg);
        auto tree_a = build_cpu_tree(a, jk);
        auto tree_b = build_cpu_tree(bt, jk);
        auto [b_seed, a_seed] = PearlPow::commitments(jk, tree_a.root(), tree_b.root(), m, n, true);
        auto perm_a = PearlPow::permutation(PearlPow::label_a(), a_seed, k, cfg.rank);
        auto perm_b = PearlPow::permutation(PearlPow::label_b(), b_seed, k, cfg.rank);

        auto rlist = cfg.rows_pattern.to_list();
        auto clist = cfg.cols_pattern.to_list();
        std::vector<int64_t> a_rows, b_rows;
        for (uint32_t r : rlist) a_rows.push_back(r);
        for (uint32_t c : clist) b_rows.push_back(c);

        std::vector<std::vector<int8_t>> sa, sb, na, nb_mat;
        for (int64_t r : a_rows) {
            sa.emplace_back(a.begin() + static_cast<long>(r * k), a.begin() + static_cast<long>((r + 1) * k));
            na.push_back(PearlPow::noise_row(PearlPow::uniform_row(PearlPow::label_a(), a_seed, r, cfg.rank), perm_a));
        }
        for (int64_t c : b_rows) {
            sb.emplace_back(bt.begin() + static_cast<long>(c * k), bt.begin() + static_cast<long>((c + 1) * k));
            nb_mat.push_back(PearlPow::noise_row(PearlPow::uniform_row(PearlPow::label_b(), b_seed, c, cfg.rank), perm_b));
        }

        auto msg = PearlPow::jackpot(k, cfg.rank, sa, sb, na, nb_mat);
        auto h = PearlPow::jackpot_hash(msg, a_seed);
        U256 hval = U256::from_le_bytes(h.data());
        U256 easy_target = U256::max_val().shr(1);
        U256 hard_target = U256::from_u64(1);

        PlainProof p;
        p.m = m; p.n = n; p.k = k; p.noise_rank = cfg.rank;
        p.a = tree_a.prove(MerkleTree::leaf_indices_for_rows(a_rows, k));
        p.a_rows = a_rows;
        p.bt = tree_b.prove(MerkleTree::leaf_indices_for_rows(b_rows, k));
        p.bt_rows = b_rows;

        auto bytes = p.serialize();
        auto b64 = base64_encode(bytes.data(), bytes.size());
        std::vector<uint8_t> decoded_bytes;
        check(base64_decode(b64, decoded_bytes) && decoded_bytes == bytes, "base64 round-trip k=" + std::to_string(k));

        auto p2 = PlainProof::deserialize(decoded_bytes);
        check(p2.serialize() == bytes, "PlainProof bincode round-trip k=" + std::to_string(k));
        check(verify_plain_proof(header, p2, easy_target, true).empty(),
              "E2E verify valid share k=" + std::to_string(k));
        if (hval > PearlPow::bound(hard_target, cfg)) {
            check(!verify_plain_proof(header, p2, hard_target, true).empty(),
                  "E2E reject hard target k=" + std::to_string(k));
        }
        p2.a.leaf_data[0][5] ^= 1;
        check(!verify_plain_proof(header, p2, easy_target, true).empty(),
              "E2E reject tampered leaf k=" + std::to_string(k));
    }
}

// -----------------------------------------------------------------------------
// 3b. Phase 3 Regression: constant64 (0x40), SWAR borrow-free math,
//     logicalM = searchM + 1 + Zero-CV Cache + Incremental A Root Patch
// -----------------------------------------------------------------------------
static void test_constant64_swar_and_logical_m() {
    std::printf("[TEST 3b] Phase 3: constant64 (0x40) SWAR math, logicalM=searchM+1, Incremental A Root Patch...\n");

    // 1. Exhaustive borrow-free SWAR check across all 64*64 = 4096 pairs in all 4 lanes
    bool swar_exhaustive_ok = true;
    for (uint32_t a = 0; a < 64 && swar_exhaustive_ok; a++) {
        for (uint32_t b = 0; b < 64 && swar_exhaustive_ok; b++) {
            uint32_t x1 = a | (a << 8) | (a << 16) | (a << 24);
            uint32_t x2 = b | (b << 8) | (b << 16) | (b << 24);
            uint32_t sw = PearlPow::swar_expand_u32(x1, x2);
            int expected = 64 + (static_cast<int>(a) - 32) - (static_cast<int>(b) - 32);
            for (int lane = 0; lane < 4; lane++) {
                int got = static_cast<int>(static_cast<int8_t>((sw >> (8 * lane)) & 0xFFu));
                if (got != expected || got < 1 || got > 127) {
                    swar_exhaustive_ok = false;
                    break;
                }
            }
        }
    }
    check(swar_exhaustive_ok, "SWAR (x1 | 0x40404040) - x2 exhaustive 64x64x4 lanes bit-exact");

    // Mixed random 4-lane SWAR parity against PearlPow::uniform_row / noise_row
    std::mt19937 rng(1337);
    bool swar_mixed_ok = true;
    for (int t = 0; t < 1000; t++) {
        uint32_t x1 = 0, x2 = 0;
        int exp_lane[4]{};
        for (int lane = 0; lane < 4; lane++) {
            uint32_t u1 = rng() & 63u;
            uint32_t u2 = rng() & 63u;
            x1 |= (u1 << (8 * lane));
            x2 |= (u2 << (8 * lane));
            exp_lane[lane] = 64 + (static_cast<int>(u1) - 32) - (static_cast<int>(u2) - 32);
        }
        uint32_t sw = PearlPow::swar_expand_u32(x1, x2);
        for (int lane = 0; lane < 4; lane++) {
            int8_t got = static_cast<int8_t>((sw >> (8 * lane)) & 0xFFu);
            if (static_cast<int>(got) != exp_lane[lane]) swar_mixed_ok = false;
        }
    }
    check(swar_mixed_ok, "SWAR mixed 4-lane cross-lane borrow-free parity (1000 vectors)");

    // 2. logicalM = searchM + 1 + Zero-CV Cache + Incremental A Root Patch + E2E verify across K=2048..32768
    uint8_t header[76];
    for (int i = 0; i < 76; i++) header[i] = static_cast<uint8_t>(i * 19 + 7);

    for (int k : {2048, 4096, 8192, 16384, 32768}) {
        int search_m = 64;
        int logical_m = search_m + 1;
        int n = 96; // PerThread8x24 spans cols 0..89 -> requires n >= 90
        PearlConfig cfg = PearlConfig::per_thread_8x24(static_cast<uint32_t>(k));
        auto jk = PearlPow::job_key(header, cfg);

        std::vector<uint8_t> full_a(static_cast<size_t>(logical_m) * k, static_cast<uint8_t>(PearlPow::CONSTANT64));
        std::vector<uint8_t> full_bt(static_cast<size_t>(n) * k, static_cast<uint8_t>(PearlPow::CONSTANT64));
        auto tree_a = build_cpu_tree(full_a, jk);
        auto tree_b = build_cpu_tree(full_bt, jk);

        int64_t nonce_leaf = (static_cast<int64_t>(search_m) * k) / static_cast<int64_t>(B3_CHUNK_LEN);
        uint64_t nonce = 0x55AA123400ull + static_cast<uint64_t>(k);
        auto nb = nonce_bytes(nonce);

        // Incremental A Root Patch on nonce_leaf
        std::vector<uint8_t> c_nonce(B3_CHUNK_LEN, static_cast<uint8_t>(PearlPow::CONSTANT64));
        std::memcpy(c_nonce.data(), nb.data(), 8);
        uint32_t kw[8], cv[8];
        b3_key_words(jk.data(), kw);
        b3_chunk_cv(kw, B3_KEYED_HASH, c_nonce.data(), c_nonce.size(), static_cast<uint64_t>(nonce_leaf), false, cv);
        tree_a.update_leaf(nonce_leaf, cv);

        // Reference full-tree rebuild with nonce written into row `search_m`
        std::memcpy(full_a.data() + static_cast<size_t>(search_m) * k, nb.data(), 8);
        auto direct_root = b3_hash(full_a, &jk);
        check(tree_a.root() == direct_root,
              "Incremental A Root Patch matches full b3_hash k=" + std::to_string(k));

        // Verify PlainProof for tile at (0, 0) using SWAR-expanded values
        auto [b_seed, a_seed] = PearlPow::commitments(jk, tree_a.root(), tree_b.root(), logical_m, n, true);
        auto perm_a = PearlPow::permutation(PearlPow::label_a(), a_seed, k, cfg.rank);
        auto perm_b = PearlPow::permutation(PearlPow::label_b(), b_seed, k, cfg.rank);

        auto rlist = cfg.rows_pattern.to_list();
        auto clist = cfg.cols_pattern.to_list();
        std::vector<int64_t> a_rows, b_rows;
        for (uint32_t r : rlist) {
            check(static_cast<int>(r) < search_m, "checker row strictly below nonce row");
            a_rows.push_back(r);
        }
        for (uint32_t c : clist) b_rows.push_back(c);

        std::vector<std::vector<int8_t>> sa(a_rows.size(), std::vector<int8_t>(k, PearlPow::CONSTANT64));
        std::vector<std::vector<int8_t>> sb(b_rows.size(), std::vector<int8_t>(k, PearlPow::CONSTANT64));
        std::vector<std::vector<int8_t>> na, nb_mat;
        for (int64_t r : a_rows) {
            na.push_back(PearlPow::noise_row(PearlPow::uniform_row(PearlPow::label_a(), a_seed, r, cfg.rank), perm_a));
        }
        for (int64_t c : b_rows) {
            nb_mat.push_back(PearlPow::noise_row(PearlPow::uniform_row(PearlPow::label_b(), b_seed, c, cfg.rank), perm_b));
        }

        // Verify SWAR on-chip expansion matches scalar sa+na and sb+nb_mat!
        auto ua_row0 = PearlPow::uniform_row(PearlPow::label_a(), a_seed, a_rows[0], cfg.rank);
        bool row_swar_ok = true;
        for (int c = 0; c < k; c += 4) {
            uint32_t px1 = 0, px2 = 0;
            for (int l = 0; l < 4; l++) {
                uint32_t v1 = static_cast<uint32_t>(static_cast<int>(ua_row0[perm_a[c + l].first]) + 32);
                uint32_t v2 = static_cast<uint32_t>(static_cast<int>(ua_row0[perm_a[c + l].second]) + 32);
                px1 |= (v1 << (8 * l));
                px2 |= (v2 << (8 * l));
            }
            uint32_t sw = PearlPow::swar_expand_u32(px1, px2);
            for (int l = 0; l < 4; l++) {
                int8_t got = static_cast<int8_t>((sw >> (8 * l)) & 0xFFu);
                int8_t ref = static_cast<int8_t>(sa[0][c + l] + na[0][c + l]);
                if (got != ref) row_swar_ok = false;
            }
        }
        check(row_swar_ok, "Compact SWAR expansion matches scalar A+noise_A k=" + std::to_string(k));

        PlainProof p;
        p.m = logical_m; p.n = n; p.k = k; p.noise_rank = cfg.rank;
        p.a = tree_a.prove(MerkleTree::leaf_indices_for_rows(a_rows, k));
        p.a_rows = a_rows;
        p.bt = tree_b.prove(MerkleTree::leaf_indices_for_rows(b_rows, k));
        p.bt_rows = b_rows;

        U256 easy_target = U256::max_val().shr(1);
        check(verify_plain_proof(header, p, easy_target, true).empty(),
              "E2E verify constant64 logicalM=searchM+1 k=" + std::to_string(k));
    }
}

// -----------------------------------------------------------------------------
// 4. ControlServer: HTTP (/pause, /resume, /control/pause, /control/resume, /summary, X-API-Key)
//    + Unix socket (PING, PAUSE, RESUME, SUMMARY, bad cmd)
//    + SIGUSR1 / SIGUSR2 + 50x rapid hop stress
// -----------------------------------------------------------------------------
static std::string http_request(uint16_t port, const std::string &req) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return "";
    struct sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons(port);
    if (connect(fd, reinterpret_cast<struct sockaddr *>(&a), sizeof(a)) != 0) {
        ::close(fd);
        return "";
    }
    ssize_t ignored = send(fd, req.data(), req.size(), 0);
    (void)ignored;
    std::string resp;
    char buf[4096];
    while (true) {
        ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return resp;
}

static std::string unix_request(const std::string &sock_path, const std::string &cmd) {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return "";
    struct sockaddr_un a{};
    a.sun_family = AF_UNIX;
    std::strncpy(a.sun_path, sock_path.c_str(), sizeof(a.sun_path) - 1);
    if (connect(fd, reinterpret_cast<struct sockaddr *>(&a), sizeof(a)) != 0) {
        ::close(fd);
        return "";
    }
    std::string wire = cmd + "\n";
    ssize_t ignored = send(fd, wire.data(), wire.size(), 0);
    (void)ignored;
    std::string resp;
    char buf[4096];
    while (true) {
        ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
        if (resp.find('\n') != std::string::npos) break;
    }
    ::close(fd);
    return resp;
}

static ControlServer *g_test_ctl = nullptr;
static void test_sig_usr1(int) { if (g_test_ctl) g_test_ctl->notify_signal_pause(); }
static void test_sig_usr2(int) { if (g_test_ctl) g_test_ctl->notify_signal_resume(); }

static void test_control_plane() {
    std::printf("[TEST 4] Control plane: HTTP API, X-API-Key, Unix socket, SIGUSR1/2, 50x rapid hops...\n");
    std::atomic<bool> paused{false};
    std::atomic<uint64_t> pcnt{0}, rcnt{0};

    ControlCallbacks cbs;
    cbs.on_pause = [&]() {
        paused.store(true);
        PauseReply r;
        r.ok = true; r.paused = true; r.latency_us = 120; r.count = ++pcnt;
        return r;
    };
    cbs.on_resume = [&]() {
        paused.store(false);
        PauseReply r;
        r.ok = true; r.paused = false; r.latency_us = 45; r.count = ++rcnt;
        r.job_id = "00000001_2097152"; r.height = 154525;
        return r;
    };
    cbs.on_summary = [&]() {
        return std::string("{\"coin\":\"pearl\",\"paused\":") + (paused.load() ? "true" : "false") +
               ",\"dev_fee_pct\":0.0}";
    };
    cbs.is_paused = [&]() { return paused.load(); };

    uint16_t port = 19451;
    std::string sock = "/tmp/test-pqminer-v3-hop-" + std::to_string(getpid()) + ".sock";
    ControlServer ctl(port, "secret-hop-key", sock, cbs);
    std::string err;
    check(ctl.start(err), "ControlServer start (" + err + ")");

    // HTTP /summary works without key
    auto r_sum = http_request(port, "GET /summary HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    check(r_sum.find("200 OK") != std::string::npos && r_sum.find("\"paused\":false") != std::string::npos,
          "HTTP GET /summary");

    // HTTP /control/pause WITHOUT key -> 401
    auto r_unauth = http_request(port, "POST /control/pause HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n\r\n{}");
    check(r_unauth.find("401 Unauthorized") != std::string::npos && !paused.load(),
          "HTTP /control/pause rejects missing X-API-Key");

    // HTTP /control/pause WITH key -> 200 & paused=true (matches neb-combined-miner --pause-mode api!)
    auto r_p = http_request(port, "POST /control/pause HTTP/1.1\r\nHost: 127.0.0.1\r\nX-API-Key: secret-hop-key\r\nContent-Length: 2\r\n\r\n{}");
    check(r_p.find("200 OK") != std::string::npos && r_p.find("\"paused\":true") != std::string::npos && paused.load(),
          "HTTP POST /control/pause with X-API-Key");

    // HTTP /control/resume WITH key -> 200 & paused=false
    auto r_r = http_request(port, "POST /control/resume HTTP/1.1\r\nHost: 127.0.0.1\r\nX-API-Key: secret-hop-key\r\nContent-Length: 2\r\n\r\n{}");
    check(r_r.find("200 OK") != std::string::npos && r_r.find("\"paused\":false") != std::string::npos && !paused.load(),
          "HTTP POST /control/resume with X-API-Key");

    // HTTP /pause and /resume aliases
    auto r_p2 = http_request(port, "POST /pause HTTP/1.1\r\nHost: 127.0.0.1\r\nX-API-Key: secret-hop-key\r\n\r\n");
    check(r_p2.find("200 OK") != std::string::npos && paused.load(), "HTTP POST /pause alias");
    auto r_r2 = http_request(port, "POST /resume HTTP/1.1\r\nHost: 127.0.0.1\r\nX-API-Key: secret-hop-key\r\n\r\n");
    check(r_r2.find("200 OK") != std::string::npos && !paused.load(), "HTTP POST /resume alias");

    // HTTP LF-only headers + Authorization: Bearer fallback
    auto r_lf = http_request(port, "POST /control/pause HTTP/1.1\nHost: 127.0.0.1\nX-API-Key: secret-hop-key\n\n");
    check(r_lf.find("200 OK") != std::string::npos && paused.load(), "HTTP LF-only headers with X-API-Key");
    auto r_br = http_request(port, "POST /control/resume HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-hop-key\r\n\r\n");
    check(r_br.find("200 OK") != std::string::npos && !paused.load(), "HTTP Authorization: Bearer key");

    // HTTP split-packet POST with Content-Length: 2 (headers first, "{}" sent 10ms later -> must drain body & no RST!)
    {
        int sfd = socket(AF_INET, SOCK_STREAM, 0);
        struct sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        a.sin_port = htons(port);
        bool connected = (sfd >= 0 && connect(sfd, reinterpret_cast<struct sockaddr *>(&a), sizeof(a)) == 0);
        std::string hdrs =
            "POST /control/pause HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "X-API-Key: secret-hop-key\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 2\r\n"
            "Connection: close\r\n\r\n";
        std::string resp;
        if (connected) {
            ssize_t ign1 = send(sfd, hdrs.data(), hdrs.size(), 0);
            (void)ign1;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            ssize_t ign2 = send(sfd, "{}", 2, 0);
            (void)ign2;
            char buf[2048];
            while (true) {
                ssize_t n = recv(sfd, buf, sizeof(buf), 0);
                if (n <= 0) break;
                resp.append(buf, static_cast<size_t>(n));
            }
        }
        if (sfd >= 0) ::close(sfd);
        check(connected && resp.find("200 OK") != std::string::npos && paused.load(),
              "HTTP split-packet POST drains Content-Length body cleanly");
        http_request(port, "POST /control/resume HTTP/1.1\r\nHost: 127.0.0.1\r\nX-API-Key: secret-hop-key\r\n\r\n");
    }

    // HTTP 503 when pause fails (e.g., drain_timeout)
    {
        ControlCallbacks fail_cbs;
        fail_cbs.on_pause = []() {
            PauseReply r;
            r.ok = false; r.paused = true; r.latency_us = 500123; r.note = "drain_timeout";
            return r;
        };
        ControlServer ctl503(19452, "", "", fail_cbs);
        std::string e503;
        check(ctl503.start(e503), "ControlServer 503 test start");
        auto r503 = http_request(19452, "POST /control/pause HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        check(r503.find("503 Service Unavailable") != std::string::npos && r503.find("drain_timeout") != std::string::npos,
              "HTTP 503 returned on pause drain_timeout");
        ctl503.stop();
    }

    // HTTP 404 unknown route
    auto r_404 = http_request(port, "GET /nonexistent HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    check(r_404.find("404 Not Found") != std::string::npos, "HTTP 404 unknown route");

    // Unix socket PING, PAUSE, STATUS, RESUME, bad command
    auto u_ping = unix_request(sock, "PING");
    check(u_ping.find("\"pong\":true") != std::string::npos, "Unix socket PING");
    auto u_p = unix_request(sock, "PAUSE");
    check(u_p.find("\"paused\":true") != std::string::npos && paused.load(), "Unix socket PAUSE");
    auto u_st = unix_request(sock, "STATUS");
    check(u_st.find("\"paused\":true") != std::string::npos, "Unix socket STATUS");
    auto u_r = unix_request(sock, "RESUME");
    check(u_r.find("\"paused\":false") != std::string::npos && !paused.load(), "Unix socket RESUME");
    auto u_bad = unix_request(sock, "BOGUS");
    check(u_bad.find("\"ok\":false") != std::string::npos, "Unix socket unknown command");

    // SIGUSR1 / SIGUSR2
    g_test_ctl = &ctl;
    std::signal(SIGUSR1, test_sig_usr1);
    std::signal(SIGUSR2, test_sig_usr2);
    ::kill(getpid(), SIGUSR1);
    for (int i = 0; i < 40 && !paused.load(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    check(paused.load(), "SIGUSR1 pauses cleanly");
    ::kill(getpid(), SIGUSR2);
    for (int i = 0; i < 40 && paused.load(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    check(!paused.load(), "SIGUSR2 resumes cleanly");

    // 50x rapid Unix socket pause/resume stress test
    bool rapid_ok = true;
    for (int i = 0; i < 50; i++) {
        if (unix_request(sock, "PAUSE").find("\"paused\":true") == std::string::npos || !paused.load()) {
            rapid_ok = false; break;
        }
        if (unix_request(sock, "RESUME").find("\"paused\":false") == std::string::npos || paused.load()) {
            rapid_ok = false; break;
        }
    }
    check(rapid_ok, "50x rapid PAUSE/RESUME hop stress test");

    g_test_ctl = nullptr;
    ctl.stop();
}

// -----------------------------------------------------------------------------
// 5. Mock HeroMiners Stratum test: failover, object-auth auto-detect,
//    warm job updates while paused, share submit & stale drop
// -----------------------------------------------------------------------------
static void test_mock_stratum() {
    std::printf("[TEST 5] Mock Stratum: failover, object-auth, warm job updates, submit & stale drop...\n");

    // Create mock Stratum TCP server on ephemeral loopback port
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    check(bind(lfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0, "mock stratum bind");
    check(listen(lfd, 4) == 0, "mock stratum listen");
    socklen_t alen = sizeof(addr);
    getsockname(lfd, reinterpret_cast<struct sockaddr *>(&addr), &alen);
    uint16_t mock_port = ntohs(addr.sin_port);

    std::atomic<bool> srv_stop{false};
    std::atomic<int> submits_received{0};
    std::string last_submit_job;
    std::mutex srv_mtx;

    std::thread srv([&]() {
        struct timeval tv{3, 0};
        setsockopt(lfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        int cfd = accept(lfd, nullptr, nullptr);
        if (cfd < 0) return;
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        std::string rx;
        char buf[4096];
        bool authed = false;
        bool close_now = false;
        while (!srv_stop.load() && !close_now) {
            ssize_t n = recv(cfd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            rx.append(buf, static_cast<size_t>(n));
            size_t nl;
            while ((nl = rx.find('\n')) != std::string::npos) {
                std::string line = rx.substr(0, nl);
                rx.erase(0, nl + 1);
                std::string method;
                int64_t id = 0;
                json_extract_string(line, "method", method);
                json_extract_int64(line, "id", id);

                if (method == "mining.subscribe") {
                    std::string r = "{\"id\":" + std::to_string(id) + ",\"error\":null,\"result\":true}\n";
                    send(cfd, r.data(), r.size(), 0);
                } else if (method == "mining.authorize") {
                    // Simulate HeroMiners requiring object params when host isn't "herominers"
                    std::string pobj;
                    if (!json_extract_subobject(line, "params", pobj)) {
                        std::string r = "{\"id\":" + std::to_string(id) +
                                        ",\"error\":{\"code\":20,\"msg\":\"params must be an object\"},\"result\":null}\n";
                        send(cfd, r.data(), r.size(), 0);
                    } else {
                        authed = true;
                        std::string r = "{\"id\":" + std::to_string(id) + ",\"error\":null,\"result\":true}\n";
                        send(cfd, r.data(), r.size(), 0);
                        // Send exact live HeroMiners cert_version=3 job #1
                        std::string j1 =
                            "{\"id\":null,\"method\":\"mining.notify\",\"params\":{"
                            "\"job_id\":\"00000001_2097152\","
                            "\"header\":\"00000020659734ea4591c8f62f6521a540b8a65476c2424467c4aa12873508d8"
                            "38431a4037d39a018df9a609b537fac8f51d761ea02f28ec2f4feffe50800cf6a734d75362e6186b800d3f17\","
                            "\"target\":\"00000000000007fff80000000000000000000000000000000000000000000000\","
                            "\"height\":154525,\"cert_version\":3}}\n";
                        send(cfd, j1.data(), j1.size(), 0);
                        std::this_thread::sleep_for(std::chrono::milliseconds(150));
                        // Push job #2 (simulating new job arriving while GPU is paused!)
                        std::string j2 =
                            "{\"id\":null,\"method\":\"mining.notify\",\"params\":{"
                            "\"job_id\":\"00000002_2097152\","
                            "\"header\":\"00000020111111114591c8f62f6521a540b8a65476c2424467c4aa12873508d8"
                            "38431a4037d39a018df9a609b537fac8f51d761ea02f28ec2f4feffe50800cf6a734d75362e6186b800d3f17\","
                            "\"target\":\"00000000000007fff80000000000000000000000000000000000000000000000\","
                            "\"height\":154526,\"cert_version\":3}}\n";
                        send(cfd, j2.data(), j2.size(), 0);
                    }
                } else if (method == "mining.submit" && authed) {
                    std::string pobj, jid;
                    if (json_extract_subobject(line, "params", pobj)) {
                        json_extract_string(pobj, "job_id", jid);
                    }
                    {
                        std::lock_guard<std::mutex> lk(srv_mtx);
                        last_submit_job = jid;
                    }
                    int sub_idx = submits_received.fetch_add(1);
                    std::string r;
                    if (sub_idx == 0) {
                        r = "{\"id\":" + std::to_string(id) + ",\"error\":null,\"result\":true}\n";
                    } else if (sub_idx == 1) {
                        // Pretty-printed JSON with space after colon must still be accepted!
                        r = "{\"id\":" + std::to_string(id) + ",\"error\":null,\"result\":{\"status\": \"OK\"}}\n";
                    } else {
                        // Final share rejected right before server closes socket (POLLIN|POLLHUP test!)
                        r = "{\"id\":" + std::to_string(id) + ",\"error\":{\"code\":23,\"msg\":\"low diff\"},\"result\":null}\n";
                        send(cfd, r.data(), r.size(), 0);
                        close_now = true;
                        break;
                    }
                    send(cfd, r.data(), r.size(), 0);
                }
            }
        }
        ::close(cfd);
    });

    // Pool #1 is dead port (tests automatic failover!), Pool #2 is our mock server!
    PoolEndpoint bad_ep, good_ep;
    std::string perr;
    check(parse_pool_url("stratum+tcp://127.0.0.1:1", bad_ep, perr), "parse bad pool url");
    check(parse_pool_url("stratum+tcp://127.0.0.1:" + std::to_string(mock_port), good_ep, perr), "parse mock pool url");

    StratumClient client({bad_ep, good_ep}, "prl1testwallet.rig0", "x", "PQMiner-V3-Hop-Test", false, true);
    client.start();

    // Wait for failover + auto-object-auth + job #2 warm arrival
    std::shared_ptr<const PearlJob> j;
    for (int i = 0; i < 60; i++) {
        j = client.current_job();
        if (j && j->job_id == "00000002_2097152") break;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    check(j != nullptr && j->job_id == "00000002_2097152" && j->height == 154526 && j->cert_version == 3,
          "failover + auto object-auth + warm job #2 update");

    // Submit a stale share for job #1 -> must be dropped pre-submit (stale count += 1, NOT sent to pool!)
    auto stale_job = std::make_shared<PearlJob>(*j);
    stale_job->job_id = "00000001_2097152";
    client.submit_share(stale_job, {1, 2, 3, 4});

    // Submit a fresh share for job #2 -> must be accepted!
    client.submit_share(j, {5, 6, 7, 8, 9});
    // Submit a second fresh share -> server replies {"status": "OK"} with whitespace!
    client.submit_share(j, {9, 8, 7, 6, 5});

    for (int i = 0; i < 40; i++) {
        if (client.stats().accepted >= 2) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    auto st = client.stats();
    check(st.connected, "stratum connected");
    check(st.accepted == 2, "both fresh shares accepted incl. whitespace JSON (got " + std::to_string(st.accepted) + ")");
    check(st.stale == 1, "stale share dropped pre-submit (got " + std::to_string(st.stale) + ")");
    check(submits_received.load() == 2, "only fresh shares sent over wire");
    {
        std::lock_guard<std::mutex> lk(srv_mtx);
        check(last_submit_job == "00000002_2097152", "submitted job_id matches latest warm job");
    }

    // Submit 3rd share -> server sends JSON error and immediately closes socket (POLLIN|POLLHUP + clear current_job_!)
    client.submit_share(j, {1, 1, 1, 1});
    for (int i = 0; i < 40; i++) {
        if (client.stats().rejected >= 1 && client.current_job() == nullptr) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    st = client.stats();
    check(st.rejected == 1, "POLLIN|POLLHUP final error reply read before close (got " + std::to_string(st.rejected) + ")");
    check(client.current_job() == nullptr, "disconnect clears stale current_job_");

    srv_stop.store(true);
    client.stop();
    if (srv.joinable()) srv.join();
    ::close(lfd);

    // URL parser edge cases
    PoolEndpoint ep;
    std::string e;
    check(parse_pool_url("stratum+ssl://sg.pearl.herominers.com:1200", ep, e) && ep.use_tls && ep.port == 1200, "parse ssl url");
    check(parse_pool_url("hk.pearl.herominers.com:1200", ep, e) && !ep.use_tls && ep.port == 1200, "parse bare url");
    check(!parse_pool_url("", ep, e), "reject empty url");
    check(!parse_pool_url("http://foo:1200", ep, e), "reject unknown scheme");
    check(!parse_pool_url("stratum+ssl://foo", ep, e), "reject missing port");
    check(!parse_pool_url("stratum+ssl://foo:99999", ep, e), "reject port > 65535");

    // NvmlMonitor clean lifecycle test (off-hot-path cache)
    NvmlMonitor nvml({"0000:01:00.0"});
    nvml.start();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    auto tel = nvml.get(0);
    auto oob = nvml.get(99);
    check(!oob.valid, "NvmlMonitor out-of-range returns invalid");
    (void)tel;
    nvml.stop();
}

int main() {
    std::signal(SIGPIPE, SIG_IGN);
    test_blake3_vectors();
    test_pearl_core_vectors();
    test_merkle_and_e2e_verify();
    test_constant64_swar_and_logical_m();
    test_control_plane();
    test_mock_stratum();

    std::printf("\n=== SUMMARY: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
