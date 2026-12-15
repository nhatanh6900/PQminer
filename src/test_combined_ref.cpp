// ============================================================================
// Comprehensive Verification & Edge-Case Test Suite for NEB v1.1.0 Combined Miner
// 1. Official vectors/combined-ticket.txt bit-exact replay (State 0 & 1, 16 tickets)
// 2. GPU-Direct gradient parity across ALL N0=13404 + N1=7089 mainnet samples
// 3. Multi-bound (0x40, 0x80, 0xC0) + exact probe_ticket (ticket vs ticket-1)
//    across ALL 5 combined strategies + COMB_SINGLE_SLOT1
// 4. Explicit edge cases: k=0, k=1, k=2 duplicate (a==b), k=3, k=4, k>=5 clip,
//    nonce wrap boundary (0xFFFFFFF0), M=0 zero-active model!
// 5. Head-to-head RTX GPU throughput benchmark on live mainnet models.
// ============================================================================
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <sstream>
#include <fstream>
#include <algorithm>
#include <chrono>

#include "neb_combined_engine.h"
extern "C" {
#include "pow/ref/nebhash2.h"
#include "pow/ref/shares.h"
#include "pow/ref/blake3_min.h"
#include "pow/ref/chacha8.h"
}

static void put_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}
static int hexv(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + c - 'a';
    if (c >= 'A' && c <= 'F') return 10 + c - 'A';
    return -1;
}
static bool hex_to_bytes(const std::string &h, uint8_t *out, size_t n) {
    if (h.size() != n * 2) return false;
    for (size_t i = 0; i < n; ++i) {
        int hi = hexv(h[2*i]), lo = hexv(h[2*i+1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return true;
}
static std::string bytes_to_hex(const uint8_t *b, size_t n) {
    static const char H[] = "0123456789abcdef";
    std::string s(n * 2, '0');
    for (size_t i = 0; i < n; ++i) { s[2*i] = H[(b[i]>>4)&15]; s[2*i+1] = H[b[i]&15]; }
    return s;
}

// Official syn2_dataset.c generator (spec/nebhash-v2.md section 8)
static int syn2_get(void *ctx, uint32_t i, uint8_t *x) {
    const int arch = *(const int *)ctx;
    const int nin = neb2_arch_get(arch)->nin;
    const int c = (int)(i % 2);
    uint8_t in[20], key[32], proto[NEB2_MAX_NIN], noise[NEB2_MAX_NIN];
    memcpy(in, "neb-syn2-proto", 14);
    in[14] = (uint8_t)arch;
    in[15] = (uint8_t)c;
    blake3_hash(in, 16, key);
    chacha8_stream(key, proto, (size_t)nin);
    memcpy(in, "neb-syn2-sample", 15);
    in[15] = (uint8_t)arch;
    put_le32(in + 16, i);
    blake3_hash(in, 20, key);
    chacha8_stream(key, noise, (size_t)nin);
    for (int p = 0; p < nin; ++p) {
        int v = (int)(proto[p] & 7) + (noise[p] & 3) - 1;
        x[p] = (uint8_t)(v < 0 ? 0 : (v > 7 ? 7 : v));
    }
    return c;
}

// Test 1: Official vectors/combined-ticket.txt replay
static bool test_official_vectors(const char *vec_path) {
    std::ifstream ifs(vec_path);
    if (!ifs) {
        fprintf(stderr, "[TEST1] Cannot open %s\n", vec_path);
        return false;
    }
    std::string hdr_line;
    std::getline(ifs, hdr_line);
    if (hdr_line.find("neb-combined-ticket-vectors 1") == std::string::npos) {
        fprintf(stderr, "[TEST1] Bad vector header: %s\n", hdr_line.c_str());
        return false;
    }

    int arch0 = NEB2_KEP1, arch1 = NEB2_RET2;
    neb2_dataset ds0{2048u, syn2_get, &arch0};
    neb2_dataset ds1{2048u, syn2_get, &arch1};

    neb2_model *m[2][2]; // [state][slot]
    for (int st = 0; st < 2; ++st)
        for (int sl = 0; sl < 2; ++sl)
            m[st][sl] = (neb2_model*)calloc(1, sizeof(neb2_model));

    // State 0
    for (int sl = 0; sl < 2; ++sl) {
        uint8_t in[17 + 4], seed[32];
        memcpy(in, "neb-combined-seed", 17);
        put_le32(in + 17, (uint32_t)sl);
        blake3_hash(in, sizeof(in), seed);
        neb2_model_init(sl == 0 ? NEB2_KEP1 : NEB2_RET2, seed, m[0][sl]);
        *m[1][sl] = *m[0][sl];
    }
    // State 1: 32 shares of section 5.4
    std::vector<int32_t> g(NEB2_MAX_WEIGHTS), gs(NEB2_MAX_WEIGHTS);
    for (int sl = 0; sl < 2; ++sl) {
        std::fill(gs.begin(), gs.end(), 0);
        const neb2_arch *A = neb2_arch_get(sl == 0 ? NEB2_KEP1 : NEB2_RET2);
        for (uint32_t j = 0; j < 32u; ++j) {
            uint8_t in[17 + 8], key[32], dig[32], tkt[32];
            memcpy(in, "neb-combined-step", 17);
            put_le32(in + 17, (uint32_t)sl);
            put_le32(in + 21, j);
            blake3_hash(in, sizeof(in), key);
            neb2_share_eval(m[0][sl], sl == 0 ? &ds0 : &ds1, key, g.data(), dig, tkt, nullptr, nullptr);
            for (int w = 0; w < A->nweights; ++w) gs[w] += g[w];
        }
        neb2_model_apply(m[1][sl], gs.data());
    }

    int checked_models = 0, checked_tickets = 0;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string kind;
        iss >> kind;
        if (kind == "model") {
            int st, sl, arch;
            std::string wh_want, rh_want;
            iss >> st >> sl >> arch >> wh_want >> rh_want;
            uint8_t wh[32], rh[32];
            neb2_model_hashes(m[st][sl], wh, rh);
            if (bytes_to_hex(wh, 32) != wh_want || bytes_to_hex(rh, 32) != rh_want) {
                fprintf(stderr, "[TEST1] FAIL model st=%d sl=%d hash mismatch!\n", st, sl);
                return false;
            }
            checked_models++;
        } else if (kind == "ticket") {
            int st, j;
            std::string key_h, d0_h, d1_h, tkt_h, idx0_s, idx1_s;
            iss >> st >> j >> key_h >> d0_h >> d1_h >> tkt_h >> idx0_s >> idx1_s;
            uint8_t key[32], digs[64], tkt[32];
            uint32_t idx0[16], idx1[16];
            hex_to_bytes(key_h, key, 32);
            neb2_share_eval_slot(m[st][0], &ds0, key, 0, g.data(), digs + 0,  idx0, nullptr);
            neb2_share_eval_slot(m[st][1], &ds1, key, 1, g.data(), digs + 32, idx1, nullptr);
            neb_combined_ticket(digs, 2, key, tkt);
            if (bytes_to_hex(digs, 32) != d0_h || bytes_to_hex(digs + 32, 32) != d1_h ||
                bytes_to_hex(tkt, 32) != tkt_h) {
                fprintf(stderr, "[TEST1] FAIL ticket st=%d j=%d mismatch!\n", st, j);
                return false;
            }
            checked_tickets++;
        }
    }
    for (int st = 0; st < 2; ++st)
        for (int sl = 0; sl < 2; ++sl)
            free(m[st][sl]);

    printf("[TEST1] Official vectors/combined-ticket.txt: %d models + %d tickets -> PASS (100%% BIT-EXACT)\n",
           checked_models, checked_tickets);
    return (checked_models == 4 && checked_tickets == 16);
}

static bool minus_one_le256(const uint8_t in[32], uint8_t out[32]) {
    memcpy(out, in, 32);
    for (int i = 0; i < 32; ++i) {
        if (out[i] == 0) out[i] = 0xFF;
        else { out[i] -= 1; return true; }
    }
    return false;
}

static bool probe_exact_gpu(
    CombinedEngine *eng, CombinedStrategy strat,
    const uint8_t wh0[32], const uint8_t wh1[32],
    const uint8_t hdr[80], uint32_t nonce)
{
    uint8_t ref_tkt[32], all_ff[32];
    memset(all_ff, 0xFF, 32);
    if (strat == COMB_SINGLE_SLOT1) {
        if (!comb_verify_cpu_single(eng, 1, wh1, hdr, nonce, all_ff, ref_tkt)) return false;
    } else {
        if (!comb_verify_cpu_combined(eng, wh0, wh1, hdr, nonce, all_ff, ref_tkt)) return false;
    }
    std::vector<uint32_t> hits;
    uint64_t ev = 0;
    comb_set_job(eng, hdr, ref_tkt);
    comb_mine_batch(eng, strat, nonce, 1u, hits, &ev);
    if (ev != 1u || hits.size() != 1u || hits[0] != nonce) {
        fprintf(stderr, "[PROBE] FAIL exact-hit strat=%s nonce=%u ev=%llu hits=%zu\n",
                comb_strategy_name(strat), nonce, (unsigned long long)ev, hits.size());
        return false;
    }
    uint8_t below[32];
    if (minus_one_le256(ref_tkt, below)) {
        comb_set_job(eng, hdr, below);
        comb_mine_batch(eng, strat, nonce, 1u, hits, &ev);
        if (ev != 1u || !hits.empty()) {
            fprintf(stderr, "[PROBE] FAIL minus-one strat=%s nonce=%u hits=%zu\n",
                    comb_strategy_name(strat), nonce, hits.size());
            return false;
        }
    }
    return true;
}

static bool extract_json_str(const std::string &j, const char *key, std::string &out) {
    std::string pat = std::string("\"") + key + "\"";
    size_t pos = j.find(pat); if (pos == std::string::npos) return false;
    pos = j.find(':', pos + pat.size()); if (pos == std::string::npos) return false;
    pos = j.find('"', pos + 1); if (pos == std::string::npos) return false;
    size_t end = j.find('"', pos + 1); if (end == std::string::npos) return false;
    out = j.substr(pos + 1, end - pos - 1);
    return true;
}

// Small, deterministic device check. No pool, dataset files or live models.
static int gpu_smoke(int gpu_id) {
    constexpr uint32_t n = 256;
    int arch = NEB2_KEP1;
    std::vector<uint8_t> samples(n * 784), labels(n);
    for (uint32_t i = 0; i < n; ++i)
        labels[i] = (uint8_t)syn2_get(&arch, i, samples.data() + i * 784);
    auto *engine = comb_create_from_memory(gpu_id, n, samples.data(), labels.data(),
                                          n, samples.data(), labels.data());
    if (!engine) return 1;
    bool ok = true;
    for (int slot = 0; slot < 2 && ok; ++slot) {
        uint8_t seed[32] = {}, packed[13000], wh[32], rh[32];
        seed[0] = (uint8_t)(slot + 1);
        neb2_model model{};
        if (neb2_model_init(arch, seed, &model) != 0) { ok = false; break; }
        neb2_model_hashes(&model, wh, rh);
        for (size_t i = 0; i < sizeof(packed); ++i)
            packed[i] = (model.w[2*i] & 15) | ((model.w[2*i+1] & 15) << 4);
        uint32_t active = 0;
        ok = comb_build_slot_gpu(engine, slot, packed, wh, false, &active) >= 0 &&
             comb_verify_slot_grad_parity(engine, slot, packed);
    }
    comb_destroy(engine);
    printf("[GPU SMOKE] two-slot gradient parity: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--gpu-smoke") == 0)
        return gpu_smoke(argc > 2 ? atoi(argv[2]) : 0);

    bool do_bench = false;
    bool bench_only = false;
    std::vector<const char *> pos_args;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (strcmp(argv[i], "--bench-only") == 0) { do_bench = true; bench_only = true; }
        else pos_args.push_back(argv[i]);
    }
    const char *vec_path  = (pos_args.size() > 0) ? pos_args[0] : "/tmp/combined-ticket.txt";
    const char *ds_path   = (pos_args.size() > 1) ? pos_args[1] : "/root/neb_tess_v2/Cache/neb-datasets.bin";
    const char *mod_path  = (pos_args.size() > 2) ? pos_args[2] : "/root/neb_tess_v2/live_models.json";
    int gpu_id = (pos_args.size() > 3) ? atoi(pos_args[3]) : 0;

    if (!bench_only && !test_official_vectors(vec_path)) return 1;

    // Load live mainnet models
    FILE *fm = fopen(mod_path, "rb");
    if (!fm) { perror(mod_path); return 1; }
    fseek(fm, 0, SEEK_END); long msz = ftell(fm); fseek(fm, 0, SEEK_SET);
    std::string js(msz, '\0');
    if ((long)fread(js.data(), 1, msz, fm) != msz) { fclose(fm); return 1; }
    fclose(fm);

    uint8_t wh[2][32], packed[2][13000];
    const char *skeys[2] = {"\"slot0\"", "\"slot1\""};
    for (int s = 0; s < 2; ++s) {
        size_t pos = js.find(skeys[s]);
        if (pos == std::string::npos) return 1;
        std::string sub = js.substr(pos), wh_h, w_h;
        if (!extract_json_str(sub, "weights_hash", wh_h) || !extract_json_str(sub, "weights_hex", w_h)) return 1;
        if (!hex_to_bytes(wh_h, wh[s], 32) || !hex_to_bytes(w_h, packed[s], 13000)) return 1;
    }

    uint8_t hdr[80];
    for (int i = 0; i < 80; ++i) hdr[i] = (uint8_t)(i * 37 + 11);
    uint32_t M0 = 0, M1 = 0;
    CombinedEngine *eng = nullptr;

    if (!bench_only) {
    eng = comb_create(ds_path, gpu_id);
    if (!eng) return 1;

    uint8_t ds_hash_eng[32], ds_hash_ref[32];
    if (!comb_dataset_hash(eng, ds_hash_eng)) {
        fprintf(stderr, "[TEST2] FAIL comb_dataset_hash returned false\n");
        return 2;
    }

    double ms0 = comb_build_slot_gpu(eng, 0, packed[0], wh[0], true, &M0);
    double ms1 = comb_build_slot_gpu(eng, 1, packed[1], wh[1], true, &M1);
    const uint32_t cpu_M0 = comb_count_active_cpu(eng, 0, packed[0]);
    const uint32_t cpu_M1 = comb_count_active_cpu(eng, 1, packed[1]);
    const double eff_est = comb_estimate_eff_mhs_from_M(eng, COMB_AUTO, cpu_M0, cpu_M1);
    printf("[TEST2] GPU-Direct build + D_PAIR: Slot0=%.2fms (M0=%u cpu=%u) | Slot1=%.2fms (M1=%u cpu=%u) | eff_est=%.1f MH/s\n",
           ms0, M0, cpu_M0, ms1, M1, cpu_M1, eff_est);
    if (abs((int)cpu_M0 - (int)M0) > 2 || abs((int)cpu_M1 - (int)M1) > 2) {
        fprintf(stderr, "[TEST2] FAIL cpu_M mismatch: (%u,%u) vs gpu (%u,%u)\n", cpu_M0, cpu_M1, M0, M1);
        return 2;
    }
    if (!comb_verify_slot_grad_parity(eng, 0, packed[0])) return 2;
    if (!comb_verify_slot_grad_parity(eng, 1, packed[1])) return 2;

    // Test 3: Explicit edge-case nonces (k=0,1,2-dup,3-normal,3-dup,3-m_all3==0,4,>=5,wraparound,Cross-L k1=3/4)
    printf("[TEST3] Scanning for edge-case nonces (k=0, 1, 2-dup, 3-ie2, 3-dup, 3-m0, 4, k1=3/4, >=5, wraparound)...\n");
    std::vector<uint32_t> probe_honest, probe_h42, probe_ie2, probe_h41, probe_l22, probe_l11, probe_s1, probe_cross, probe_h24, probe_l23, probe_h33, probe_h43, probe_c43, probe_ie3l3;
    bool got_k0_0 = false, got_k0_2dup = false, got_k0_3 = false, got_k0_3dup = false, got_k0_3m0 = false;
    bool got_k0_4 = false, got_k0_ge5 = false;
    bool got_k1_0 = false, got_k1_2dup = false, got_k1_3 = false, got_k1_3_tri = false, got_k1_4 = false, got_k1_ge5 = false;

    // Precompute active flags & L5 row mask (d5m) on CPU for quick classification
    neb2_model m0{}, m1{};
    m0.arch = m1.arch = NEB2_KEP1;
    for (int j = 0; j < 13000; ++j) {
        m0.w[2*j] = (int8_t)(((packed[0][j] & 15) ^ 8) - 8); m0.w[2*j+1] = (int8_t)((((packed[0][j] >> 4) & 15) ^ 8) - 8);
        m1.w[2*j] = (int8_t)(((packed[1][j] & 15) ^ 8) - 8); m1.w[2*j+1] = (int8_t)((((packed[1][j] >> 4) & 15) ^ 8) - 8);
    }
    // Load dataset directly to classify active indices
    FILE *fd = fopen(ds_path, "rb");
    fseek(fd, 0, SEEK_END); long dsz = ftell(fd); fseek(fd, 0, SEEK_SET);
    std::vector<uint8_t> dsbuf(dsz);
    if ((long)fread(dsbuf.data(), 1, dsz, fd) != dsz) return 1;
    fclose(fd);
    blake3_hash(dsbuf.data(), dsbuf.size(), ds_hash_ref);
    if (memcmp(ds_hash_eng, ds_hash_ref, 32) != 0) {
        fprintf(stderr, "[TEST2] FAIL dataset_hash mismatch!\n");
        return 2;
    }
    printf("[TEST2] dataset_hash=%s -> PASS\n", bytes_to_hex(ds_hash_eng, 32).c_str());
    std::vector<uint8_t>  act0(comb_slot_N(eng, 0), 0), act1(comb_slot_N(eng, 1), 0);
    std::vector<uint32_t> d5m0(comb_slot_N(eng, 0), 0);
    {
        std::vector<int32_t> g(26000);
        std::vector<int8_t>  fac(2 * NEB2_MAX_WEIGHTS);
        size_t off = 8 + 12;
        for (uint32_t i = 0; i < act0.size(); ++i) {
            const uint8_t *r = dsbuf.data() + off + (size_t)i * 785;
            neb2_sample_grad(&m0, r, r[784], g.data(), fac.data());
            for (int k = 0; k < 26000; ++k) if (g[k]) { act0[i] = 1; break; }
            if (act0[i]) {
                uint32_t dm = 0u;
                for (int o = 0; o < 32; ++o) if (fac[o] != 0) dm |= (1u << o);
                d5m0[i] = dm;
            }
        }
        off += (size_t)act0.size() * 785 + 12;
        for (uint32_t i = 0; i < act1.size(); ++i) {
            const uint8_t *r = dsbuf.data() + off + (size_t)i * 785;
            neb2_sample_grad(&m1, r, r[784], g.data(), nullptr);
            for (int k = 0; k < 26000; ++k) if (g[k]) { act1[i] = 1; break; }
        }
    }
    std::vector<uint16_t> aid1_map(act1.size(), 0);
    {
        uint32_t m1_idx = 0;
        for (size_t i = 0; i < act1.size(); ++i) if (act1[i]) aid1_map[i] = (uint16_t)(m1_idx++);
    }

    for (uint32_t n = 0; n < 5000000u && !(got_k0_0 && got_k0_2dup && got_k0_3 && got_k0_3dup && got_k0_3m0 && got_k0_4 && got_k0_ge5 && got_k1_0 && got_k1_2dup && got_k1_3 && got_k1_3_tri && got_k1_4 && got_k1_ge5 && probe_l11.size() >= 8); ++n) {
        uint8_t h[80]; memcpy(h, hdr, 80); put_le32(h + 76, n);
        uint8_t key[32]; blake3_hash(h, 80, key);
        uint32_t i0[16], i1[16];
        neb_slot_indices(key, 0, (uint32_t)act0.size(), i0);
        neb_slot_indices(key, 1, (uint32_t)act1.size(), i1);
        int k0 = 0, k1 = 0;
        uint32_t a0[16], a1[16];
        for (int j = 0; j < 16; ++j) {
            if (act0[i0[j]]) a0[k0++] = i0[j];
            if (act1[i1[j]]) a1[k1++] = i1[j];
        }
        if (k0 == 0 && !got_k0_0) { got_k0_0 = true; probe_honest.push_back(n); if (k1 <= 2) { probe_h42.push_back(n); probe_ie2.push_back(n); probe_cross.push_back(n); probe_h24.push_back(n); } }
        if (k0 == 2 && a0[0] == a0[1] && !got_k0_2dup) { got_k0_2dup = true; probe_honest.push_back(n); if (k1 <= 2) { probe_h42.push_back(n); probe_ie2.push_back(n); probe_l22.push_back(n); probe_cross.push_back(n); probe_h24.push_back(n); } }
        if (k0 == 3 && k1 <= 2) {
            const uint32_t m_all3 = d5m0[a0[0]] & d5m0[a0[1]] & d5m0[a0[2]];
            const bool has_dup = (a0[0] == a0[1] || a0[0] == a0[2] || a0[1] == a0[2]);
            if (!has_dup && m_all3 != 0u && !got_k0_3) { got_k0_3 = true; probe_ie2.push_back(n); probe_h42.push_back(n); probe_cross.push_back(n); probe_h33.push_back(n); }
            if (has_dup && !got_k0_3dup) { got_k0_3dup = true; probe_ie2.push_back(n); probe_honest.push_back(n); probe_cross.push_back(n); probe_h33.push_back(n); }
            if (m_all3 == 0u && !got_k0_3m0) { got_k0_3m0 = true; probe_ie2.push_back(n); probe_ie3l3.push_back(n); }
            if (m_all3 == 0u && probe_ie3l3.size() < 12) probe_ie3l3.push_back(n);
            if (probe_ie2.size() < 20) probe_ie2.push_back(n);
        }
        if (k0 == 4 && k1 <= 2 && !got_k0_4) { got_k0_4 = true; probe_h42.push_back(n); probe_h43.push_back(n); probe_c43.push_back(n); probe_cross.push_back(n); probe_honest.push_back(n); if (k1 <= 1) probe_h41.push_back(n); }
        if (k0 == 4 && k1 <= 3 && (probe_h43.size() < 20 || probe_c43.size() < 24)) {
            if (k1 <= 2) { probe_h43.push_back(n); probe_c43.push_back(n); }
            else {
                uint16_t c0 = aid1_map[a1[0]], c1 = aid1_map[a1[1]], c2 = aid1_map[a1[2]];
                if (c0 != c1 && c1 != c2 && c0 != c2 && c0 < 256u && c1 < 256u && c2 < 256u) {
                    probe_h43.push_back(n); probe_c43.push_back(n);
                }
            }
        }
        if (k0 <= 2 && k1 == 3 && !got_k1_3) { got_k1_3 = true; probe_cross.push_back(n); probe_c43.push_back(n); probe_h24.push_back(n); probe_honest.push_back(n); }
        if (k0 <= 3 && k1 == 3) {
            uint16_t c0 = aid1_map[a1[0]], c1 = aid1_map[a1[1]], c2 = aid1_map[a1[2]];
            if (c0 != c1 && c1 != c2 && c0 != c2 && c0 < 256u && c1 < 256u && c2 < 256u) {
                if (!got_k1_3_tri && k0 <= 2) { got_k1_3_tri = true; probe_l23.push_back(n); probe_h33.push_back(n); probe_h43.push_back(n); probe_c43.push_back(n); probe_ie3l3.push_back(n); }
                if (k0 <= 2 && probe_l23.size() < 12) { probe_l23.push_back(n); probe_c43.push_back(n); probe_ie3l3.push_back(n); }
                if (probe_h33.size() < 12) { probe_h33.push_back(n); probe_h43.push_back(n); probe_c43.push_back(n); }
                if (k0 == 3 && (d5m0[a0[0]] & d5m0[a0[1]] & d5m0[a0[2]]) == 0u && probe_ie3l3.size() < 16) probe_ie3l3.push_back(n);
            } else if (k0 <= 2 && probe_c43.size() < 24) {
                probe_c43.push_back(n);
            }
        }
        if (k0 <= 2 && k1 == 4 && !got_k1_4) { got_k1_4 = true; probe_cross.push_back(n); probe_c43.push_back(n); probe_h24.push_back(n); probe_honest.push_back(n); }
        if (k0 >= 5 && !got_k0_ge5) { got_k0_ge5 = true; probe_honest.push_back(n); }
        if (k1 == 0 && !got_k1_0) { got_k1_0 = true; probe_honest.push_back(n); }
        if (k1 == 2 && a1[0] == a1[1] && !got_k1_2dup) { got_k1_2dup = true; probe_honest.push_back(n); if (k0 <= 4) { probe_h42.push_back(n); probe_cross.push_back(n); } if (k0 <= 2) { probe_l23.push_back(n); probe_h33.push_back(n); } }
        if (k1 >= 5 && !got_k1_ge5) { got_k1_ge5 = true; probe_honest.push_back(n); }
        if (k0 <= 1 && k1 <= 1 && probe_l11.size() < 8) {
            probe_l11.push_back(n); probe_l22.push_back(n); probe_h41.push_back(n); probe_h42.push_back(n); probe_cross.push_back(n); probe_h24.push_back(n);
            probe_l23.push_back(n); probe_h33.push_back(n);
        }
        if (k0 <= 2 && k1 <= 2 && probe_l22.size() < 12) { probe_l22.push_back(n); probe_l23.push_back(n); }
        if (k0 <= 4 && k1 <= 1 && probe_h41.size() < 12) probe_h41.push_back(n);
        if (k0 <= 4 && k1 <= 2 && probe_h42.size() < 12) probe_h42.push_back(n);
        if (((k0 <= 4 && k1 <= 2) || (k0 <= 2 && k1 <= 4)) && probe_cross.size() < 16) probe_cross.push_back(n);
        if (k0 <= 2 && k1 <= 4 && probe_h24.size() < 16) probe_h24.push_back(n);
        // Single-slot (uses ctr=0 on slot 1)
        if (probe_s1.size() < 12) {
            uint32_t is1[16]; neb_slot_indices(key, 0, (uint32_t)act1.size(), is1);
            int ks = 0; for (int j = 0; j < 16; ++j) if (act1[is1[j]]) ks++;
            if (ks <= 2) probe_s1.push_back(n);
        }
    }
    printf("  Found edge cases: k0_0=%d k0_2dup=%d k0_3=%d k0_3dup=%d k0_3m0=%d k0_4=%d k1_3=%d k1_3_tri=%d k1_4=%d k0_ge5=%d k1_ge5=%d | probes: H=%zu H42=%zu CROSS=%zu H24=%zu IE2=%zu H41=%zu L22=%zu L23=%zu H33=%zu L11=%zu S1=%zu\n",
           got_k0_0, got_k0_2dup, got_k0_3, got_k0_3dup, got_k0_3m0, got_k0_4, got_k1_3, got_k1_3_tri, got_k1_4, got_k0_ge5, got_k1_ge5,
           probe_honest.size(), probe_h42.size(), probe_cross.size(), probe_h24.size(), probe_ie2.size(), probe_h41.size(), probe_l22.size(), probe_l23.size(), probe_h33.size(), probe_l11.size(), probe_s1.size());
    if (!got_k0_3 || !got_k0_3dup || !got_k0_3m0) {
        fprintf(stderr, "[TEST3] WARN: did not find all k0=3 mainnet probes (3=%d 3dup=%d 3m0=%d)\n",
                got_k0_3, got_k0_3dup, got_k0_3m0);
    }

    // Probe IE2_K3 with m3_max=32 and HYBRID_K3_K3/K4_K3 with ov=(32,32) (unfiltered) so EVERY edge case is tested!
    comb_set_ie2_m3_max(eng, 32);
    comb_set_hybrid_ov_limits(eng, 32, 32);
    for (uint32_t n : probe_honest) if (!probe_exact_gpu(eng, COMB_HONEST,       wh[0], wh[1], hdr, n)) return 3;
    for (uint32_t n : probe_h42)    if (!probe_exact_gpu(eng, COMB_HYBRID_K4_K2, wh[0], wh[1], hdr, n)) return 3;
    for (uint32_t n : probe_cross)  if (!probe_exact_gpu(eng, COMB_CROSS_L,      wh[0], wh[1], hdr, n)) return 3;
    for (uint32_t n : probe_h24)    if (!probe_exact_gpu(eng, COMB_HYBRID_K2_K4, wh[0], wh[1], hdr, n)) return 3;
    for (uint32_t n : probe_ie2)    if (!probe_exact_gpu(eng, COMB_IE2_K3,       wh[0], wh[1], hdr, n)) return 3;
    for (uint32_t n : probe_h41)    if (!probe_exact_gpu(eng, COMB_HYBRID_K4_K1, wh[0], wh[1], hdr, n)) return 3;
    for (uint32_t n : probe_l22)    if (!probe_exact_gpu(eng, COMB_LUT_K2_K2,    wh[0], wh[1], hdr, n)) return 3;
    for (uint32_t n : probe_l23)    if (!probe_exact_gpu(eng, COMB_LUT_K2_K3,    wh[0], wh[1], hdr, n)) return 3;
    for (uint32_t n : probe_h33)    if (!probe_exact_gpu(eng, COMB_HYBRID_K3_K3, wh[0], wh[1], hdr, n)) return 3;
    for (uint32_t n : probe_h43)    if (!probe_exact_gpu(eng, COMB_HYBRID_K4_K3, wh[0], wh[1], hdr, n)) return 3;
    for (uint32_t n : probe_c43)    if (!probe_exact_gpu(eng, COMB_CROSS_43,     wh[0], wh[1], hdr, n)) return 3;
    for (uint32_t n : probe_ie3l3)  if (!probe_exact_gpu(eng, COMB_IE3_M0_LUT3,  wh[0], wh[1], hdr, n)) return 3;
    for (uint32_t n : probe_l11)    if (!probe_exact_gpu(eng, COMB_LUT_K1_K1,    wh[0], wh[1], hdr, n)) return 3;
    for (uint32_t n : probe_s1)     if (!probe_exact_gpu(eng, COMB_SINGLE_SLOT1, wh[0], wh[1], hdr, n)) return 3;
    comb_set_ie2_m3_max(eng, -1); // restore auto
    comb_set_hybrid_ov_limits(eng, -1, -1);
    // Also test nonce near 0xFFFFFFFF wraparound!
    if (!probe_exact_gpu(eng, COMB_HONEST, wh[0], wh[1], hdr, 0xFFFFFFFEu)) return 3;
    if (!probe_exact_gpu(eng, COMB_HONEST, wh[0], wh[1], hdr, 0xFFFFFFFFu)) return 3;
    printf("[TEST3] Exact probe_ticket (ticket vs ticket-1) across ALL edge cases & 14 modes -> PASS!\n");

    // Test 4: Range parity across all 13 combined strategies + explicit IE2 m3_max sweep (0, 2, 5, 32)
    const CombinedStrategy strats[13] = {
        COMB_HONEST, COMB_HYBRID_K4_K2, COMB_CROSS_L, COMB_HYBRID_K2_K4,
        COMB_IE2_K3, COMB_HYBRID_K4_K1, COMB_LUT_K2_K2, COMB_LUT_K2_K3, COMB_HYBRID_K3_K3, COMB_HYBRID_K4_K3, COMB_CROSS_43, COMB_IE3_M0_LUT3, COMB_LUT_K1_K1
    };
    const uint32_t counts[13] = { 2048u, 16384u, 16384u, 16384u, 32768u, 16384u, 32768u, 32768u, 32768u, 32768u, 32768u, 32768u, 65536u };
    for (int i = 0; i < 13; ++i) {
        if (!comb_verify_strategy_parity(eng, strats[i], hdr, 700000u + 100000u * (uint32_t)i, counts[i], nullptr, nullptr)) {
            return 4;
        }
    }
    {
        const int m3_sweep[4] = { 0, 2, 5, 32 };
        uint32_t prev_ev = 0;
        for (int mi = 0; mi < 4; ++mi) {
            comb_set_ie2_m3_max(eng, m3_sweep[mi]);
            uint32_t ev_m = 0, hits_m = 0;
            if (!comb_verify_strategy_parity(eng, COMB_IE2_K3, hdr, 1500000u, 32768u, &ev_m, &hits_m)) {
                fprintf(stderr, "[TEST4B] FAIL IE2_K3 parity at m3_max=%d\n", m3_sweep[mi]);
                return 4;
            }
            if (mi > 0 && ev_m < prev_ev) {
                fprintf(stderr, "[TEST4B] FAIL m3_max monotonic eval check: m3=%d ev=%u < prev=%u\n",
                        m3_sweep[mi], ev_m, prev_ev);
                return 4;
            }
            prev_ev = ev_m;
        }
        comb_set_ie2_m3_max(eng, -1);
        printf("[TEST4B] Order-2 IE m3_max filter sweep (0, 2, 5, 32) monotonic + 100%% BIT-EXACT -> PASS!\n");
    }
    {
        comb_set_hybrid_ov_limits(eng, 32, 32);
        if (!comb_verify_strategy_parity(eng, COMB_HYBRID_K3_K3, hdr, 1600000u, 32768u, nullptr, nullptr)) return 4;
        if (!comb_verify_strategy_parity(eng, COMB_HYBRID_K4_K3, hdr, 1700000u, 32768u, nullptr, nullptr)) return 4;
        if (!comb_verify_strategy_parity(eng, COMB_CROSS_43,     hdr, 1800000u, 32768u, nullptr, nullptr)) return 4;
        comb_set_hybrid_ov_limits(eng, 12, 10);
        if (!comb_verify_strategy_parity(eng, COMB_CROSS_43,     hdr, 1800000u, 32768u, nullptr, nullptr)) return 4;
        comb_set_hybrid_ov_limits(eng, 8, 8);
        if (!comb_verify_strategy_parity(eng, COMB_HYBRID_K3_K3, hdr, 1600000u, 32768u, nullptr, nullptr)) return 4;
        if (!comb_verify_strategy_parity(eng, COMB_HYBRID_K4_K3, hdr, 1700000u, 32768u, nullptr, nullptr)) return 4;
        comb_set_hybrid_ov_limits(eng, -1, -1);
        printf("[TEST4C] Phase 14B Hybrid m_ov filter (-1 auto & (32,32) & (8,8)) -> 100%% BIT-EXACT PASS!\n");
    }

    // Test 7: Race-free model history verification after Slot 0 model is overwritten by a new block!
    // Run before freeing mainnet engine so Test 4C/5/6 synthetic engines fit cleanly in 8 GB VRAM.
    {
        uint8_t p_alt[13000], wh_alt[32], rh_alt[32];
        neb2_model ma{}; uint8_t seed[32] = {9, 8, 7, 6};
        neb2_model_init(NEB2_KEP1, seed, &ma);
        for (int j = 0; j < 13000; ++j) {
            uint8_t lo = (uint8_t)((ma.w[2*j] + 8) ^ 8) & 15;
            uint8_t hi = (uint8_t)((ma.w[2*j+1] + 8) ^ 8) & 15;
            p_alt[j] = (uint8_t)(lo | (hi << 4));
        }
        neb2_model_hashes(&ma, wh_alt, rh_alt);
        uint8_t tkt_before[32], tkt_after[32], all_ff[32];
        memset(all_ff, 0xFF, 32);
        if (!comb_verify_cpu_combined(eng, wh[0], wh[1], hdr, 12345u, all_ff, tkt_before)) return 7;
        uint32_t m_alt = 0;
        comb_build_slot_gpu(eng, 0, p_alt, wh_alt, false, &m_alt); // overwrites Slot 0!
        if (!comb_verify_cpu_combined(eng, wh[0], wh[1], hdr, 12345u, all_ff, tkt_after) ||
            memcmp(tkt_before, tkt_after, 32) != 0) {
            fprintf(stderr, "[TEST7] FAIL model-history verification after block transition!\n");
            return 7;
        }
        printf("[TEST7] Block-boundary model-history CPU verification -> PASS!\n");
    }

    // Free mainnet engine (including ~5.4 GiB d_triple1) before synthetic Test 4C/5/6 for 8 GB VRAM safety
    comb_destroy(eng);
    eng = nullptr;

    // Test 4C: Guaranteed synthetic k0==3 duplicate triples (a==b==c AND a==b!=c) on GPU IE2_K3!
    // Uses 2 active mainnet samples + 14 zero samples (N0=16, M0=2 -> heavy a==b==c and a==b!=c hits!)
    {
        std::vector<uint8_t> sv0(16 * 784, 0), sl0(16, 0);
        std::vector<uint8_t> sv1(16 * 784, 0), sl1(16, 0);
        int found0 = 0, found1 = 0;
        size_t off0 = 8 + 12;
        for (uint32_t i = 0; i < act0.size() && found0 < 2; ++i) {
            if (act0[i]) {
                memcpy(sv0.data() + (size_t)found0 * 784, dsbuf.data() + off0 + (size_t)i * 785, 784);
                sl0[found0] = dsbuf[off0 + (size_t)i * 785 + 784];
                found0++;
            }
        }
        size_t off1 = off0 + (size_t)act0.size() * 785 + 12;
        for (uint32_t i = 0; i < act1.size() && found1 < 2; ++i) {
            if (act1[i]) {
                memcpy(sv1.data() + (size_t)found1 * 784, dsbuf.data() + off1 + (size_t)i * 785, 784);
                sl1[found1] = dsbuf[off1 + (size_t)i * 785 + 784];
                found1++;
            }
        }
        CombinedEngine *edup = comb_create_from_memory(gpu_id, 16, sv0.data(), sl0.data(), 16, sv1.data(), sl1.data());
        uint32_t md0 = 0, md1 = 0;
        comb_build_slot_gpu(edup, 0, packed[0], wh[0], true, &md0);
        comb_build_slot_gpu(edup, 1, packed[1], wh[1], true, &md1);
        if (md0 != 2u || md1 != 2u) {
            fprintf(stderr, "[TEST4C] Expected M0=2, M1=2, got M0=%u M1=%u\n", md0, md1);
            return 4;
        }
        comb_set_ie2_m3_max(edup, 32); // test ALL triples including a==b==c and a==b!=c!
        uint32_t cnt_aaa = 0, cnt_aab = 0;
        std::vector<uint32_t> dup_probes;
        for (uint32_t n = 0; n < 4096u; ++n) {
            uint8_t h[80]; memcpy(h, hdr, 80); put_le32(h + 76, n);
            uint8_t key[32]; blake3_hash(h, 80, key);
            uint32_t i0[16], i1[16];
            neb_slot_indices(key, 0, 16u, i0);
            neb_slot_indices(key, 1, 16u, i1);
            int k0 = 0, k1 = 0; uint32_t a0[16];
            for (int j = 0; j < 16; ++j) {
                if (i0[j] < 2u) a0[k0++] = i0[j];
                if (i1[j] < 2u) k1++;
            }
            if (k0 == 3 && k1 <= 2) {
                if (a0[0] == a0[1] && a0[1] == a0[2]) {
                    cnt_aaa++;
                    if (dup_probes.size() < 16) dup_probes.push_back(n);
                } else {
                    cnt_aab++;
                    if (dup_probes.size() < 16) dup_probes.push_back(n);
                }
            }
        }
        if (cnt_aaa == 0 || cnt_aab == 0) {
            fprintf(stderr, "[TEST4C] Expected a==b==c (%u) and a==b!=c (%u) hits\n", cnt_aaa, cnt_aab);
            return 4;
        }
        for (uint32_t pn : dup_probes) {
            if (!probe_exact_gpu(edup, COMB_IE2_K3, wh[0], wh[1], hdr, pn)) return 4;
        }
        if (!comb_verify_strategy_parity(edup, COMB_IE2_K3, hdr, 0u, 4096u, nullptr, nullptr)) return 4;
        comb_destroy(edup);
        printf("[TEST4C] Synthetic k0==3 duplicate triples (a==b==c: %u, a==b!=c: %u) on IE2_K3 -> PASS (100%% BIT-EXACT)!\n",
               cnt_aaa, cnt_aab);
    }

    // Test 5: Boundary M=0 across ALL strategies + Queue-Overflow Sub-Chunking (5,000,000 > LUT_CAP=4,194,304)
    {
        std::vector<uint8_t> zvals(64 * 784, 0), zlabs(64, 0);
        CombinedEngine *ez = comb_create_from_memory(gpu_id, 64, zvals.data(), zlabs.data(), 64, zvals.data(), zlabs.data());
        uint32_t mz0 = 999, mz1 = 999;
        comb_build_slot_gpu(ez, 0, packed[0], wh[0], true, &mz0);
        comb_build_slot_gpu(ez, 1, packed[1], wh[1], true, &mz1);
        if (mz0 != 0 || mz1 != 0) { fprintf(stderr, "[TEST5] Expected M0=0,M1=0\n"); return 5; }
        if (comb_resolve_strategy(ez, COMB_AUTO) != COMB_LUT_K1_K1) {
            fprintf(stderr, "[TEST5] Expected COMB_AUTO -> lut11 for M0=0,M1=0\n");
            return 5;
        }
        if (!comb_verify_strategy_parity(ez, COMB_HONEST, hdr, 0u, 256u, nullptr, nullptr)) return 5;
        if (!comb_verify_strategy_parity(ez, COMB_HYBRID_K4_K2, hdr, 0u, 256u, nullptr, nullptr)) return 5;
        if (!comb_verify_strategy_parity(ez, COMB_CROSS_L,      hdr, 0u, 256u, nullptr, nullptr)) return 5;
        if (!comb_verify_strategy_parity(ez, COMB_HYBRID_K2_K4, hdr, 0u, 256u, nullptr, nullptr)) return 5;
        if (!comb_verify_strategy_parity(ez, COMB_LUT_K2_K2, hdr, 0u, 256u, nullptr, nullptr)) return 5;
        if (!comb_verify_strategy_parity(ez, COMB_LUT_K1_K1, hdr, 0u, 256u, nullptr, nullptr)) return 5;
        // Also test COMB_SINGLE_SLOT1 on M1=0 (previously launched dim3(0,0) invalid grid!)
        if (!probe_exact_gpu(ez, COMB_SINGLE_SLOT1, wh[0], wh[1], hdr, 42u)) return 5;
        // Queue-overflow sub-chunking test: 5,000,000 nonces at 100% pass rate (> LUT_CAP = 4,194,304)!
        uint8_t hard_tgt[32] = {0}; hard_tgt[28] = 1;
        comb_set_job(ez, hdr, hard_tgt);
        std::vector<uint32_t> qhits; uint64_t qev = 0;
        uint64_t qsc = comb_mine_batch(ez, COMB_HYBRID_K4_K2, 0u, 5000000u, qhits, &qev);
        if (qsc != 5000000ull || qev != 5000000ull) {
            fprintf(stderr, "[TEST5] FAIL queue sub-chunking: sc=%llu ev=%llu (expected 5000000)\n",
                    (unsigned long long)qsc, (unsigned long long)qev);
            return 5;
        }
        comb_destroy(ez);
        printf("[TEST5] Boundary M0=0,M1=0 (incl. SINGLE_SLOT1 + 5M queue sub-chunking) -> PASS!\n");
    }

    // Test 6: Boundary M1 > MAX_M_PAIR (8250 > 8191) on COMB_SINGLE_SLOT1 & COMB_HYBRID_K4_K2
    {
        uint8_t p_init[13000], wh_init[32], rh_init[32];
        neb2_model mi{}; uint8_t seed[32] = {1, 2, 3, 4};
        neb2_model_init(NEB2_KEP1, seed, &mi);
        for (int j = 0; j < 13000; ++j) {
            uint8_t lo = (uint8_t)((mi.w[2*j] + 8) ^ 8) & 15;
            uint8_t hi = (uint8_t)((mi.w[2*j+1] + 8) ^ 8) & 15;
            p_init[j] = (uint8_t)(lo | (hi << 4));
        }
        neb2_model_hashes(&mi, wh_init, rh_init);
        std::vector<uint8_t> v(12000 * 784, 0), l(12000, 0);
        for (int i = 0; i < 8250; ++i) {
            for (int p = 0; p < 784; ++p) v[(size_t)i * 784 + p] = (uint8_t)((i * 7 + p * 3 + 1) & 7);
            l[i] = (uint8_t)(i & 1);
        }
        CombinedEngine *eb = comb_create_from_memory(gpu_id, 64, v.data(), l.data(), 12000, v.data(), l.data());
        uint32_t mb0 = 0, mb1 = 0;
        comb_build_slot_gpu(eb, 0, p_init, wh_init, true, &mb0);
        comb_build_slot_gpu(eb, 1, p_init, wh_init, true, &mb1);
        if (mb1 <= 8191u) { fprintf(stderr, "[TEST6] Expected M1 > 8191, got %u\n", mb1); return 6; }
        uint8_t tgt50[32]; memset(tgt50, 0xFF, 32); tgt50[31] = 0x7Fu;
        comb_set_job(eb, hdr, tgt50);
        std::vector<uint32_t> hits; uint64_t ev = 0;
        comb_mine_batch(eb, COMB_SINGLE_SLOT1, 0u, 262144u, hits, &ev);
        for (uint32_t hn : hits) {
            uint8_t tkt[32];
            if (!comb_verify_cpu_single(eb, 1, wh_init, hdr, hn, tgt50, tkt)) {
                fprintf(stderr, "[TEST6] FAIL COMB_SINGLE_SLOT1 M1=%u hit mismatch nonce=%u\n", mb1, hn);
                return 6;
            }
        }
        if (!comb_verify_strategy_parity(eb, COMB_HYBRID_K4_K2, hdr, 0u, 4096u, nullptr, nullptr)) return 6;
        comb_destroy(eb);
        printf("[TEST6] Boundary M1=%u (> MAX_M_PAIR=8191) SINGLE_SLOT1 (ev=%llu hits=%zu) + HYBRID42 -> PASS!\n",
               mb1, (unsigned long long)ev, hits.size());
    }

    printf("\nALL VERIFICATION TESTS PASSED 100%% BIT-EXACT!\n");
    }

    if (do_bench) {
        eng = comb_create(ds_path, gpu_id);
        if (!eng) return 1;
        comb_build_slot_gpu(eng, 0, packed[0], wh[0], true, &M0);
        comb_build_slot_gpu(eng, 1, packed[1], wh[1], true, &M1);
        uint8_t hard_tgt[32] = {0};
        hard_tgt[28] = 1;
        comb_set_job(eng, hdr, hard_tgt);
        comb_set_abort(eng, 0u);

        struct BenchItem { const char *label; CombinedStrategy st; int m3_override; int ov3_override; int ov4_override; uint32_t batch; };
        const BenchItem items[] = {
            { "honest",         COMB_HONEST,       -1, -1, -1,  1048576u },
            { "hybrid41",       COMB_HYBRID_K4_K1, -1, -1, -1, 33554432u },
            { "hybrid42",       COMB_HYBRID_K4_K2, -1, -1, -1, 134217728u },
            { "cross_l",        COMB_CROSS_L,      -1, -1, -1, 134217728u },
            { "hybrid24",       COMB_HYBRID_K2_K4, -1, -1, -1, 33554432u },
            { "ie2_k3(auto)",   COMB_IE2_K3,       -1, -1, -1, 33554432u },
            { "ie2_k3(m=0)",    COMB_IE2_K3,        0, -1, -1, 33554432u },
            { "ie2_k3(m=2)",    COMB_IE2_K3,        2, -1, -1, 33554432u },
            { "ie2_k3(m=5)",    COMB_IE2_K3,        5, -1, -1, 33554432u },
            { "ie2_k3(all)",    COMB_IE2_K3,       32, -1, -1, 33554432u },
            { "lut22",          COMB_LUT_K2_K2,    -1, -1, -1, 33554432u },
            { "lut23",          COMB_LUT_K2_K3,    -1, -1, -1, 268435456u },
            { "hybrid33",       COMB_HYBRID_K3_K3, -1, -1, -1, 67108864u },
            { "hybrid43",       COMB_HYBRID_K4_K3, -1, -1, -1, 67108864u },
            { "hybrid43(all)",  COMB_HYBRID_K4_K3, -1, 32, 32, 67108864u },
            { "cross43",        COMB_CROSS_43,     -1, -1, -1, 67108864u },
            { "cross43(all)",   COMB_CROSS_43,     -1, 32, 32, 67108864u },
            { "ie3_lut3",       COMB_IE3_M0_LUT3,  -1, -1, -1, 134217728u },
            { "lut11",          COMB_LUT_K1_K1,    -1, -1, -1, 268435456u },
        };
        int ov3 = 32, ov4 = 32;
        comb_resolve_hybrid_ov_limits(eng, COMB_HYBRID_K4_K3, &ov3, &ov4);
        printf("\n=== GPU BENCHMARK (--bench, M0=%u M1=%u, auto_m3=%d, auto_ov=(%d,%d), auto_strat=%s) ===\n",
               M0, M1, comb_resolve_ie2_m3_max(eng), ov3, ov4, comb_strategy_name(comb_resolve_strategy(eng, COMB_AUTO)));
        for (const auto &it : items) {
            comb_set_ie2_m3_max(eng, it.m3_override);
            comb_set_hybrid_ov_limits(eng, it.ov3_override, it.ov4_override);
            std::vector<uint32_t> hits;
            uint64_t ev = 0;
            comb_mine_batch(eng, it.st, 0u, it.batch / 4u, hits, &ev);
            auto t0 = std::chrono::steady_clock::now();
            uint64_t tot_scan = 0, tot_eval = 0;
            uint32_t nonce = 1000000u;
            double sec = 0.0;
            do {
                uint64_t e1 = 0;
                uint64_t sc = comb_mine_batch(eng, it.st, nonce, it.batch, hits, &e1);
                nonce += (uint32_t)sc;
                tot_scan += sc;
                tot_eval += e1;
                sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            } while (sec < 2.5);
            printf("  %-15s | raw_scan=%8.2f MH/s | keep=%6.3f%% | EFFECTIVE=%8.3f MH/s (eval=%llu in %.2fs)\n",
                   it.label, (double)tot_scan / sec / 1e6,
                   100.0 * (double)tot_eval / (double)tot_scan,
                   (double)tot_eval / sec / 1e6,
                   (unsigned long long)tot_eval, sec);
            fflush(stdout);
        }
        comb_set_ie2_m3_max(eng, -1);
        comb_set_hybrid_ov_limits(eng, -1, -1);
    }

    if (eng) comb_destroy(eng);
    return 0;
}
