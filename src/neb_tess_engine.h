#pragma once
#include <cstdint>
#include <vector>

struct TessEngine;

// Create persistent CUDA engine for NEB Slot 1
TessEngine* tess_create(const char *dataset_path, int gpu_id);
void tess_destroy(TessEngine *e);

// Phase 1 (Background CPU thread, zero GPU touch):
// Unpack 13,000-byte 4-bit weights, verify weights_hash, compute all N=7089
// sample gradients in parallel across nthreads, pack compact host staging buffers.
// Returns elapsed ms (or < 0 on error / hash mismatch).
double tess_prepare_model_cpu(
    TessEngine *e,
    const uint8_t packed_weights[13000],
    const uint8_t weights_hash[32],
    int nthreads,
    uint32_t *out_M,
    double *out_keep_k2_pct);


// Direct 100% GPU model builder (~15-25 ms total: unpack+verify wh, k_sample_grad_kep1, k_build_d_pair)
double tess_build_model_gpu_direct(
    TessEngine *e,
    const uint8_t packed_weights[13000],
    const uint8_t weights_hash[32],
    uint32_t *out_M,
    double *out_keep_k2_pct);

// Check whether CPU staging matches the requested weights_hash
bool tess_has_staged_model(const TessEngine *e, const uint8_t weights_hash[32]);
// Check whether GPU D_PAIR table is already built for weights_hash
bool tess_has_gpu_model(const TessEngine *e, const uint8_t weights_hash[32]);

// Phase 2 (GPU upload + k_build_d_pair kernel, ~3-5 ms):
// Builds D_PAIR on GPU from the staged CPU model. Returns elapsed ms.
double tess_upload_and_build_gpu(TessEngine *e);

// Upload 80-byte header precomputation + 32-byte LE target to GPU constant memory (<0.05 ms)
void tess_set_job(TessEngine *e, const uint8_t header80[80], const uint8_t target_le[32]);

// Run 1 micro-batch of `count` nonces starting at `start_nonce`.
// mode: 0 = FUSED (zero DRAM queue, L2-resident D_PAIR), 1 = DECOUPLED (Stage1 + Stage2)
// Appends any candidate hit nonces to hits_out.
// Returns the exact number of nonces evaluated (for true effective hashrate:
// note k<=2 filters nonces, so effective equivalent hashes = count * keep_rate_k2,
// or actual evaluated shares reported in *out_eval_count).
uint64_t tess_mine_batch(
    TessEngine *e,
    uint32_t start_nonce,
    uint32_t count,
    int mode,
    std::vector<uint32_t> &hits_out,
    uint64_t *out_eval_k2);

// Double-buffered zero-stall async batch API (slot = 0 or 1)
uint64_t tess_launch_batch_async(TessEngine *e, int slot, uint32_t start_nonce, uint32_t count);
void tess_collect_batch(TessEngine *e, int slot, std::vector<uint32_t> &hits_out, uint64_t *out_eval_k2);

// Zero-copy early abort flag for active batch (0 = run, 1 = abort)
void tess_set_abort(TessEngine *e, uint32_t v);

// Wait for GPU idle before handing GPU back to Pearl via SIGCONT
void tess_gpu_sync(TessEngine *e);

// 100% bit-exact CPU verification via official pow/ref/nebhash2.c before mining.submit
bool tess_verify_cpu(
    const TessEngine *e,
    const uint8_t header80[80],
    uint32_t nonce,
    const uint8_t target_le[32],
    uint8_t ticket_out[32]);

// Thread-safe CPU verification against a specific weights_hash snapshot
bool tess_verify_cpu_snapshot(
    TessEngine *e,
    const uint8_t weights_hash[32],
    const uint8_t header80[80],
    uint32_t nonce,
    const uint8_t target_le[32],
    uint8_t ticket_out[32]);

// Built-in self-test + micro-benchmark comparing FUSED vs DECOUPLED on loaded model
bool tess_verify_parity(TessEngine *e_cpu, TessEngine *e_gpu);
int tess_self_test_and_bench(TessEngine *e, double bench_sec);
