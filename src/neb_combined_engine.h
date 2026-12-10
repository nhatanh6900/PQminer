#pragma once
#include <cstdint>
#include <vector>

struct CombinedEngine;

enum CombinedStrategy : int {
    COMB_AUTO         = 0, // Auto-adaptive: picks highest effective MH/s for current (M0, M1)
    COMB_HYBRID_K4_K2 = 1, // Hybrid Sparse-Nonce: K0<=4 (L2 compact warp-dp4a) + K1<=2 (L2 D_PAIR1)
    COMB_HYBRID_K3_K2 = 2, // Order-2 IE Sparse:   K0<=3 (k0<=2 D_PAIR0 + k0==3 IE2+d_d5m filter) + K1<=2 (D_PAIR1)
    COMB_IE2_K3       = 2, // Alias for COMB_HYBRID_K3_K2 (Order-2 Inclusion-Exclusion k0=3)
    COMB_HYBRID_K4_K1 = 3, // Hybrid Sparse-Nonce: K0<=4 (L2 compact warp-dp4a) + K1<=1 (L1/L2 D_SINGLE1)
    COMB_LUT_K2_K2    = 4, // Pure Dual-Pair LUT:  K0<=2 (D_PAIR0) + K1<=2 (D_PAIR1), zero dp4a
    COMB_LUT_K1_K1    = 5, // Pure L2 Single LUT:  K0<=1 (D_SINGLE0) + K1<=1 (D_SINGLE1), zero dp4a/d_pair
    COMB_HONEST       = 6, // Honest Optimized:    100% of nonces (K0<=16, K1<=16), zero skipping
    COMB_SINGLE_SLOT1 = 7, // Pre-30420 single-slot fallback (Slot 1 TESS k<=2)
    COMB_CROSS_L      = 8, // Cross-L Hybrid:      (K0<=4 && K1<=2) || (K0<=2 && K1<=4), zero double-eval
    COMB_HYBRID_K2_K4 = 9, // Swapped Hybrid:      K0<=2 (L2 D_PAIR0) + K1<=4 (L2-resident Slot-1 warp-dp4a)
    COMB_LUT_K2_K3    = 10,// Fused/LUT Triple:    K0<=2 (D_PAIR0) + K1<=3 (D_TRIPLE1 for c2<R1), zero dp4a
    COMB_HYBRID_K3_K3 = 11,// Triple-Hybrid:       K0<=3 (D_PAIR0 + L2 eval0_q3) + K1<=3 (D_TRIPLE1 for c2<R1)
    COMB_IE3_M0_LUT3  = 12,// 1-Thr Zero-L4 IE:    K0<=2 LUT + k0==3 (m_all3==0 1-thr CL6) + K1<=3 (D_TRIPLE1)
    COMB_HYBRID_K4_K3 = 13,// Deep Triple-Hybrid:  K0<=4 (D_PAIR0 + eval0_q3 + eval0_q4) + K1<=3 (D_TRIPLE1 for c2<R1)
    COMB_CROSS_43     = 14 // Cross-43 Hybrid:     (K0<=4 && K1<=3_t1) || (K0<=2 && (K1==3_uncov || K1==4))
};

const char *comb_strategy_name(CombinedStrategy s);
CombinedStrategy comb_parse_strategy(const char *s);

// Create persistent CUDA engine for NEB v1.1.0 Combined Ticket (loads BOTH Slot 0 and Slot 1 from NMDS).
CombinedEngine *comb_create(const char *dataset_path, int gpu_id);

// Create persistent CUDA engine from in-memory KEP1 datasets (used for unit/vector tests).
CombinedEngine *comb_create_from_memory(
    int gpu_id,
    uint32_t n0, const uint8_t *vals0, const uint8_t *labs0,
    uint32_t n1, const uint8_t *vals1, const uint8_t *labs1);

void comb_destroy(CombinedEngine *e);

// GPU-Direct model build for a single slot (slot = 0 or 1).
// Unpacks 13,000-byte 4-bit KEP1 weights, verifies weights_hash, runs k_sample_grad_kep1
// on GPU (~3-6 ms), and optionally builds D_PAIR on GPU if need_pair is true.
// Returns elapsed ms, 0.0 if already cached on GPU (same weights_hash and pair status), or < 0 on error.
double comb_build_slot_gpu(
    CombinedEngine *e,
    int slot,
    const uint8_t packed_weights[13000],
    const uint8_t weights_hash[32],
    bool need_pair,
    uint32_t *out_M);

bool comb_has_slot_model(const CombinedEngine *e, int slot, const uint8_t weights_hash[32]);
bool comb_dataset_hash(const CombinedEngine *e, uint8_t out_hash[32]);
uint32_t comb_slot_N(const CombinedEngine *e, int slot);
uint32_t comb_slot_M(const CombinedEngine *e, int slot);

// Select best strategy for current (M0, M1) when strategy == COMB_AUTO.
CombinedStrategy comb_resolve_strategy(CombinedEngine *e, CombinedStrategy requested);

// Configure Order-2 IE (COMB_HYBRID_K3_K2 / COMB_IE2_K3) pre-ctr1 m_all3 popcount filter:
//   m3_max < 0  : auto-tune dynamically from (M0/N0, GPU L2/arch) (default)
//   0 <= m3_max <= 32 : explicit threshold (0 = skip L5 completely, 32 = keep all k0==3)
void comb_set_ie2_m3_max(CombinedEngine *e, int m3_max);
int  comb_resolve_ie2_m3_max(const CombinedEngine *e);

// Phase 14B: Per-block empirical knapsack m_ov pruning thresholds for HYBRID_K3_K3 / HYBRID_K4_K3.
//   m*_ov_max < 0     : auto-tune via empirical d_d5m PMF knapsack sweep (default)
//   0 <= m*_ov_max <= 32 : explicit popc(m_ov) cap (32 = keep all candidates)
void comb_set_hybrid_ov_limits(CombinedEngine *e, int m3_ov_max, int m4_ov_max);
void comb_resolve_hybrid_ov_limits(const CombinedEngine *e, CombinedStrategy st, int *out_m3_ov_max, int *out_m4_ov_max);

// Phase 15B: Zero-GPU CPU active count M for any 13000B packed model, and expected EFF (MH/s) from (M0, M1).
uint32_t comb_count_active_cpu(const CombinedEngine *e, int slot, const uint8_t packed_weights[13000]);
double   comb_estimate_eff_mhs_from_M(const CombinedEngine *e, CombinedStrategy requested, uint32_t M0, uint32_t M1);

// Upload 80-byte header precomputation + 32-byte LE target to GPU constant memory.
void comb_set_job(CombinedEngine *e, const uint8_t header80[80], const uint8_t target_le[32]);

// Zero-copy early abort flag (0 = run, 1 = abort).
void comb_set_abort(CombinedEngine *e, uint32_t v);
void comb_gpu_sync(CombinedEngine *e);

// Run 1 batch of `count` nonces starting at `start_nonce` using `strategy`.
// Appends candidate hit nonces to hits_out.
// Writes exact number of fully evaluated consensus-valid tickets to *out_evaluated.
// Returns total raw nonces scanned.
uint64_t comb_mine_batch(
    CombinedEngine *e,
    CombinedStrategy strategy,
    uint32_t start_nonce,
    uint32_t count,
    std::vector<uint32_t> &hits_out,
    uint64_t *out_evaluated);

// 100% bit-exact CPU verification via SilasEigen/neb v1.1.0 C reference
// (neb2_share_eval_slot(slot 0) + neb2_share_eval_slot(slot 1) + neb_combined_ticket).
bool comb_verify_cpu_combined(
    CombinedEngine *e,
    const uint8_t wh0[32],
    const uint8_t wh1[32],
    const uint8_t header80[80],
    uint32_t nonce,
    const uint8_t target_le[32],
    uint8_t ticket_out[32]);

// 100% bit-exact CPU verification for pre-30420 single-slot job (slot = 0 or 1).
bool comb_verify_cpu_single(
    CombinedEngine *e,
    int slot,
    const uint8_t wh[32],
    const uint8_t header80[80],
    uint32_t nonce,
    const uint8_t target_le[32],
    uint8_t ticket_out[32]);

// Parity check: GPU-Direct k_sample_grad_kep1 vs C reference neb2_sample_grad on all N samples of `slot`.
bool comb_verify_slot_grad_parity(CombinedEngine *e, int slot, const uint8_t packed_weights[13000]);

// Exact digest test helper: evaluates a small range of nonces on GPU using the specified strategy
// and checks every hit against C reference.
bool comb_verify_strategy_parity(
    CombinedEngine *e,
    CombinedStrategy strategy,
    const uint8_t header80[80],
    uint32_t start_nonce,
    uint32_t count,
    uint32_t *out_checked_eval,
    uint32_t *out_hits);
