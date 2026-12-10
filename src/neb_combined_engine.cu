// ============================================================================
// NEB v1.1.0 Combined-Ticket (Kepler Slot 0 + TESS Slot 1) CUDA Mining Engine
// Spec: spec/combined-ticket.md (Mainnet hard fork at block 30420)
//
// Legitimate consensus-valid optimizations (100% bit-exact with SilasEigen/neb):
//  1. GPU-Direct per-sample gradient builder (k_sample_grad_kep1_slot):
//     ~3-6 ms on GPU per slot (replaces slow CPU fill_rows), rebuilds ONLY
//     the single slot whose weights_hash changed on each new block.
//  2. Pre-rolled BLAKE3 header + zero-word-trimmed 96-byte Combined BLAKE3
//     with Round-6 early reject on ticket[7] > bound[7].
//  3. Warp-compacted short-circuit Stage-1 filter:
//     Evaluates sparser Slot 1 (ChaCha8 ctr=1) FIRST, compacts passing threads
//     in per-warp SMEM queue to 100% warp efficiency before ChaCha8(ctr=0)!
//  4. Ultra-fast warp-per-nonce Stage-2 evaluator:
//     - Zero L4 clipping for k <= 4 (|sum| <= 4*64 = 256, exact!)
//     - 8-instruction __byte_perm 4x4 transpose + single __dp4a per weight
//     - Active-row d_mask skipping via __ballot_sync + __shfl_sync
//     - Algebraic hoisting of constant K subtraction: -(24*B + 8832) once/row
//     - L2-pinned compact tables (zero DRAM digest round-trip!)
//  5. Five selectable consensus-valid strategies + Auto-Adaptive selector:
//     - COMB_HYBRID_K4_K2 (K0<=4, K1<=2)
//     - COMB_HYBRID_K4_K1 (K0<=4, K1<=1, zero d_pair build)
//     - COMB_LUT_K2_K2    (K0<=2, K1<=2, pure LUT)
//     - COMB_LUT_K1_K1    (K0<=1, K1<=1, pure L2 LUT)
//     - COMB_HONEST       (K0<=16, K1<=16, 100% of nonces evaluated)
//     - COMB_SINGLE_SLOT1 (Pre-30420 single-slot Slot 1 fallback)
// ============================================================================
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <deque>
#include <array>
#include <atomic>
#include <mutex>
#include <thread>
#include <chrono>
#include <algorithm>
#include <string>

#include "neb_combined_engine.h"
#include "neb_ie3_common.h"

extern "C" {
#include "pow/ref/nebhash2.h"
#include "pow/ref/shares.h"
#include "pow/ref/blake3_min.h"
}

#define CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[CUDA ERR] %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

static constexpr uint32_t MAX_N_COMB    = 16384u;
static constexpr uint32_t MAX_M_COMB    = 16384u;
static constexpr uint32_t MAX_M_PAIR    = 8191u;
static constexpr uint32_t CL6_STRIDE    = 1440u; // 45 * 32 (padded from 1424 for 64B alignment)
// 8 GB-safe dual-slot ping-pong queue caps (7.0M x 16B = 112 MB/slot -> 224 MB total!)
static constexpr uint32_t LUT_CAP       = 1536u * 1024u;
static constexpr uint32_t Q3_CAP        = 1536u * 1024u;
static constexpr uint32_t Q4_CAP        = 2560u * 1024u;
static constexpr uint32_t Q1_3_CAP      =  768u * 1024u;
static constexpr uint32_t Q1_4_CAP      =  768u * 1024u;
static constexpr uint32_t MAX_HITS_COMB = 4096u;

// 16-byte coalesced candidate job (uint4):
//   w0: nonce
//   w1: a0_0 | (a0_1 << 16)
//   w2: a0_2 | (a0_3 << 16)
//   w3: a1_0 (13b) | (a1_1 << 13) (13b) | (k0 << 26) (3b) | (k1 << 29) (3b)
struct alignas(16) CandJob {
    uint32_t nonce;
    uint32_t a0_01;
    uint32_t a0_23;
    uint32_t a1_k;
};

struct CombS1Queues {
    CandJob  *lut_q;
    CandJob  *eval0_q3;
    CandJob  *eval0_q4;
    CandJob  *eval1_q3;
    CandJob  *eval1_q4;
    uint32_t *q_cnts;
};

// Precomputed 80-byte NEB header state WITH Round-0 Column-1 + Diagonal Fold!
// Col 1 is pre-rolled through first half of G(m2, nonce) + (v1+v5), AND
// Round-0 Diagonal folds v2_7_sum=v2+v7, v3_4_sum=v3+v4, v14_d3=rotr16(v14^v3_4_sum)!
struct CombB3HeaderPre {
    uint32_t m0, m1, m2;
    uint32_t v0_r0, v4_r0, v6_r0, v8_r0, v12_r0;
    uint32_t v1_half_sum, v5_half, v9_half, v13_half;
    uint32_t v2_7_sum, v7_r0, v10_r0;
    uint32_t v3_4_sum, v11_r0, v14_d3, v15_r0;
};

__constant__ CombB3HeaderPre c_pre;
__constant__ uint32_t        c_D0[8];
__constant__ uint32_t        c_D0_L4[8]; // D0 contribution of Layer 4 only (o=0..31, q=0..767)
__constant__ uint32_t        c_bound[8];

struct CombLut23Params {
    const uint32_t *d_bits0;
    const uint32_t *d_bits1;
    const uint16_t *d_aid0;
    const uint16_t *d_aid1;
    const uint32_t *d_single0;
    const uint32_t *d_single1;
    const uint32_t *d_pair0;
    const uint32_t *d_pair1;
    const uint32_t *d_triple1;
    uint32_t       *d_hits;
    uint32_t       *d_eval_cnt;
    uint32_t        N0, N1, M0, M1, R1, max_hits;
};
__constant__ CombLut23Params c_lut23;

struct CombS1Queues;
struct CombS1Params {
    const uint32_t     *d_bits0;
    const uint32_t     *d_bits1;
    const uint16_t     *d_aid0;
    const uint16_t     *d_aid1;
    const uint32_t     *d_d5m0;
    const uint32_t     *d_single0;
    const uint32_t     *d_single1;
    const uint32_t     *d_pair0;
    const uint32_t     *d_pair1;
    const uint32_t     *d_triple1;
    const CombS1Queues *d_qs[2];
    uint32_t           *d_hits[2];
    uint32_t            N0, N1, M0, M1, R1, m3_max, m3_ov_max, m4_ov_max, max_hits;
};
__constant__ CombS1Params c_s1;

// ============================================================================
// Fast PTX Rotations & BLAKE3 / ChaCha8 Primitives
// ============================================================================
__device__ __forceinline__ uint32_t c_rotr16(uint32_t x) { return __byte_perm(x, 0u, 0x1032u); }
__device__ __forceinline__ uint32_t c_rotr8 (uint32_t x) { return __byte_perm(x, 0u, 0x0321u); }
__device__ __forceinline__ uint32_t c_rotl8 (uint32_t x) { return __byte_perm(x, 0u, 0x2103u); }
__device__ __forceinline__ uint32_t c_rotr12(uint32_t x) { return __funnelshift_r(x, x, 12); }
__device__ __forceinline__ uint32_t c_rotr7 (uint32_t x) { return __funnelshift_r(x, x, 7); }
__device__ __forceinline__ uint32_t c_rotl12(uint32_t x) { return __funnelshift_l(x, x, 12); }
__device__ __forceinline__ uint32_t c_rotl7 (uint32_t x) { return __funnelshift_l(x, x, 7); }

// Pipe-balanced 32-bit add helpers:
// - c_add_imad: always emits IMAD (mad.lo.u32) via runtime `one=1u` to offload ALU -> FMA pipe.
// - c_add_s1_fma: Stage-1 100% IMAD (matches neb_tess_engine.cu FMA/ALU pipe balance on sm_75 & sm_120).
// - c_add_fma: ~2:1 IADD3:IMAD mix on sm_80+ for Stage 2 BLAKE3 (keeps register count <= 63 on sm_120).
__device__ __forceinline__ uint32_t c_add_imad(uint32_t a, uint32_t b, uint32_t one) {
    uint32_t d;
    asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(one), "r"(b));
    return d;
}

__device__ __forceinline__ uint32_t c_add_s1_fma(uint32_t a, uint32_t b, uint32_t one) {
    return c_add_imad(a, b, one);
}

__device__ __forceinline__ uint32_t c_add_s1_c_fma(uint32_t a, uint32_t b, uint32_t one) {
    return c_add_imad(a, b, one);
}

__device__ __forceinline__ uint32_t c_add_b3_late(uint32_t a, uint32_t b, uint32_t one) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    (void)one;
    return a + b;
#else
    return c_add_imad(a, b, one);
#endif
}

__device__ __forceinline__ uint32_t c_add_fma(uint32_t a, uint32_t b, uint32_t one) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    return c_add_imad(a, b, one);
#else
    (void)one;
    return a + b;
#endif
}

__device__ __forceinline__ void c_g3(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t mx, uint32_t my) {
    a = a + b + mx; d = c_rotr16(d ^ a);
    c = c + d;      b = c_rotr12(b ^ c);
    a = a + b + my; d = c_rotr8(d ^ a);
    c = c + d;      b = c_rotr7(b ^ c);
}
__device__ __forceinline__ void c_g3_z0(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d) {
    a = a + b;      d = c_rotr16(d ^ a);
    c = c + d;      b = c_rotr12(b ^ c);
    a = a + b;      d = c_rotr8(d ^ a);
    c = c + d;      b = c_rotr7(b ^ c);
}
__device__ __forceinline__ void c_g3_zx(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t my) {
    a = a + b;      d = c_rotr16(d ^ a);
    c = c + d;      b = c_rotr12(b ^ c);
    a = a + b + my; d = c_rotr8(d ^ a);
    c = c + d;      b = c_rotr7(b ^ c);
}
__device__ __forceinline__ void c_g3_zy(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t mx) {
    a = a + b + mx; d = c_rotr16(d ^ a);
    c = c + d;      b = c_rotr12(b ^ c);
    a = a + b;      d = c_rotr8(d ^ a);
    c = c + d;      b = c_rotr7(b ^ c);
}

// Pipe-balanced BLAKE3 G variants:
// - Keeps 3-input a+b+m on 1-op IADD3
// - sm_75: all 2-input adds on IMAD; sm_80+: ~2:1 IADD3:IMAD mix (second c+=d on IMAD)!
__device__ __forceinline__ void c_g3_fma(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t mx, uint32_t my, uint32_t one) {
    a = a + b + mx;             d = c_rotr16(d ^ a);
    c = c_add_fma(c,d,one);     b = c_rotr12(b ^ c);
    a = a + b + my;             d = c_rotr8(d ^ a);
    c = c_add_b3_late(c,d,one); b = c_rotr7(b ^ c);
}
__device__ __forceinline__ void c_g3_z0_fma(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t one) {
    a = c_add_fma(a,b,one);     d = c_rotr16(d ^ a);
    c = c_add_fma(c,d,one);     b = c_rotr12(b ^ c);
    a = c_add_fma(a,b,one);     d = c_rotr8(d ^ a);
    c = c_add_b3_late(c,d,one); b = c_rotr7(b ^ c);
}
__device__ __forceinline__ void c_g3_zx_fma(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t my, uint32_t one) {
    a = c_add_fma(a,b,one);     d = c_rotr16(d ^ a);
    c = c_add_fma(c,d,one);     b = c_rotr12(b ^ c);
    a = a + b + my;             d = c_rotr8(d ^ a);
    c = c_add_b3_late(c,d,one); b = c_rotr7(b ^ c);
}
__device__ __forceinline__ void c_g3_zy_fma(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t mx, uint32_t one) {
    a = a + b + mx;             d = c_rotr16(d ^ a);
    c = c_add_fma(c,d,one);     b = c_rotr12(b ^ c);
    a = c_add_fma(a,b,one);     d = c_rotr8(d ^ a);
    c = c_add_b3_late(c,d,one); b = c_rotr7(b ^ c);
}

__device__ __forceinline__ void c_g3_s1_fma(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t mx, uint32_t my, uint32_t one) {
    a = a + b + mx;               d = c_rotr16(d ^ a);
    c = c_add_s1_c_fma(c,d,one);  b = c_rotr12(b ^ c);
    a = a + b + my;               d = c_rotr8(d ^ a);
    c = c_add_s1_c_fma(c,d,one);  b = c_rotr7(b ^ c);
}
__device__ __forceinline__ void c_g3_z0_s1_fma(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t one) {
    a = c_add_s1_fma(a,b,one);    d = c_rotr16(d ^ a);
    c = c_add_s1_c_fma(c,d,one);  b = c_rotr12(b ^ c);
    a = c_add_s1_fma(a,b,one);    d = c_rotr8(d ^ a);
    c = c_add_s1_c_fma(c,d,one);  b = c_rotr7(b ^ c);
}
__device__ __forceinline__ void c_g3_zx_s1_fma(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t my, uint32_t one) {
    a = c_add_s1_fma(a,b,one);    d = c_rotr16(d ^ a);
    c = c_add_s1_c_fma(c,d,one);  b = c_rotr12(b ^ c);
    a = a + b + my;               d = c_rotr8(d ^ a);
    c = c_add_s1_c_fma(c,d,one);  b = c_rotr7(b ^ c);
}
__device__ __forceinline__ void c_g3_zy_s1_fma(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t mx, uint32_t one) {
    a = a + b + mx;               d = c_rotr16(d ^ a);
    c = c_add_s1_c_fma(c,d,one);  b = c_rotr12(b ^ c);
    a = c_add_s1_fma(a,b,one);    d = c_rotr8(d ^ a);
    c = c_add_s1_c_fma(c,d,one);  b = c_rotr7(b ^ c);
}

__device__ __forceinline__ void c_b3_header_key_s1(const CombB3HeaderPre &pre, uint32_t nonce, uint32_t key[8], uint32_t one) {
    const uint32_t m0 = pre.m0, m1 = pre.m1, m2 = pre.m2, m3 = nonce;
    uint32_t v0=pre.v0_r0, v4=pre.v4_r0, v6=pre.v6_r0, v8=pre.v8_r0, v12=pre.v12_r0;
    uint32_t v1  = c_add_s1_fma(pre.v1_half_sum, m3, one);
    uint32_t v13 = c_rotr8(pre.v13_half ^ v1);
    uint32_t v9  = c_add_s1_c_fma(pre.v9_half, v13, one);
    uint32_t v5  = c_rotr7(pre.v5_half ^ v9);
    uint32_t v7=pre.v7_r0, v10=pre.v10_r0, v11=pre.v11_r0, v15=pre.v15_r0;

    c_g3_z0_s1_fma(v0, v5, v10, v15, one);
    c_g3_z0_s1_fma(v1, v6, v11, v12, one);

    uint32_t v2 = pre.v2_7_sum; v13 = c_rotr16(v13 ^ v2);
    v8 = c_add_s1_c_fma(v8, v13, one); v7 = c_rotr12(v7 ^ v8);
    v2 = c_add_s1_fma(v2, v7,  one);   v13 = c_rotr8(v13 ^ v2);
    v8 = c_add_s1_c_fma(v8, v13, one); v7 = c_rotr7(v7 ^ v8);

    uint32_t v3 = pre.v3_4_sum, v14 = pre.v14_d3;
    v9 = c_add_s1_c_fma(v9, v14, one); v4 = c_rotr12(v4 ^ v9);
    v3 = c_add_s1_fma(v3, v4,  one);   v14 = c_rotr8(v14 ^ v3);
    v9 = c_add_s1_c_fma(v9, v14, one); v4 = c_rotr7(v4 ^ v9);

    c_g3_zy_s1_fma(v0,v4,v8,v12, m2, one); c_g3_zy_s1_fma(v1,v5,v9,v13, m3, one);
    c_g3_zx_s1_fma(v2,v6,v10,v14,m0, one); c_g3_z0_s1_fma(v3,v7,v11,v15,    one);
    c_g3_zy_s1_fma(v0,v5,v10,v15,m1, one); c_g3_z0_s1_fma(v1,v6,v11,v12,    one);
    c_g3_z0_s1_fma(v2,v7,v8,v13,     one); c_g3_z0_s1_fma(v3,v4,v9,v14,     one);

    c_g3_zy_s1_fma(v0,v4,v8,v12, m3, one); c_g3_z0_s1_fma(v1,v5,v9,v13,     one);
    c_g3_zx_s1_fma(v2,v6,v10,v14,m2, one); c_g3_z0_s1_fma(v3,v7,v11,v15,    one);
    c_g3_z0_s1_fma(v0,v5,v10,v15,    one); c_g3_zx_s1_fma(v1,v6,v11,v12,m0, one);
    c_g3_z0_s1_fma(v2,v7,v8,v13,     one); c_g3_zx_s1_fma(v3,v4,v9,v14, m1, one);

    c_g3_z0_s1_fma(v0,v4,v8,v12,     one); c_g3_z0_s1_fma(v1,v5,v9,v13,     one);
    c_g3_zx_s1_fma(v2,v6,v10,v14,m3, one); c_g3_z0_s1_fma(v3,v7,v11,v15,    one);
    c_g3_zx_s1_fma(v0,v5,v10,v15,m0, one); c_g3_zx_s1_fma(v1,v6,v11,v12,m2, one);
    c_g3_z0_s1_fma(v2,v7,v8,v13,     one); c_g3_zy_s1_fma(v3,v4,v9,v14, m1, one);

    c_g3_z0_s1_fma(v0,v4,v8,v12,     one); c_g3_z0_s1_fma(v1,v5,v9,v13,     one);
    c_g3_z0_s1_fma(v2,v6,v10,v14,    one); c_g3_z0_s1_fma(v3,v7,v11,v15,    one);
    c_g3_zx_s1_fma(v0,v5,v10,v15,m2, one); c_g3_zx_s1_fma(v1,v6,v11,v12,m3, one);
    c_g3_s1_fma(v2,v7,v8,v13, m0,m1, one); c_g3_z0_s1_fma(v3,v4,v9,v14,     one);

    c_g3_z0_s1_fma(v0,v4,v8,v12,     one); c_g3_z0_s1_fma(v1,v5,v9,v13,     one);
    c_g3_z0_s1_fma(v2,v6,v10,v14,    one); c_g3_zx_s1_fma(v3,v7,v11,v15,m1, one);
    c_g3_zx_s1_fma(v0,v5,v10,v15,m3, one); c_g3_zy_s1_fma(v1,v6,v11,v12,m0, one);
    c_g3_zy_s1_fma(v2,v7,v8,v13, m2, one); c_g3_z0_s1_fma(v3,v4,v9,v14,     one);

    c_g3_z0_s1_fma(v0,v4,v8,v12,     one); c_g3_zx_s1_fma(v1,v5,v9,v13, m0, one);
    c_g3_zy_s1_fma(v2,v6,v10,v14,m1, one); c_g3_z0_s1_fma(v3,v7,v11,v15,    one);
    c_g3_z0_s1_fma(v0,v5,v10,v15,    one); c_g3_zy_s1_fma(v1,v6,v11,v12,m2, one);
    c_g3_zy_s1_fma(v2,v7,v8,v13, m3, one); c_g3_z0_s1_fma(v3,v4,v9,v14,     one);

    key[0]=v0^v8; key[1]=v1^v9; key[2]=v2^v10; key[3]=v3^v11;
    key[4]=v4^v12;key[5]=v5^v13;key[6]=v6^v14; key[7]=v7^v15;
}

__device__ __forceinline__ void c_b3_header_key_fma(const CombB3HeaderPre &pre, uint32_t nonce, uint32_t key[8], uint32_t one) {
    const uint32_t m0 = pre.m0, m1 = pre.m1, m2 = pre.m2, m3 = nonce;
    uint32_t v0=pre.v0_r0, v4=pre.v4_r0, v6=pre.v6_r0, v8=pre.v8_r0, v12=pre.v12_r0;
    uint32_t v1  = c_add_fma(pre.v1_half_sum, m3, one);
    uint32_t v13 = c_rotr8(pre.v13_half ^ v1);
    uint32_t v9  = c_add_fma(pre.v9_half, v13, one);
    uint32_t v5  = c_rotr7(pre.v5_half ^ v9);
    uint32_t v7=pre.v7_r0, v10=pre.v10_r0, v11=pre.v11_r0, v15=pre.v15_r0;

    c_g3_z0_fma(v0, v5, v10, v15, one);
    c_g3_z0_fma(v1, v6, v11, v12, one);

    uint32_t v2 = pre.v2_7_sum; v13 = c_rotr16(v13 ^ v2);
    v8 = c_add_fma(v8, v13, one); v7 = c_rotr12(v7 ^ v8);
    v2 = c_add_fma(v2, v7,  one); v13 = c_rotr8(v13 ^ v2);
    v8 = c_add_imad(v8, v13, one); v7 = c_rotr7(v7 ^ v8);

    uint32_t v3 = pre.v3_4_sum, v14 = pre.v14_d3;
    v9 = c_add_fma(v9, v14, one); v4 = c_rotr12(v4 ^ v9);
    v3 = c_add_fma(v3, v4,  one); v14 = c_rotr8(v14 ^ v3);
    v9 = c_add_imad(v9, v14, one); v4 = c_rotr7(v4 ^ v9);

    c_g3_zy_fma(v0,v4,v8,v12, m2, one); c_g3_zy_fma(v1,v5,v9,v13, m3, one);
    c_g3_zx_fma(v2,v6,v10,v14,m0, one); c_g3_z0_fma(v3,v7,v11,v15,    one);
    c_g3_zy_fma(v0,v5,v10,v15,m1, one); c_g3_z0_fma(v1,v6,v11,v12,    one);
    c_g3_z0_fma(v2,v7,v8,v13,     one); c_g3_z0_fma(v3,v4,v9,v14,     one);

    c_g3_zy_fma(v0,v4,v8,v12, m3, one); c_g3_z0_fma(v1,v5,v9,v13,     one);
    c_g3_zx_fma(v2,v6,v10,v14,m2, one); c_g3_z0_fma(v3,v7,v11,v15,    one);
    c_g3_z0_fma(v0,v5,v10,v15,    one); c_g3_zx_fma(v1,v6,v11,v12,m0, one);
    c_g3_z0_fma(v2,v7,v8,v13,     one); c_g3_zx_fma(v3,v4,v9,v14, m1, one);

    c_g3_z0_fma(v0,v4,v8,v12,     one); c_g3_z0_fma(v1,v5,v9,v13,     one);
    c_g3_zx_fma(v2,v6,v10,v14,m3, one); c_g3_z0_fma(v3,v7,v11,v15,    one);
    c_g3_zx_fma(v0,v5,v10,v15,m0, one); c_g3_zx_fma(v1,v6,v11,v12,m2, one);
    c_g3_z0_fma(v2,v7,v8,v13,     one); c_g3_zy_fma(v3,v4,v9,v14, m1, one);

    c_g3_z0_fma(v0,v4,v8,v12,     one); c_g3_z0_fma(v1,v5,v9,v13,     one);
    c_g3_z0_fma(v2,v6,v10,v14,    one); c_g3_z0_fma(v3,v7,v11,v15,    one);
    c_g3_zx_fma(v0,v5,v10,v15,m2, one); c_g3_zx_fma(v1,v6,v11,v12,m3, one);
    c_g3_fma(v2,v7,v8,v13, m0,m1, one); c_g3_z0_fma(v3,v4,v9,v14,     one);

    c_g3_z0_fma(v0,v4,v8,v12,     one); c_g3_z0_fma(v1,v5,v9,v13,     one);
    c_g3_z0_fma(v2,v6,v10,v14,    one); c_g3_zx_fma(v3,v7,v11,v15,m1, one);
    c_g3_zx_fma(v0,v5,v10,v15,m3, one); c_g3_zy_fma(v1,v6,v11,v12,m0, one);
    c_g3_zy_fma(v2,v7,v8,v13, m2, one); c_g3_z0_fma(v3,v4,v9,v14,     one);

    c_g3_z0_fma(v0,v4,v8,v12,     one); c_g3_zx_fma(v1,v5,v9,v13, m0, one);
    c_g3_zy_fma(v2,v6,v10,v14,m1, one); c_g3_z0_fma(v3,v7,v11,v15,    one);
    c_g3_z0_fma(v0,v5,v10,v15,    one); c_g3_zy_fma(v1,v6,v11,v12,m2, one);
    c_g3_zy_fma(v2,v7,v8,v13, m3, one); c_g3_z0_fma(v3,v4,v9,v14,     one);

    key[0]=v0^v8; key[1]=v1^v9; key[2]=v2^v10; key[3]=v3^v11;
    key[4]=v4^v12;key[5]=v5^v13;key[6]=v6^v14; key[7]=v7^v15;
}

__device__ __forceinline__ void c_b3_header_key(const CombB3HeaderPre &pre, uint32_t nonce, uint32_t key[8]) {
    const uint32_t m0 = pre.m0, m1 = pre.m1, m2 = pre.m2, m3 = nonce;
    uint32_t v0=pre.v0_r0, v4=pre.v4_r0, v6=pre.v6_r0, v8=pre.v8_r0, v12=pre.v12_r0;
    // Round 0 Col 1 second half (first half + v1+v5 precomputed on host!)
    uint32_t v1  = pre.v1_half_sum + m3;
    uint32_t v13 = c_rotr8(pre.v13_half ^ v1);
    uint32_t v9  = pre.v9_half + v13;
    uint32_t v5  = c_rotr7(pre.v5_half ^ v9);
    uint32_t v7=pre.v7_r0, v10=pre.v10_r0, v11=pre.v11_r0, v15=pre.v15_r0;

    c_g3_z0(v0, v5, v10, v15);
    c_g3_z0(v1, v6, v11, v12);

    uint32_t v2 = pre.v2_7_sum; v13 = c_rotr16(v13 ^ v2);
    v8 = v8 + v13; v7 = c_rotr12(v7 ^ v8);
    v2 = v2 + v7;  v13 = c_rotr8(v13 ^ v2);
    v8 = v8 + v13; v7 = c_rotr7(v7 ^ v8);

    uint32_t v3 = pre.v3_4_sum, v14 = pre.v14_d3;
    v9 = v9 + v14; v4 = c_rotr12(v4 ^ v9);
    v3 = v3 + v4;  v14 = c_rotr8(v14 ^ v3);
    v9 = v9 + v14; v4 = c_rotr7(v4 ^ v9);

    c_g3_zy(v0,v4,v8,v12, m2); c_g3_zy(v1,v5,v9,v13, m3);
    c_g3_zx(v2,v6,v10,v14,m0); c_g3_z0(v3,v7,v11,v15);
    c_g3_zy(v0,v5,v10,v15,m1); c_g3_z0(v1,v6,v11,v12);
    c_g3_z0(v2,v7,v8,v13);     c_g3_z0(v3,v4,v9,v14);

    c_g3_zy(v0,v4,v8,v12, m3); c_g3_z0(v1,v5,v9,v13);
    c_g3_zx(v2,v6,v10,v14,m2); c_g3_z0(v3,v7,v11,v15);
    c_g3_z0(v0,v5,v10,v15);    c_g3_zx(v1,v6,v11,v12,m0);
    c_g3_z0(v2,v7,v8,v13);     c_g3_zx(v3,v4,v9,v14, m1);

    c_g3_z0(v0,v4,v8,v12);     c_g3_z0(v1,v5,v9,v13);
    c_g3_zx(v2,v6,v10,v14,m3); c_g3_z0(v3,v7,v11,v15);
    c_g3_zx(v0,v5,v10,v15,m0); c_g3_zx(v1,v6,v11,v12,m2);
    c_g3_z0(v2,v7,v8,v13);     c_g3_zy(v3,v4,v9,v14, m1);

    c_g3_z0(v0,v4,v8,v12);     c_g3_z0(v1,v5,v9,v13);
    c_g3_z0(v2,v6,v10,v14);    c_g3_z0(v3,v7,v11,v15);
    c_g3_zx(v0,v5,v10,v15,m2); c_g3_zx(v1,v6,v11,v12,m3);
    c_g3(v2,v7,v8,v13, m0,m1); c_g3_z0(v3,v4,v9,v14);

    c_g3_z0(v0,v4,v8,v12);     c_g3_z0(v1,v5,v9,v13);
    c_g3_z0(v2,v6,v10,v14);    c_g3_zx(v3,v7,v11,v15,m1);
    c_g3_zx(v0,v5,v10,v15,m3); c_g3_zy(v1,v6,v11,v12,m0);
    c_g3_zy(v2,v7,v8,v13, m2); c_g3_z0(v3,v4,v9,v14);

    c_g3_z0(v0,v4,v8,v12);     c_g3_zx(v1,v5,v9,v13, m0);
    c_g3_zy(v2,v6,v10,v14,m1); c_g3_z0(v3,v7,v11,v15);
    c_g3_z0(v0,v5,v10,v15);    c_g3_zy(v1,v6,v11,v12,m2);
    c_g3_zy(v2,v7,v8,v13, m3); c_g3_z0(v3,v4,v9,v14);

    key[0]=v0^v8; key[1]=v1^v9; key[2]=v2^v10; key[3]=v3^v11;
    key[4]=v4^v12;key[5]=v5^v13;key[6]=v6^v14; key[7]=v7^v15;
}

// 96-byte Combined Ticket: BLAKE3(d0[0..7] || d1[0..7] || key[0..7]) <= c_bound
// Block 0: [d0, d1], blen=64, flags=1 (CHUNK_START)
// Block 1: [key, 0..0], blen=32, flags=10 (CHUNK_END | ROOT), zero-word trimmed + R6 early reject
__device__ __forceinline__ void c_b3_combined_block0(
    const uint32_t d0[8], const uint32_t d1[8], uint32_t cv[8])
{
    uint32_t m0=d0[0], m1=d0[1], m2=d0[2], m3=d0[3], m4=d0[4], m5=d0[5], m6=d0[6], m7=d0[7];
    uint32_t m8=d1[0], m9=d1[1], m10=d1[2], m11=d1[3], m12=d1[4], m13=d1[5], m14=d1[6], m15=d1[7];
    uint32_t v0=0x6A09E667u, v1=0xBB67AE85u, v2=0x3C6EF372u, v3=0xA54FF53Au,
             v4=0x510E527Fu, v5=0x9B05688Cu, v6=0x1F83D9ABu, v7=0x5BE0CD19u,
             v8=0x6A09E667u, v9=0xBB67AE85u, v10=0x3C6EF372u, v11=0xA54FF53Au,
             v12=0u, v13=0u, v14=64u, v15=1u;
    #define B3R_C(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15) \
        c_g3(v0,v4,v8,v12,  a0, a1);  c_g3(v1,v5,v9,v13,  a2, a3); \
        c_g3(v2,v6,v10,v14, a4, a5);  c_g3(v3,v7,v11,v15, a6, a7); \
        c_g3(v0,v5,v10,v15, a8, a9);  c_g3(v1,v6,v11,v12, a10,a11); \
        c_g3(v2,v7,v8,v13,  a12,a13); c_g3(v3,v4,v9,v14,  a14,a15);
    B3R_C(m0,m1,m2,m3,m4,m5,m6,m7,m8,m9,m10,m11,m12,m13,m14,m15);
    B3R_C(m2,m6,m3,m10,m7,m0,m4,m13,m1,m11,m12,m5,m9,m14,m15,m8);
    B3R_C(m3,m4,m10,m12,m13,m2,m7,m14,m6,m5,m9,m0,m11,m15,m8,m1);
    B3R_C(m10,m7,m12,m9,m14,m3,m13,m15,m4,m0,m11,m2,m5,m8,m1,m6);
    B3R_C(m12,m13,m9,m11,m15,m10,m14,m8,m7,m2,m5,m3,m0,m1,m6,m4);
    B3R_C(m9,m14,m11,m5,m8,m12,m15,m1,m13,m3,m0,m10,m2,m6,m4,m7);
    B3R_C(m11,m15,m5,m0,m1,m9,m8,m6,m14,m10,m2,m12,m3,m4,m7,m13);
    #undef B3R_C
    cv[0]=v0^v8;  cv[1]=v1^v9;  cv[2]=v2^v10; cv[3]=v3^v11;
    cv[4]=v4^v12; cv[5]=v5^v13; cv[6]=v6^v14; cv[7]=v7^v15;
}

__device__ __forceinline__ bool c_b3_combined_block1_le(const uint32_t cv[8], const uint32_t key[8]) {
    uint32_t v0=cv[0], v1=cv[1], v2=cv[2], v3=cv[3], v4=cv[4], v5=cv[5], v6=cv[6], v7=cv[7];
    uint32_t v8=0x6A09E667u, v9=0xBB67AE85u, v10=0x3C6EF372u, v11=0xA54FF53Au,
             v12=0u, v13=0u, v14=32u, v15=10u;

    uint32_t m0=key[0], m1=key[1], m2=key[2], m3=key[3],
             m4=key[4], m5=key[5], m6=key[6], m7=key[7];

    // R0: (m0,m1)(m2,m3)(m4,m5)(m6,m7) | z0 z0 z0 z0
    c_g3(v0,v4,v8,v12, m0,m1);  c_g3(v1,v5,v9,v13, m2,m3);
    c_g3(v2,v6,v10,v14,m4,m5);  c_g3(v3,v7,v11,v15,m6,m7);
    c_g3_z0(v0,v5,v10,v15);     c_g3_z0(v1,v6,v11,v12);
    c_g3_z0(v2,v7,v8,v13);      c_g3_z0(v3,v4,v9,v14);

    // R1: (m2,m6)(m3,0)(m7,m0)(m4,0) | (m1,0)(0,m5)(0,0)(0,0)
    c_g3(v0,v4,v8,v12, m2,m6);  c_g3_zy(v1,v5,v9,v13, m3);
    c_g3(v2,v6,v10,v14,m7,m0);  c_g3_zy(v3,v7,v11,v15,m4);
    c_g3_zy(v0,v5,v10,v15,m1);  c_g3_zx(v1,v6,v11,v12,m5);
    c_g3_z0(v2,v7,v8,v13);      c_g3_z0(v3,v4,v9,v14);

    // R2: (m3,m4)(0,0)(0,m2)(m7,0) | (m6,m5)(0,m0)(0,0)(0,m1)
    c_g3(v0,v4,v8,v12, m3,m4);  c_g3_z0(v1,v5,v9,v13);
    c_g3_zx(v2,v6,v10,v14,m2);  c_g3_zy(v3,v7,v11,v15,m7);
    c_g3(v0,v5,v10,v15,m6,m5);  c_g3_zx(v1,v6,v11,v12,m0);
    c_g3_z0(v2,v7,v8,v13);      c_g3_zx(v3,v4,v9,v14, m1);

    // R3: (0,m7)(0,0)(0,m3)(0,0) | (m4,m0)(0,m2)(m5,0)(m1,m6)
    c_g3_zx(v0,v4,v8,v12, m7);  c_g3_z0(v1,v5,v9,v13);
    c_g3_zx(v2,v6,v10,v14,m3);  c_g3_z0(v3,v7,v11,v15);
    c_g3(v0,v5,v10,v15,m4,m0);  c_g3_zx(v1,v6,v11,v12,m2);
    c_g3_zy(v2,v7,v8,v13, m5);  c_g3(v3,v4,v9,v14, m1,m6);

    // R4: (0,0)(0,0)(0,0)(0,0) | (m7,m2)(m5,m3)(m0,m1)(m6,m4)
    c_g3_z0(v0,v4,v8,v12);      c_g3_z0(v1,v5,v9,v13);
    c_g3_z0(v2,v6,v10,v14);     c_g3_z0(v3,v7,v11,v15);
    c_g3(v0,v5,v10,v15,m7,m2);  c_g3(v1,v6,v11,v12,m5,m3);
    c_g3(v2,v7,v8,v13, m0,m1);  c_g3(v3,v4,v9,v14, m6,m4);

    // R5: (0,0)(0,m5)(0,0)(0,m1) | (0,m3)(m0,0)(m2,m6)(m4,m7)
    c_g3_z0(v0,v4,v8,v12);      c_g3_zx(v1,v5,v9,v13, m5);
    c_g3_z0(v2,v6,v10,v14);     c_g3_zx(v3,v7,v11,v15,m1);
    c_g3_zx(v0,v5,v10,v15,m3);  c_g3_zy(v1,v6,v11,v12,m0);
    c_g3(v2,v7,v8,v13, m2,m6);  c_g3(v3,v4,v9,v14, m4,m7);

    // R6 columns: (0,0)(m5,m0)(m1,0)(0,m6)
    c_g3_z0(v0,v4,v8,v12);      c_g3(v1,v5,v9,v13, m5,m0);
    c_g3_zy(v2,v6,v10,v14,m1);  c_g3_zx(v3,v7,v11,v15,m6);
    // R6 diagonals for v15 and v7 -> early reject on t7 > c_bound[7]
    c_g3_z0(v0,v5,v10,v15);
    c_g3(v2,v7,v8,v13, m3,m4);
    const uint32_t t7 = v7 ^ v15;
    if (t7 > c_bound[7]) return false;
    if (t7 < c_bound[7]) return true;

    c_g3_zy(v1,v6,v11,v12, m2);
    c_g3_zy(v3,v4,v9,v14,  m7);
    uint32_t tkt[8];
    tkt[0]=v0^v8; tkt[1]=v1^v9; tkt[2]=v2^v10; tkt[3]=v3^v11;
    tkt[4]=v4^v12;tkt[5]=v5^v13;tkt[6]=v6^v14; tkt[7]=t7;
    #pragma unroll
    for (int w = 6; w >= 0; --w) {
        if (tkt[w] != c_bound[w]) return tkt[w] < c_bound[w];
    }
    return true;
}

__device__ __forceinline__ bool c_b3_combined_le_fast(
    const uint32_t d0[8], const uint32_t d1[8], const uint32_t key[8], uint32_t k_one)
{
    (void)k_one;
    uint32_t cv[8];
    c_b3_combined_block0(d0, d1, cv);
    return c_b3_combined_block1_le(cv, key);
}

__device__ __forceinline__ void c_b3_combined_block0_fma(
    const uint32_t d0[8], const uint32_t d1[8], uint32_t cv[8], uint32_t one)
{
    uint32_t m0=d0[0], m1=d0[1], m2=d0[2], m3=d0[3], m4=d0[4], m5=d0[5], m6=d0[6], m7=d0[7];
    uint32_t m8=d1[0], m9=d1[1], m10=d1[2], m11=d1[3], m12=d1[4], m13=d1[5], m14=d1[6], m15=d1[7];
    uint32_t v0=0x6A09E667u, v1=0xBB67AE85u, v2=0x3C6EF372u, v3=0xA54FF53Au,
             v4=0x510E527Fu, v5=0x9B05688Cu, v6=0x1F83D9ABu, v7=0x5BE0CD19u,
             v8=0x6A09E667u, v9=0xBB67AE85u, v10=0x3C6EF372u, v11=0xA54FF53Au,
             v12=0u, v13=0u, v14=64u, v15=1u;
    #define B3R_CF(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15) \
        c_g3_fma(v0,v4,v8,v12,  a0, a1,  one); c_g3_fma(v1,v5,v9,v13,  a2, a3,  one); \
        c_g3_fma(v2,v6,v10,v14, a4, a5,  one); c_g3_fma(v3,v7,v11,v15, a6, a7,  one); \
        c_g3_fma(v0,v5,v10,v15, a8, a9,  one); c_g3_fma(v1,v6,v11,v12, a10,a11, one); \
        c_g3_fma(v2,v7,v8,v13,  a12,a13, one); c_g3_fma(v3,v4,v9,v14,  a14,a15, one);
    B3R_CF(m0,m1,m2,m3,m4,m5,m6,m7,m8,m9,m10,m11,m12,m13,m14,m15);
    B3R_CF(m2,m6,m3,m10,m7,m0,m4,m13,m1,m11,m12,m5,m9,m14,m15,m8);
    B3R_CF(m3,m4,m10,m12,m13,m2,m7,m14,m6,m5,m9,m0,m11,m15,m8,m1);
    B3R_CF(m10,m7,m12,m9,m14,m3,m13,m15,m4,m0,m11,m2,m5,m8,m1,m6);
    B3R_CF(m12,m13,m9,m11,m15,m10,m14,m8,m7,m2,m5,m3,m0,m1,m6,m4);
    B3R_CF(m9,m14,m11,m5,m8,m12,m15,m1,m13,m3,m0,m10,m2,m6,m4,m7);
    B3R_CF(m11,m15,m5,m0,m1,m9,m8,m6,m14,m10,m2,m12,m3,m4,m7,m13);
    #undef B3R_CF
    cv[0]=v0^v8;  cv[1]=v1^v9;  cv[2]=v2^v10; cv[3]=v3^v11;
    cv[4]=v4^v12; cv[5]=v5^v13; cv[6]=v6^v14; cv[7]=v7^v15;
}

__device__ __forceinline__ bool c_b3_combined_block1_le_fma(const uint32_t cv[8], const uint32_t key[8], uint32_t one) {
    uint32_t v0=cv[0], v1=cv[1], v2=cv[2], v3=cv[3], v4=cv[4], v5=cv[5], v6=cv[6], v7=cv[7];
    uint32_t v8=0x6A09E667u, v9=0xBB67AE85u, v10=0x3C6EF372u, v11=0xA54FF53Au,
             v12=0u, v13=0u, v14=32u, v15=10u;

    uint32_t m0=key[0], m1=key[1], m2=key[2], m3=key[3],
             m4=key[4], m5=key[5], m6=key[6], m7=key[7];

    c_g3_fma(v0,v4,v8,v12, m0,m1, one); c_g3_fma(v1,v5,v9,v13, m2,m3, one);
    c_g3_fma(v2,v6,v10,v14,m4,m5, one); c_g3_fma(v3,v7,v11,v15,m6,m7, one);
    c_g3_z0_fma(v0,v5,v10,v15, one);    c_g3_z0_fma(v1,v6,v11,v12, one);
    c_g3_z0_fma(v2,v7,v8,v13,  one);    c_g3_z0_fma(v3,v4,v9,v14,  one);

    c_g3_fma(v0,v4,v8,v12, m2,m6, one); c_g3_zy_fma(v1,v5,v9,v13, m3, one);
    c_g3_fma(v2,v6,v10,v14,m7,m0, one); c_g3_zy_fma(v3,v7,v11,v15,m4, one);
    c_g3_zy_fma(v0,v5,v10,v15,m1, one); c_g3_zx_fma(v1,v6,v11,v12,m5, one);
    c_g3_z0_fma(v2,v7,v8,v13,     one); c_g3_z0_fma(v3,v4,v9,v14,     one);

    c_g3_fma(v0,v4,v8,v12, m3,m4, one); c_g3_z0_fma(v1,v5,v9,v13,     one);
    c_g3_zx_fma(v2,v6,v10,v14,m2, one); c_g3_zy_fma(v3,v7,v11,v15,m7, one);
    c_g3_fma(v0,v5,v10,v15,m6,m5, one); c_g3_zx_fma(v1,v6,v11,v12,m0, one);
    c_g3_z0_fma(v2,v7,v8,v13,     one); c_g3_zx_fma(v3,v4,v9,v14, m1, one);

    c_g3_zx_fma(v0,v4,v8,v12, m7, one); c_g3_z0_fma(v1,v5,v9,v13,     one);
    c_g3_zx_fma(v2,v6,v10,v14,m3, one); c_g3_z0_fma(v3,v7,v11,v15,    one);
    c_g3_fma(v0,v5,v10,v15,m4,m0, one); c_g3_zx_fma(v1,v6,v11,v12,m2, one);
    c_g3_zy_fma(v2,v7,v8,v13, m5, one); c_g3_fma(v3,v4,v9,v14, m1,m6, one);

    c_g3_z0_fma(v0,v4,v8,v12,     one); c_g3_z0_fma(v1,v5,v9,v13,     one);
    c_g3_z0_fma(v2,v6,v10,v14,    one); c_g3_z0_fma(v3,v7,v11,v15,    one);
    c_g3_fma(v0,v5,v10,v15,m7,m2, one); c_g3_fma(v1,v6,v11,v12,m5,m3, one);
    c_g3_fma(v2,v7,v8,v13, m0,m1, one); c_g3_fma(v3,v4,v9,v14, m6,m4, one);

    c_g3_z0_fma(v0,v4,v8,v12,     one); c_g3_zx_fma(v1,v5,v9,v13, m5, one);
    c_g3_z0_fma(v2,v6,v10,v14,    one); c_g3_zx_fma(v3,v7,v11,v15,m1, one);
    c_g3_zx_fma(v0,v5,v10,v15,m3, one); c_g3_zy_fma(v1,v6,v11,v12,m0, one);
    c_g3_fma(v2,v7,v8,v13, m2,m6, one); c_g3_fma(v3,v4,v9,v14, m4,m7, one);

    c_g3_z0_fma(v0,v4,v8,v12,     one); c_g3_fma(v1,v5,v9,v13, m5,m0, one);
    c_g3_zy_fma(v2,v6,v10,v14,m1, one); c_g3_zx_fma(v3,v7,v11,v15,m6, one);
    c_g3_z0_fma(v0,v5,v10,v15,    one);
    c_g3_fma(v2,v7,v8,v13, m3,m4, one);
    const uint32_t t7 = v7 ^ v15;
    if (t7 > c_bound[7]) return false;
    if (t7 < c_bound[7]) return true;

    c_g3_zy_fma(v1,v6,v11,v12, m2, one);
    c_g3_zy_fma(v3,v4,v9,v14,  m7, one);
    uint32_t tkt[8];
    tkt[0]=v0^v8; tkt[1]=v1^v9; tkt[2]=v2^v10; tkt[3]=v3^v11;
    tkt[4]=v4^v12;tkt[5]=v5^v13;tkt[6]=v6^v14; tkt[7]=t7;
    #pragma unroll
    for (int w = 6; w >= 0; --w) {
        if (tkt[w] != c_bound[w]) return tkt[w] < c_bound[w];
    }
    return true;
}

__device__ __forceinline__ bool c_b3_combined_le_fast_fma(
    const uint32_t d0[8], const uint32_t d1[8], const uint32_t key[8], uint32_t k_one)
{
    uint32_t cv[8];
    c_b3_combined_block0_fma(d0, d1, cv, k_one);
    return c_b3_combined_block1_le_fma(cv, key, k_one);
}

__device__ __forceinline__ void c_b3_combined_block0_s1(
    const uint32_t d0[8], const uint32_t d1[8], uint32_t cv[8], uint32_t one)
{
    uint32_t m0=d0[0], m1=d0[1], m2=d0[2], m3=d0[3], m4=d0[4], m5=d0[5], m6=d0[6], m7=d0[7];
    uint32_t m8=d1[0], m9=d1[1], m10=d1[2], m11=d1[3], m12=d1[4], m13=d1[5], m14=d1[6], m15=d1[7];
    uint32_t v0=0x6A09E667u, v1=0xBB67AE85u, v2=0x3C6EF372u, v3=0xA54FF53Au,
             v4=0x510E527Fu, v5=0x9B05688Cu, v6=0x1F83D9ABu, v7=0x5BE0CD19u,
             v8=0x6A09E667u, v9=0xBB67AE85u, v10=0x3C6EF372u, v11=0xA54FF53Au,
             v12=0u, v13=0u, v14=64u, v15=1u;
    #define B3R_CS1(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15) \
        c_g3_s1_fma(v0,v4,v8,v12,  a0, a1,  one); c_g3_s1_fma(v1,v5,v9,v13,  a2, a3,  one); \
        c_g3_s1_fma(v2,v6,v10,v14, a4, a5,  one); c_g3_s1_fma(v3,v7,v11,v15, a6, a7,  one); \
        c_g3_s1_fma(v0,v5,v10,v15, a8, a9,  one); c_g3_s1_fma(v1,v6,v11,v12, a10,a11, one); \
        c_g3_s1_fma(v2,v7,v8,v13,  a12,a13, one); c_g3_s1_fma(v3,v4,v9,v14,  a14,a15, one);
    B3R_CS1(m0,m1,m2,m3,m4,m5,m6,m7,m8,m9,m10,m11,m12,m13,m14,m15);
    B3R_CS1(m2,m6,m3,m10,m7,m0,m4,m13,m1,m11,m12,m5,m9,m14,m15,m8);
    B3R_CS1(m3,m4,m10,m12,m13,m2,m7,m14,m6,m5,m9,m0,m11,m15,m8,m1);
    B3R_CS1(m10,m7,m12,m9,m14,m3,m13,m15,m4,m0,m11,m2,m5,m8,m1,m6);
    B3R_CS1(m12,m13,m9,m11,m15,m10,m14,m8,m7,m2,m5,m3,m0,m1,m6,m4);
    B3R_CS1(m9,m14,m11,m5,m8,m12,m15,m1,m13,m3,m0,m10,m2,m6,m4,m7);
    B3R_CS1(m11,m15,m5,m0,m1,m9,m8,m6,m14,m10,m2,m12,m3,m4,m7,m13);
    #undef B3R_CS1
    cv[0]=v0^v8;  cv[1]=v1^v9;  cv[2]=v2^v10; cv[3]=v3^v11;
    cv[4]=v4^v12; cv[5]=v5^v13; cv[6]=v6^v14; cv[7]=v7^v15;
}

__device__ __forceinline__ bool c_b3_combined_block1_le_s1(const uint32_t cv[8], const uint32_t key[8], uint32_t one) {
    uint32_t v0=cv[0], v1=cv[1], v2=cv[2], v3=cv[3], v4=cv[4], v5=cv[5], v6=cv[6], v7=cv[7];
    uint32_t v8=0x6A09E667u, v9=0xBB67AE85u, v10=0x3C6EF372u, v11=0xA54FF53Au,
             v12=0u, v13=0u, v14=32u, v15=10u;

    uint32_t m0=key[0], m1=key[1], m2=key[2], m3=key[3],
             m4=key[4], m5=key[5], m6=key[6], m7=key[7];

    c_g3_s1_fma(v0,v4,v8,v12, m0,m1, one); c_g3_s1_fma(v1,v5,v9,v13, m2,m3, one);
    c_g3_s1_fma(v2,v6,v10,v14,m4,m5, one); c_g3_s1_fma(v3,v7,v11,v15,m6,m7, one);
    c_g3_z0_s1_fma(v0,v5,v10,v15, one);    c_g3_z0_s1_fma(v1,v6,v11,v12, one);
    c_g3_z0_s1_fma(v2,v7,v8,v13,  one);    c_g3_z0_s1_fma(v3,v4,v9,v14,  one);

    c_g3_s1_fma(v0,v4,v8,v12, m2,m6, one); c_g3_zy_s1_fma(v1,v5,v9,v13, m3, one);
    c_g3_s1_fma(v2,v6,v10,v14,m7,m0, one); c_g3_zy_s1_fma(v3,v7,v11,v15,m4, one);
    c_g3_zy_s1_fma(v0,v5,v10,v15,m1, one); c_g3_zx_s1_fma(v1,v6,v11,v12,m5, one);
    c_g3_z0_s1_fma(v2,v7,v8,v13,     one); c_g3_z0_s1_fma(v3,v4,v9,v14,     one);

    c_g3_s1_fma(v0,v4,v8,v12, m3,m4, one); c_g3_z0_s1_fma(v1,v5,v9,v13,     one);
    c_g3_zx_s1_fma(v2,v6,v10,v14,m2, one); c_g3_zy_s1_fma(v3,v7,v11,v15,m7, one);
    c_g3_s1_fma(v0,v5,v10,v15,m6,m5, one); c_g3_zx_s1_fma(v1,v6,v11,v12,m0, one);
    c_g3_z0_s1_fma(v2,v7,v8,v13,     one); c_g3_zx_s1_fma(v3,v4,v9,v14, m1, one);

    c_g3_zx_s1_fma(v0,v4,v8,v12, m7, one); c_g3_z0_s1_fma(v1,v5,v9,v13,     one);
    c_g3_zx_s1_fma(v2,v6,v10,v14,m3, one); c_g3_z0_s1_fma(v3,v7,v11,v15,    one);
    c_g3_s1_fma(v0,v5,v10,v15,m4,m0, one); c_g3_zx_s1_fma(v1,v6,v11,v12,m2, one);
    c_g3_zy_s1_fma(v2,v7,v8,v13, m5, one); c_g3_s1_fma(v3,v4,v9,v14, m1,m6, one);

    c_g3_z0_s1_fma(v0,v4,v8,v12,     one); c_g3_z0_s1_fma(v1,v5,v9,v13,     one);
    c_g3_z0_s1_fma(v2,v6,v10,v14,    one); c_g3_z0_s1_fma(v3,v7,v11,v15,    one);
    c_g3_s1_fma(v0,v5,v10,v15,m7,m2, one); c_g3_s1_fma(v1,v6,v11,v12,m5,m3, one);
    c_g3_s1_fma(v2,v7,v8,v13, m0,m1, one); c_g3_s1_fma(v3,v4,v9,v14, m6,m4, one);

    c_g3_z0_s1_fma(v0,v4,v8,v12,     one); c_g3_zx_s1_fma(v1,v5,v9,v13, m5, one);
    c_g3_z0_s1_fma(v2,v6,v10,v14,    one); c_g3_zx_s1_fma(v3,v7,v11,v15,m1, one);
    c_g3_zx_s1_fma(v0,v5,v10,v15,m3, one); c_g3_zy_s1_fma(v1,v6,v11,v12,m0, one);
    c_g3_s1_fma(v2,v7,v8,v13, m2,m6, one); c_g3_s1_fma(v3,v4,v9,v14, m4,m7, one);

    c_g3_z0_s1_fma(v0,v4,v8,v12,     one); c_g3_s1_fma(v1,v5,v9,v13, m5,m0, one);
    c_g3_zy_s1_fma(v2,v6,v10,v14,m1, one); c_g3_zx_s1_fma(v3,v7,v11,v15,m6, one);
    c_g3_z0_s1_fma(v0,v5,v10,v15,    one);
    c_g3_s1_fma(v2,v7,v8,v13, m3,m4, one);
    const uint32_t t7 = v7 ^ v15;
    if (t7 > c_bound[7]) return false;
    if (t7 < c_bound[7]) return true;

    c_g3_zy_s1_fma(v1,v6,v11,v12, m2, one);
    c_g3_zy_s1_fma(v3,v4,v9,v14,  m7, one);
    uint32_t tkt[8];
    tkt[0]=v0^v8; tkt[1]=v1^v9; tkt[2]=v2^v10; tkt[3]=v3^v11;
    tkt[4]=v4^v12;tkt[5]=v5^v13;tkt[6]=v6^v14; tkt[7]=t7;
    #pragma unroll
    for (int w = 6; w >= 0; --w) {
        if (tkt[w] != c_bound[w]) return tkt[w] < c_bound[w];
    }
    return true;
}

__device__ __forceinline__ bool c_b3_combined_le_fast_s1(
    const uint32_t d0[8], const uint32_t d1[8], const uint32_t key[8], uint32_t k_one)
{
    uint32_t cv[8];
    c_b3_combined_block0_s1(d0, d1, cv, k_one);
    return c_b3_combined_block1_le_s1(cv, key, k_one);
}

__device__ __forceinline__ void c_b3_combined_block0_s1_rolled(
    const uint32_t d0[8], const uint32_t d1[8], uint32_t cv[8], uint32_t one)
{
    uint32_t m0=d0[0], m1=d0[1], m2=d0[2], m3=d0[3], m4=d0[4], m5=d0[5], m6=d0[6], m7=d0[7];
    uint32_t m8=d1[0], m9=d1[1], m10=d1[2], m11=d1[3], m12=d1[4], m13=d1[5], m14=d1[6], m15=d1[7];
    uint32_t v0=0x6A09E667u, v1=0xBB67AE85u, v2=0x3C6EF372u, v3=0xA54FF53Au,
             v4=0x510E527Fu, v5=0x9B05688Cu, v6=0x1F83D9ABu, v7=0x5BE0CD19u,
             v8=0x6A09E667u, v9=0xBB67AE85u, v10=0x3C6EF372u, v11=0xA54FF53Au,
             v12=0u, v13=0u, v14=64u, v15=1u;
    #pragma unroll 1
    for (int r = 0; r < 7; ++r) {
        c_g3_s1_fma(v0,v4,v8,v12,  m0,  m1,  one); c_g3_s1_fma(v1,v5,v9,v13,  m2,  m3,  one);
        c_g3_s1_fma(v2,v6,v10,v14, m4,  m5,  one); c_g3_s1_fma(v3,v7,v11,v15, m6,  m7,  one);
        c_g3_s1_fma(v0,v5,v10,v15, m8,  m9,  one); c_g3_s1_fma(v1,v6,v11,v12, m10, m11, one);
        c_g3_s1_fma(v2,v7,v8,v13,  m12, m13, one); c_g3_s1_fma(v3,v4,v9,v14,  m14, m15, one);
        if (r != 6) {
            uint32_t tmp;
            tmp=m0; m0=m2; m2=m3; m3=m10; m10=m12; m12=m9; m9=m11; m11=m5; m5=tmp;
            tmp=m1; m1=m6; m6=m4; m4=m7; m7=m13; m13=m14; m14=m15; m15=m8; m8=tmp;
        }
    }
    cv[0]=v0^v8;  cv[1]=v1^v9;  cv[2]=v2^v10; cv[3]=v3^v11;
    cv[4]=v4^v12; cv[5]=v5^v13; cv[6]=v6^v14; cv[7]=v7^v15;
}

__device__ __forceinline__ bool c_b3_combined_le_fast_s1_rolled(
    const uint32_t d0[8], const uint32_t d1[8], const uint32_t key[8], uint32_t k_one)
{
    uint32_t cv[8];
    c_b3_combined_block0_s1_rolled(d0, d1, cv, k_one);
    return c_b3_combined_block1_le_s1(cv, key, k_one);
}

// 64-byte Single-Slot Ticket (Pre-30420): BLAKE3(d[0..7] || key[0..7]) <= c_bound
__device__ __forceinline__ bool c_b3_single_le_fast(const uint32_t d[8], const uint32_t key[8]) {
    uint32_t m0=d[0], m1=d[1], m2=d[2], m3=d[3], m4=d[4], m5=d[5], m6=d[6], m7=d[7];
    uint32_t m8=key[0], m9=key[1], m10=key[2], m11=key[3], m12=key[4], m13=key[5], m14=key[6], m15=key[7];
    uint32_t v0=0x6A09E667u, v1=0xBB67AE85u, v2=0x3C6EF372u, v3=0xA54FF53Au,
             v4=0x510E527Fu, v5=0x9B05688Cu, v6=0x1F83D9ABu, v7=0x5BE0CD19u,
             v8=0x6A09E667u, v9=0xBB67AE85u, v10=0x3C6EF372u, v11=0xA54FF53Au,
             v12=0u, v13=0u, v14=64u, v15=11u;
    #define B3R_S(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15) \
        c_g3(v0,v4,v8,v12,  a0, a1);  c_g3(v1,v5,v9,v13,  a2, a3); \
        c_g3(v2,v6,v10,v14, a4, a5);  c_g3(v3,v7,v11,v15, a6, a7); \
        c_g3(v0,v5,v10,v15, a8, a9);  c_g3(v1,v6,v11,v12, a10,a11); \
        c_g3(v2,v7,v8,v13,  a12,a13); c_g3(v3,v4,v9,v14,  a14,a15);
    B3R_S(m0,m1,m2,m3,m4,m5,m6,m7,m8,m9,m10,m11,m12,m13,m14,m15);
    B3R_S(m2,m6,m3,m10,m7,m0,m4,m13,m1,m11,m12,m5,m9,m14,m15,m8);
    B3R_S(m3,m4,m10,m12,m13,m2,m7,m14,m6,m5,m9,m0,m11,m15,m8,m1);
    B3R_S(m10,m7,m12,m9,m14,m3,m13,m15,m4,m0,m11,m2,m5,m8,m1,m6);
    B3R_S(m12,m13,m9,m11,m15,m10,m14,m8,m7,m2,m5,m3,m0,m1,m6,m4);
    B3R_S(m9,m14,m11,m5,m8,m12,m15,m1,m13,m3,m0,m10,m2,m6,m4,m7);
    #undef B3R_S

    c_g3(v0,v4,v8,v12,  m11, m15);
    c_g3(v1,v5,v9,v13,  m5,  m0);
    c_g3(v2,v6,v10,v14, m1,  m9);
    c_g3(v3,v7,v11,v15, m8,  m6);
    c_g3(v0,v5,v10,v15, m14, m10);
    c_g3(v2,v7,v8,v13,  m3,  m4);
    const uint32_t t7 = v7 ^ v15;
    if (t7 > c_bound[7]) return false;
    if (t7 < c_bound[7]) return true;

    c_g3(v1,v6,v11,v12, m2,  m12);
    c_g3(v3,v4,v9,v14,  m7,  m13);
    uint32_t tkt[8];
    tkt[0]=v0^v8; tkt[1]=v1^v9; tkt[2]=v2^v10; tkt[3]=v3^v11;
    tkt[4]=v4^v12;tkt[5]=v5^v13;tkt[6]=v6^v14; tkt[7]=t7;
    #pragma unroll
    for (int w = 6; w >= 0; --w) {
        if (tkt[w] != c_bound[w]) return tkt[w] < c_bound[w];
    }
    return true;
}

template <uint32_t CTR>
__device__ __forceinline__ void c_chacha8_block(const uint32_t k[8], uint32_t out[16]) {
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=CTR, x13=0u, x14=0u, x15=0u;
    #define CQR_C(a,b,c,d) \
        a+=b; d=c_rotr16(d^a); c+=d; b=c_rotl12(b^c); \
        a+=b; d=c_rotl8(d^a);  c+=d; b=c_rotl7(b^c);
    #define CQR_CZ(a,b,c,d) \
        a+=b; d=c_rotr16(a);   c+=d; b=c_rotl12(b^c); \
        a+=b; d=c_rotl8(d^a);  c+=d; b=c_rotl7(b^c);
    if constexpr (CTR == 0u) { CQR_CZ(x0,x4,x8,x12); } else { CQR_C(x0,x4,x8,x12); }
    CQR_CZ(x1,x5,x9,x13); CQR_CZ(x2,x6,x10,x14); CQR_CZ(x3,x7,x11,x15);
    CQR_C(x0,x5,x10,x15); CQR_C(x1,x6,x11,x12);  CQR_C(x2,x7,x8,x13); CQR_C(x3,x4,x9,x14);
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        CQR_C(x0,x4,x8,x12);  CQR_C(x1,x5,x9,x13);  CQR_C(x2,x6,x10,x14); CQR_C(x3,x7,x11,x15);
        CQR_C(x0,x5,x10,x15); CQR_C(x1,x6,x11,x12); CQR_C(x2,x7,x8,x13);  CQR_C(x3,x4,x9,x14);
    }
    #undef CQR_C
    #undef CQR_CZ
    out[0]=x0+0x61707865u; out[1]=x1+0x3320646eu; out[2]=x2+0x79622d32u; out[3]=x3+0x6b206574u;
    out[4]=x4+k[0]; out[5]=x5+k[1]; out[6]=x6+k[2]; out[7]=x7+k[3];
    out[8]=x8+k[4]; out[9]=x9+k[5]; out[10]=x10+k[6]; out[11]=x11+k[7];
    out[12]=x12+CTR; out[13]=x13; out[14]=x14; out[15]=x15;
}

__device__ __forceinline__ void c_record_hit(uint32_t nonce, uint32_t *hits, uint32_t max_hits) {
    uint32_t p = atomicAdd(hits, 1u);
    if (p < max_hits) hits[1u + p] = nonce;
}

__device__ __forceinline__ int32_t c_clipi(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}
__device__ __forceinline__ int32_t c_rshift(int32_t x, int n) {
    return (n == 0) ? x : ((x + ((int32_t)1 << (n - 1))) >> n);
}

// Verified PTX 12.9 cache-bypassing global loads for large (~458 MB) d_pair0 random 32B reads:
// - sm_100+ (Blackwell sm_120):
//     * 32B single-thread LUT: SINGLE 256-bit ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32!
//     * 4B warp-coalesced:     createpolicy.fractional.L2::evict_first + ld.global.nc.L1::no_allocate.L2::cache_hint.b32
// - sm_80..89 (Ampere/Ada): createpolicy.fractional.L2::evict_first + ld.global.nc.L1::no_allocate.L2::cache_hint
// - sm_75 (Turing 4-5.5 MB L2): __ldcs -> LDG.E.EF.SYS / LDG.E.128.EF.SYS (evict-first in L1+L2!)
__device__ __forceinline__ uint64_t c_evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint32_t c_ld_pair0_u32(const uint32_t *p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldcs(p);
#endif
}

__device__ __forceinline__ void c_ld_pair0_32B(const uint32_t *p, uint64_t pol, uint32_t out[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    (void)pol;
    asm("ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]),
          "=r"(out[4]), "=r"(out[5]), "=r"(out[6]), "=r"(out[7])
        : "l"(p));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v0, v1;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v0.x), "=r"(v0.y), "=r"(v0.z), "=r"(v0.w) : "l"(p), "l"(pol));
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v1.x), "=r"(v1.y), "=r"(v1.z), "=r"(v1.w) : "l"(p + 4), "l"(pol));
    out[0]=v0.x; out[1]=v0.y; out[2]=v0.z; out[3]=v0.w;
    out[4]=v1.x; out[5]=v1.y; out[6]=v1.z; out[7]=v1.w;
#else
    (void)pol;
    const uint4 *pp = reinterpret_cast<const uint4*>(p);
    const uint4 v0 = __ldcs(&pp[0]), v1 = __ldcs(&pp[1]);
    out[0]=v0.x; out[1]=v0.y; out[2]=v0.z; out[3]=v0.w;
    out[4]=v1.x; out[5]=v1.y; out[6]=v1.z; out[7]=v1.w;
#endif
}

// Slot-1 d_pair1 & Slot-0 d_cl6g loads:
// - On sm_80+ (32-48 MB L2): __ldg keeps hot tables cached in L2.
// - On sm_75 (4-5.5 MB L2): __ldcs (evict-first) prevents 15-28 MB tables from evicting
//   the ~3.5 MB ultra-hot set (d_single, d_d5m, d_l5d, d_aid, d_cl6m, d_l5in).
__device__ __forceinline__ void c_ld_pair0_32B_p5(const uint32_t *p, uint32_t out[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm("ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]),
          "=r"(out[4]), "=r"(out[5]), "=r"(out[6]), "=r"(out[7])
        : "l"(p));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint64_t pol = c_evict_first_policy();
    uint4 v0, v1;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v0.x), "=r"(v0.y), "=r"(v0.z), "=r"(v0.w) : "l"(p), "l"(pol));
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v1.x), "=r"(v1.y), "=r"(v1.z), "=r"(v1.w) : "l"(p + 4), "l"(pol));
    out[0]=v0.x; out[1]=v0.y; out[2]=v0.z; out[3]=v0.w;
    out[4]=v1.x; out[5]=v1.y; out[6]=v1.z; out[7]=v1.w;
#else
    const uint4 *pp = reinterpret_cast<const uint4*>(p);
    const uint4 v0 = __ldcs(&pp[0]), v1 = __ldcs(&pp[1]);
    out[0]=v0.x; out[1]=v0.y; out[2]=v0.z; out[3]=v0.w;
    out[4]=v1.x; out[5]=v1.y; out[6]=v1.z; out[7]=v1.w;
#endif
}

template <bool SMALL_L2 = false>
__device__ __forceinline__ uint4 c_ld_pair1_v4(const uint4 *p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    return __ldcs(p);
#else
    if constexpr (SMALL_L2) {
        const uint64_t pol = c_evict_first_policy();
        uint4 v;
        asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
        return v;
    } else {
        return __ldg(p);
    }
#endif
}

__device__ __host__ __forceinline__ uint32_t c_l5in_p4_off(uint32_t g, uint32_t lane) {
    return (g < 4u) ? (lane * 4u + g) : (128u + lane * 2u + (g - 4u));
}

__device__ __host__ __forceinline__ uint32_t c_l5in_p8_off(uint32_t g3, uint32_t lane) {
    return (g3 < 2u) ? (lane * 2u + g3) : (64u + lane);
}

__device__ __forceinline__ uint32_t c_osum_popc(uint32_t m) {
    return (uint32_t)__popc(m & 0xAAAAAAAAu)
         + 2u  * (uint32_t)__popc(m & 0xCCCCCCCCu)
         + 4u  * (uint32_t)__popc(m & 0xF0F0F0F0u)
         + 8u  * (uint32_t)__popc(m & 0xFF00FF00u)
         + 16u * (uint32_t)__popc(m & 0xFFFF0000u);
}

// Split-int8 Conv+L6 loader + 4-bit in4 unpacker (100% bit-exact!):
// - d_cl6g_i8 stores int8_t in [-127, 127], or sentinel -128 (0x80) -> cold int16 fallback!
// - 99.979% of mainnet Conv+L6 entries fit in [-127, 127], cutting Conv+L6 traffic 2x!
// Keep 7.35 MiB d_cl6g_i8 cached via __ldg across ALL arches (evict-first __ldcs is for 458 MiB d_pair0 only!).
__device__ __forceinline__ int8_t c_ld_cl6g_i8(const int8_t *p) {
    return __ldg(p);
}

__device__ __forceinline__ uint32_t c_ld_cl6g_u32(const uint32_t *p) {
    return __ldg(p);
}

__device__ __forceinline__ int32_t c_ld_cl6g_split(
    const int8_t *__restrict__ d_i8,
    const int16_t *__restrict__ d_i16_fb,
    size_t off)
{
    const int32_t v = (int32_t)c_ld_cl6g_i8(&d_i8[off]);
    return (v != -128) ? v : (int32_t)__ldg(&d_i16_fb[off]);
}

// SWAR exact test: returns non-zero iff ANY of the 4 bytes in `w` equals 0x80 (-128 sentinel)
__device__ __forceinline__ uint32_t c_has_sentinel_i8x4(uint32_t w) {
    const uint32_t x = w ^ 0x80808080u;
    return (x - 0x01010101u) & ~x & 0x80808080u;
}

// Fast 4x4 int8 byte transpose + 4x __dp4a(..., 0x01010101, 0) exact 4-sample sum (12 ops vs 28!)
__device__ __forceinline__ void c_sum4_i8x4(
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
    int32_t &s0, int32_t &s1, int32_t &s2, int32_t &s3)
{
    const uint32_t t01_lo = __byte_perm(p0, p1, 0x5140u);
    const uint32_t t01_hi = __byte_perm(p0, p1, 0x7362u);
    const uint32_t t23_lo = __byte_perm(p2, p3, 0x5140u);
    const uint32_t t23_hi = __byte_perm(p2, p3, 0x7362u);
    const int32_t  q0 = (int32_t)__byte_perm(t01_lo, t23_lo, 0x5410u);
    const int32_t  q1 = (int32_t)__byte_perm(t01_lo, t23_lo, 0x7632u);
    const int32_t  q2 = (int32_t)__byte_perm(t01_hi, t23_hi, 0x5410u);
    const int32_t  q3 = (int32_t)__byte_perm(t01_hi, t23_hi, 0x7632u);
    s0 = __dp4a(q0, 0x01010101, 0);
    s1 = __dp4a(q1, 0x01010101, 0);
    s2 = __dp4a(q2, 0x01010101, 0);
    s3 = __dp4a(q3, 0x01010101, 0);
}

// Streaming read-once/write-once candidate queue ops (16B uint4 -> LDG.E.EF.128 / STG.E.EF.128, zero L2 pollution!)
__device__ __forceinline__ CandJob c_ld_candjob(const CandJob *p) {
    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(p));
    CandJob j;
    j.nonce = v.x; j.a0_01 = v.y; j.a0_23 = v.z; j.a1_k = v.w;
    return j;
}
__device__ __forceinline__ void c_st_candjob(CandJob *p, const CandJob &j) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(j.nonce), "r"(j.a0_01), "r"(j.a0_23), "r"(j.a1_k) : "memory");
}

// Exact Order-2 Inclusion-Exclusion triple correction (Layer 5: |sum| <= 192 < 256, zero clip, -K hoisted!)
__device__ __forceinline__ uint32_t c_corr3_noclip_noK(int32_t ga, int32_t gb, int32_t gc, uint32_t K) {
    const int32_t  gab = ga + gb;
    const uint32_t xa  = (uint32_t)ga ^ K;
    const uint32_t xb  = (uint32_t)gb ^ K;
    const uint32_t xc  = (uint32_t)gc ^ K;
    const uint32_t xab = (uint32_t)gab ^ K;
    const uint32_t xac = (uint32_t)(ga + gc) ^ K;
    const uint32_t xbc = (uint32_t)(gb + gc) ^ K;
    const uint32_t x3  = (uint32_t)(gab + gc) ^ K;
    return (x3 + xa + xb + xc) - (xab + xac + xbc);
}

// Exact Order-2 Inclusion-Exclusion triple correction (Conv+L6: with clip256 on all 7 terms)
__device__ __forceinline__ uint32_t c_corr3_clip(int32_t ga, int32_t gb, int32_t gc, uint32_t K) {
    const int32_t  gab = ga + gb;
    const uint32_t xa  = (uint32_t)neb_clip256(ga) ^ K;
    const uint32_t xb  = (uint32_t)neb_clip256(gb) ^ K;
    const uint32_t xc  = (uint32_t)neb_clip256(gc) ^ K;
    const uint32_t xab = (uint32_t)neb_clip256(gab) ^ K;
    const uint32_t xac = (uint32_t)neb_clip256(ga + gc) ^ K;
    const uint32_t xbc = (uint32_t)neb_clip256(gb + gc) ^ K;
    const uint32_t x3  = (uint32_t)neb_clip256(gab + gc) ^ K;
    return (x3 + xa + xb + xc) - (xab + xac + xbc + K);
}

// Exact index for 0 <= a < b < c (triangular-in-c ascending order: C(c,3) + C(b,2) + a)
// Zero constant-memory lookups (zero LDC hazard on sm_75!), valid for all c <= 8191.
__device__ __host__ __forceinline__ uint64_t neb_triple_idx(uint32_t a, uint32_t b, uint32_t c) {
    const uint64_t cb = (uint64_t)((b * (b - 1u)) >> 1) + (uint64_t)a;
    const uint64_t t3 = (uint64_t)((c * (c - 1u)) >> 1) * (uint64_t)(c - 2u);
#ifdef __CUDA_ARCH__
    return (__umul64hi(t3, 0xAAAAAAAAAAAAAAABull) >> 1) + cb;
#else
    return (t3 / 3ull) + cb;
#endif
}

static inline size_t comb_triple_entries(uint32_t R1) {
    if (R1 < 3u) return 0ull;
    const uint64_t t3 = (uint64_t)((R1 * (R1 - 1u)) >> 1) * (uint64_t)(R1 - 2u);
    return (size_t)(t3 / 3ull);
}

__device__ __forceinline__ void c_st_triple_v4(uint4 *p, const uint4 &v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// ============================================================================
// GPU-Direct KEP1 Per-Sample Gradient Builder (1 block / sample)
// Bit-exact with pow/ref/nebhash2.c neb2_sample_grad!
// ============================================================================
__global__ void __launch_bounds__(256) k_sample_grad_kep1_slot(
    uint32_t N,
    uint32_t max_M,
    const uint8_t *__restrict__ d_vals, // N * 784
    const uint8_t *__restrict__ d_labs, // N
    const int8_t  *__restrict__ d_w,    // 26000
    uint32_t      *__restrict__ d_active_cnt,
    uint32_t      *__restrict__ d_act_bits,
    uint8_t       *__restrict__ d_act_bytes,
    uint16_t      *__restrict__ d_aid,
    uint32_t      *__restrict__ d_single,
    uint32_t      *__restrict__ d_d5m,
    uint32_t      *__restrict__ d_cl6_meta, // low 12b: ovf12; bits 16..23: min(max_abs, 255)
    int8_t        *__restrict__ d_l5d,
    uint32_t      *__restrict__ d_l5in_p4, // 192 u32s/sample (int8x4, direct for sm_80+)
    uint32_t      *__restrict__ d_l5in_p8, // 96 u32s/sample (biased unsigned 4-bit: s_in4 + 8 in [0..15] for sm_75!)
    uint32_t      *__restrict__ d_cl6m,
    int8_t        *__restrict__ d_cl6g_i8, // Split-int8 (sentinel -128 -> d_cl6g fallback)
    int16_t       *__restrict__ d_cl6g,    // Cold exact int16 fallback (stride CL6_STRIDE=1440)
    uint32_t      *__restrict__ d_slot_stats, // [0]=sum_popc_d5m, [1]=sum_ovf12_nz
    uint32_t      *__restrict__ d_cl6_wmeta)  // per-wave {ovf3 | mw0<<8 | mw1<<16 | mw2<<24}
{
    const uint32_t sid = blockIdx.x;
    if (sid >= N) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ int8_t   s_x[784];
    __shared__ int8_t   s_a0[4664];
    __shared__ uint32_t s_ok0[146];
    __shared__ int8_t   s_out0[1160];
    __shared__ int16_t  s_arg0[1160];

    __shared__ int8_t   s_a1[2320];
    __shared__ uint32_t s_ok1[73];
    __shared__ int8_t   s_in4[768];
    __shared__ int16_t  s_arg1[576];

    __shared__ int8_t   s_a2[1608];
    __shared__ uint32_t s_ok2[51];
    __shared__ int8_t   s_out2[400];
    __shared__ int16_t  s_arg2[400];

    __shared__ int8_t   s_a3[800];
    __shared__ uint32_t s_ok3[25];
    __shared__ int16_t  s_arg3[192];

    __shared__ int8_t   s_out4[32];
    __shared__ uint32_t s_ok4;
    __shared__ int8_t   s_out5[2];

    __shared__ int8_t   s_d4[32];
    __shared__ int8_t   s_e1[576];
    __shared__ int8_t   s_e3[192];
    __shared__ int8_t   s_e2[400];
    __shared__ int8_t   s_e0[1160];
    __shared__ int8_t   s_d_cur[4664];
    __shared__ int16_t  s_cl6g[CL6_STRIDE];
    __shared__ uint32_t s_D[8];
    __shared__ uint32_t s_aid;
    __shared__ uint32_t s_cl6_ovf;
    __shared__ uint32_t s_cl6_max;
    __shared__ uint32_t s_cl6_wovf;
    __shared__ uint32_t s_cl6_wmax[3];

    const uint8_t *xp = d_vals + (size_t)sid * 784u;
    for (uint32_t i = tid; i < 784u; i += 256u) s_x[i] = (int8_t)xp[i];
    for (uint32_t i = tid; i < 146u; i += 256u) s_ok0[i] = 0u;
    for (uint32_t i = tid; i < 73u;  i += 256u) s_ok1[i] = 0u;
    for (uint32_t i = tid; i < 51u;  i += 256u) s_ok2[i] = 0u;
    for (uint32_t i = tid; i < 25u;  i += 256u) s_ok3[i] = 0u;
    if (tid == 0) s_ok4 = 0u;
    __syncthreads();

    // Forward L0 & L2
    for (uint32_t g = tid; g < 4664u; g += 256u) {
        const int o = (int)(g / 583u);
        const int p = (int)(g - (uint32_t)o * 583u);
        int32_t z = 0;
        const int8_t *w = d_w + o * 5;
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            const int q = p + t - 2;
            if (q >= 0 && q < 583) z += (int32_t)w[t] * (int32_t)s_x[q];
        }
        const int32_t y = c_rshift(z, 2);
        s_a0[g] = (int8_t)c_clipi(y, -8, 7);
        if (y >= -8 && y <= 7) atomicOr(&s_ok0[g >> 5], 1u << (g & 31u));
    }
    for (uint32_t g = tid; g < 1608u; g += 256u) {
        const int o = (int)(g / 201u);
        const int p = (int)(g - (uint32_t)o * 201u);
        int32_t z = 0;
        const int8_t *w = d_w + 680 + o * 5;
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            const int q = p + t - 2;
            if (q >= 0 && q < 201) z += (int32_t)w[t] * (int32_t)s_x[583 + q];
        }
        const int32_t y = c_rshift(z, 3);
        s_a2[g] = (int8_t)c_clipi(y, -8, 7);
        if (y >= -8 && y <= 7) atomicOr(&s_ok2[g >> 5], 1u << (g & 31u));
    }
    __syncthreads();

    // Pool L0 & L2
    for (uint32_t jo = tid; jo < 1160u; jo += 256u) {
        const int o = (int)(jo / 145u);
        const int j = (int)(jo - (uint32_t)o * 145u);
        int best = o * 583 + j * 4;
        int8_t bv = s_a0[best];
        #pragma unroll
        for (int t = 1; t < 4; ++t) {
            const int idx = o * 583 + j * 4 + t;
            const int8_t v = s_a0[idx];
            if (v > bv) { bv = v; best = idx; }
        }
        s_out0[jo] = bv;
        s_arg0[jo] = (int16_t)best;
    }
    for (uint32_t jo = tid; jo < 400u; jo += 256u) {
        const int o = (int)(jo / 50u);
        const int j = (int)(jo - (uint32_t)o * 50u);
        int best = o * 201 + j * 4;
        int8_t bv = s_a2[best];
        #pragma unroll
        for (int t = 1; t < 4; ++t) {
            const int idx = o * 201 + j * 4 + t;
            const int8_t v = s_a2[idx];
            if (v > bv) { bv = v; best = idx; }
        }
        s_out2[jo] = bv;
        s_arg2[jo] = (int16_t)best;
    }
    __syncthreads();

    // Forward L1 & L3
    for (uint32_t g = tid; g < 2320u; g += 256u) {
        const int o = (int)(g / 145u);
        const int p = (int)(g - (uint32_t)o * 145u);
        int32_t z = 0;
        for (int c = 0; c < 8; ++c) {
            const int8_t *w = d_w + 40 + (o * 8 + c) * 5;
            const int8_t *row = s_out0 + c * 145;
            #pragma unroll
            for (int t = 0; t < 5; ++t) {
                const int q = p + t - 2;
                if (q >= 0 && q < 145) z += (int32_t)w[t] * (int32_t)row[q];
            }
        }
        const int32_t y = c_rshift(z, 4);
        s_a1[g] = (int8_t)c_clipi(y, -8, 7);
        if (y >= -8 && y <= 7) atomicOr(&s_ok1[g >> 5], 1u << (g & 31u));
    }
    for (uint32_t g = tid; g < 800u; g += 256u) {
        const int o = (int)(g / 50u);
        const int p = (int)(g - (uint32_t)o * 50u);
        int32_t z = 0;
        for (int c = 0; c < 8; ++c) {
            const int8_t *w = d_w + 720 + (o * 8 + c) * 5;
            const int8_t *row = s_out2 + c * 50;
            #pragma unroll
            for (int t = 0; t < 5; ++t) {
                const int q = p + t - 2;
                if (q >= 0 && q < 50) z += (int32_t)w[t] * (int32_t)row[q];
            }
        }
        const int32_t y = c_rshift(z, 4);
        s_a3[g] = (int8_t)c_clipi(y, -8, 7);
        if (y >= -8 && y <= 7) atomicOr(&s_ok3[g >> 5], 1u << (g & 31u));
    }
    __syncthreads();

    // Pool L1 & L3 -> s_in4[768]
    for (uint32_t jo = tid; jo < 576u; jo += 256u) {
        const int o = (int)(jo / 36u);
        const int j = (int)(jo - (uint32_t)o * 36u);
        int best = o * 145 + j * 4;
        int8_t bv = s_a1[best];
        #pragma unroll
        for (int t = 1; t < 4; ++t) {
            const int idx = o * 145 + j * 4 + t;
            const int8_t v = s_a1[idx];
            if (v > bv) { bv = v; best = idx; }
        }
        s_in4[jo] = bv;
        s_arg1[jo] = (int16_t)best;
    }
    for (uint32_t jo = tid; jo < 192u; jo += 256u) {
        const int o = (int)(jo / 12u);
        const int j = (int)(jo - (uint32_t)o * 12u);
        int best = o * 50 + j * 4;
        int8_t bv = s_a3[best];
        #pragma unroll
        for (int t = 1; t < 4; ++t) {
            const int idx = o * 50 + j * 4 + t;
            const int8_t v = s_a3[idx];
            if (v > bv) { bv = v; best = idx; }
        }
        s_in4[576u + jo] = bv;
        s_arg3[jo] = (int16_t)best;
    }
    __syncthreads();

    // Forward L4 (768 -> 32, s=5)
    for (int o = (int)warp; o < 32; o += 8) {
        int32_t z = 0;
        const int8_t *w = d_w + 1360 + o * 768;
        for (int j = (int)lane; j < 768; j += 32) z += (int32_t)w[j] * (int32_t)s_in4[j];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) z += __shfl_xor_sync(0xFFFFFFFFu, z, off);
        if (lane == 0u) {
            const int32_t y = c_rshift(z, 5);
            s_out4[o] = (int8_t)c_clipi(y, -8, 7);
            if (y >= -8 && y <= 7) atomicOr(&s_ok4, 1u << o);
        }
    }
    __syncthreads();

    // Forward L5 (32 -> 2, s=4)
    if (warp < 2u) {
        const int o = (int)warp;
        int32_t z = (int32_t)d_w[25936 + o * 32 + lane] * (int32_t)s_out4[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) z += __shfl_xor_sync(0xFFFFFFFFu, z, off);
        if (lane == 0u) {
            const int32_t y = c_rshift(z, 4);
            s_out5[o] = (int8_t)c_clipi(y, -8, 7);
        }
    }
    __syncthreads();

    const int label = (int)d_labs[sid];
    const int32_t e5_0 = c_clipi((int32_t)s_out5[0] - ((label == 0) ? 7 : -8), -8, 7);
    const int32_t e5_1 = c_clipi((int32_t)s_out5[1] - ((label == 1) ? 7 : -8), -8, 7);
    if (e5_0 == 0 && e5_1 == 0) return;

    // Backward L5
    if (tid < 32u) {
        const int j = (int)tid;
        const int8_t in_j = s_out4[j];
        s_cl6g[1360 + j]      = (int16_t)(e5_0 * (int32_t)in_j);
        s_cl6g[1360 + 32 + j] = (int16_t)(e5_1 * (int32_t)in_j);
        const int32_t mm = e5_0 * (int32_t)d_w[25936 + j] + e5_1 * (int32_t)d_w[25936 + 32 + j];
        const int32_t e4 = c_clipi(c_rshift(mm, 3), -8, 7);
        s_d4[j] = ((s_ok4 >> j) & 1u) ? (int8_t)e4 : (int8_t)0;
    }
    if (tid < 16u) s_cl6g[1424u + tid] = 0;
    __syncthreads();

    // Backward L4
    for (uint32_t j = tid; j < 768u; j += 256u) {
        int32_t mm = 0;
        for (int o = 0; o < 32; ++o) {
            const int32_t d = (int32_t)s_d4[o];
            if (d) mm += d * (int32_t)d_w[1360 + o * 768 + j];
        }
        const int8_t e = (int8_t)c_clipi(c_rshift(mm, 5), -8, 7);
        if (j < 576u) s_e1[j] = e;
        else          s_e3[j - 576u] = e;
    }
    __syncthreads();

    // Backward L3
    for (uint32_t g = tid; g < 800u; g += 256u) s_d_cur[g] = 0;
    __syncthreads();
    for (uint32_t jo = tid; jo < 192u; jo += 256u) {
        const int idx = (int)s_arg3[jo];
        if ((s_ok3[idx >> 5] >> (idx & 31)) & 1u) s_d_cur[idx] = s_e3[jo];
    }
    __syncthreads();
    for (uint32_t wi = tid; wi < 640u; wi += 256u) {
        const int oc = (int)(wi / 5u);
        const int t  = (int)(wi - (uint32_t)oc * 5u);
        const int o  = oc >> 3;
        const int c  = oc & 7;
        int32_t gsum = 0;
        const int8_t *drow = s_d_cur + o * 50;
        const int8_t *irow = s_out2 + c * 50;
        for (int p = 0; p < 50; ++p) {
            const int q = p + t - 2;
            if (q >= 0 && q < 50) gsum += (int32_t)drow[p] * (int32_t)irow[q];
        }
        s_cl6g[720 + wi] = (int16_t)gsum;
    }
    for (uint32_t iq = tid; iq < 400u; iq += 256u) {
        const int c = (int)(iq / 50u);
        const int q = (int)(iq - (uint32_t)c * 50u);
        int32_t mm = 0;
        for (int o = 0; o < 16; ++o) {
            const int8_t *w = d_w + 720 + (o * 8 + c) * 5;
            const int8_t *drow = s_d_cur + o * 50;
            #pragma unroll
            for (int t = 0; t < 5; ++t) {
                const int p = q + 2 - t;
                if (p >= 0 && p < 50) mm += (int32_t)drow[p] * (int32_t)w[t];
            }
        }
        s_e2[iq] = (int8_t)c_clipi(c_rshift(mm, 4), -8, 7);
    }
    __syncthreads();

    // Backward L2
    for (uint32_t g = tid; g < 1608u; g += 256u) s_d_cur[g] = 0;
    __syncthreads();
    for (uint32_t jo = tid; jo < 400u; jo += 256u) {
        const int idx = (int)s_arg2[jo];
        if ((s_ok2[idx >> 5] >> (idx & 31)) & 1u) s_d_cur[idx] = s_e2[jo];
    }
    __syncthreads();
    if (tid < 40u) {
        const int o = (int)(tid / 5u);
        const int t = (int)(tid - (uint32_t)o * 5u);
        int32_t gsum = 0;
        const int8_t *drow = s_d_cur + o * 201;
        for (int p = 0; p < 201; ++p) {
            const int q = p + t - 2;
            if (q >= 0 && q < 201) gsum += (int32_t)drow[p] * (int32_t)s_x[583 + q];
        }
        s_cl6g[680 + tid] = (int16_t)gsum;
    }
    __syncthreads();

    // Backward L1
    for (uint32_t g = tid; g < 2320u; g += 256u) s_d_cur[g] = 0;
    __syncthreads();
    for (uint32_t jo = tid; jo < 576u; jo += 256u) {
        const int idx = (int)s_arg1[jo];
        if ((s_ok1[idx >> 5] >> (idx & 31)) & 1u) s_d_cur[idx] = s_e1[jo];
    }
    __syncthreads();
    for (uint32_t wi = tid; wi < 640u; wi += 256u) {
        const int oc = (int)(wi / 5u);
        const int t  = (int)(wi - (uint32_t)oc * 5u);
        const int o  = oc >> 3;
        const int c  = oc & 7;
        int32_t gsum = 0;
        const int8_t *drow = s_d_cur + o * 145;
        const int8_t *irow = s_out0 + c * 145;
        for (int p = 0; p < 145; ++p) {
            const int q = p + t - 2;
            if (q >= 0 && q < 145) gsum += (int32_t)drow[p] * (int32_t)irow[q];
        }
        s_cl6g[40 + wi] = (int16_t)gsum;
    }
    for (uint32_t iq = tid; iq < 1160u; iq += 256u) {
        const int c = (int)(iq / 145u);
        const int q = (int)(iq - (uint32_t)c * 145u);
        int32_t mm = 0;
        for (int o = 0; o < 16; ++o) {
            const int8_t *w = d_w + 40 + (o * 8 + c) * 5;
            const int8_t *drow = s_d_cur + o * 145;
            #pragma unroll
            for (int t = 0; t < 5; ++t) {
                const int p = q + 2 - t;
                if (p >= 0 && p < 145) mm += (int32_t)drow[p] * (int32_t)w[t];
            }
        }
        s_e0[iq] = (int8_t)c_clipi(c_rshift(mm, 5), -8, 7);
    }
    __syncthreads();

    // Backward L0
    for (uint32_t g = tid; g < 4664u; g += 256u) s_d_cur[g] = 0;
    __syncthreads();
    for (uint32_t jo = tid; jo < 1160u; jo += 256u) {
        const int idx = (int)s_arg0[jo];
        if ((s_ok0[idx >> 5] >> (idx & 31)) & 1u) s_d_cur[idx] = s_e0[jo];
    }
    __syncthreads();
    if (tid < 40u) {
        const int o = (int)(tid / 5u);
        const int t = (int)(tid - (uint32_t)o * 5u);
        int32_t gsum = 0;
        const int8_t *drow = s_d_cur + o * 583;
        for (int p = 0; p < 583; ++p) {
            const int q = p + t - 2;
            if (q >= 0 && q < 583) gsum += (int32_t)drow[p] * (int32_t)s_x[q];
        }
        s_cl6g[tid] = (int16_t)gsum;
    }
    __syncthreads();

    // Check if any gradient entry is non-zero
    bool lnz = false;
    for (uint32_t c = tid; c < 1424u; c += 256u) if (s_cl6g[c] != 0) lnz = true;
    bool any_d4 = false, any_in4 = false;
    for (int o = 0; o < 32; ++o) if (s_d4[o] != 0) any_d4 = true;
    for (uint32_t j = tid; j < 768u; j += 256u) if (s_in4[j] != 0) any_in4 = true;
    if (any_d4 && any_in4) lnz = true;
    if (__syncthreads_or(lnz ? 1 : 0) == 0) return;

    if (tid == 0) {
        uint32_t a = atomicAdd(d_active_cnt, 1u);
        s_aid = a;
        if (a < max_M) {
            atomicOr(&d_act_bits[sid >> 5], 1u << (sid & 31u));
            d_act_bytes[sid] = 1u;
            d_aid[sid] = (uint16_t)a;
        }
    }
    if (tid < 8u) s_D[tid] = 0u;
    if (tid == 0u) {
        s_cl6_ovf = 0u; s_cl6_max = 0u;
        s_cl6_wovf = 0u; s_cl6_wmax[0] = 0u; s_cl6_wmax[1] = 0u; s_cl6_wmax[2] = 0u;
    }
    __syncthreads();
    const uint32_t aid = s_aid;
    if (aid >= max_M) return;

    // Exact single-sample digest Ds[0..7]
    uint32_t d_acc = 0u;
    for (uint32_t c = tid; c < 1424u; c += 256u) {
        d_acc += (uint32_t)neb_clip256((int32_t)s_cl6g[c]) ^ neb_conv_l6_kconst((int)c);
    }
    for (uint32_t j = tid; j < 768u; j += 256u) {
        const int32_t xj = (int32_t)s_in4[j];
        for (int o = 0; o < 32; ++o) {
            const uint32_t f = (uint32_t)(o * 768 + (int)j);
            const int32_t gv = (int32_t)s_d4[o] * xj;
            d_acc += (uint32_t)neb_clip256(gv) ^ (f + 7919u * 5u);
        }
    }
    d_acc += __shfl_xor_sync(0xFFFFFFFFu, d_acc, 16);
    d_acc += __shfl_xor_sync(0xFFFFFFFFu, d_acc, 8);
    if (lane < 8u) atomicAdd(&s_D[lane], d_acc);
    __syncthreads();

    if (tid < 8u) d_single[(size_t)aid * 8u + tid] = s_D[tid];

    if (tid < 32u) {
        const int8_t dv = s_d4[tid];
        d_l5d[(size_t)aid * 32u + tid] = dv;
        const uint32_t dm = __ballot_sync(0xFFFFFFFFu, dv != 0);
        if (tid == 0u) {
            d_d5m[aid] = dm;
            if (d_slot_stats) atomicAdd(&d_slot_stats[0], (uint32_t)__popc(dm));
        }
    }
    // Pack 768 int8_t s_in4 values into:
    //  - 192 uint32_t int8x4 words (d_l5in_p4, uint4+uint2 lane-grouped for sm_80+ LDG.128+LDG.64!)
    //  - 96 uint32_t biased 4-bit words (d_l5in_p8, uint2+uint32 lane-grouped for sm_75/small-L2!)
    if (tid < 192u) {
        const uint32_t grp = tid >> 5;
        const uint32_t ln  = tid & 31u;
        const uint32_t qb  = grp * 128u + ln;
        const uint32_t p4 = ((uint32_t)(uint8_t)s_in4[qb])
                          | ((uint32_t)(uint8_t)s_in4[qb + 32u] << 8)
                          | ((uint32_t)(uint8_t)s_in4[qb + 64u] << 16)
                          | ((uint32_t)(uint8_t)s_in4[qb + 96u] << 24);
        d_l5in_p4[(size_t)aid * 192u + c_l5in_p4_off(grp, ln)] = p4;
    }
    if (tid < 96u) {
        const uint32_t grp = tid >> 5;
        const uint32_t ln  = tid & 31u;
        const uint32_t qb  = grp * 256u + ln;
        const uint32_t p8 =  ((uint32_t)((int32_t)s_in4[qb +   0u] + 8) & 0xFu)
                          | (((uint32_t)((int32_t)s_in4[qb + 128u] + 8) & 0xFu) << 4)
                          | (((uint32_t)((int32_t)s_in4[qb +  32u] + 8) & 0xFu) << 8)
                          | (((uint32_t)((int32_t)s_in4[qb + 160u] + 8) & 0xFu) << 12)
                          | (((uint32_t)((int32_t)s_in4[qb +  64u] + 8) & 0xFu) << 16)
                          | (((uint32_t)((int32_t)s_in4[qb + 192u] + 8) & 0xFu) << 20)
                          | (((uint32_t)((int32_t)s_in4[qb +  96u] + 8) & 0xFu) << 24)
                          | (((uint32_t)((int32_t)s_in4[qb + 224u] + 8) & 0xFu) << 28);
        d_l5in_p8[(size_t)aid * 96u + c_l5in_p8_off(grp, ln)] = p8;
    }
    uint32_t ovf_local = 0u, max_local = 0u;
    uint32_t wovf_local = 0u, wmax0 = 0u, wmax1 = 0u, wmax2 = 0u;
    for (uint32_t c = tid; c < CL6_STRIDE; c += 256u) {
        const int16_t v = (c < 1424u) ? s_cl6g[c] : (int16_t)0;
        d_cl6g[(size_t)aid * CL6_STRIDE + c] = v;
        const bool fit8 = (v >= -127 && v <= 127);
        d_cl6g_i8[(size_t)aid * CL6_STRIDE + c] = fit8 ? (int8_t)v : (int8_t)(-128);
        const uint32_t w3 = c >> 9;
        if (!fit8) {
            ovf_local |= (1u << (c >> 7));
            wovf_local |= (1u << w3);
        }
        const uint32_t av = (uint32_t)(v < 0 ? -(int32_t)v : (int32_t)v);
        if (av > max_local) max_local = av;
        if      (w3 == 0u) { if (av > wmax0) wmax0 = av; }
        else if (w3 == 1u) { if (av > wmax1) wmax1 = av; }
        else               { if (av > wmax2) wmax2 = av; }
    }
    if (ovf_local) atomicOr(&s_cl6_ovf, ovf_local);
    if (max_local) atomicMax(&s_cl6_max, max_local);
    if (wovf_local) atomicOr(&s_cl6_wovf, wovf_local);
    if (wmax0) atomicMax(&s_cl6_wmax[0], wmax0);
    if (wmax1) atomicMax(&s_cl6_wmax[1], wmax1);
    if (wmax2) atomicMax(&s_cl6_wmax[2], wmax2);
    for (uint32_t w = warp; w < 45u; w += 8u) {
        const uint32_t c = w * 32u + lane;
        const bool nz = (c < 1424u) && (s_cl6g[c] != 0);
        const uint32_t bm = __ballot_sync(0xFFFFFFFFu, nz);
        if (lane == 0u) d_cl6m[(size_t)aid * 45u + w] = bm;
    }
    __syncthreads();
    if (tid == 0u) {
        d_cl6_meta[aid] = s_cl6_ovf | ((s_cl6_max < 255u ? s_cl6_max : 255u) << 16);
        const uint32_t mw0 = (s_cl6_wmax[0] < 255u) ? s_cl6_wmax[0] : 255u;
        const uint32_t mw1 = (s_cl6_wmax[1] < 255u) ? s_cl6_wmax[1] : 255u;
        const uint32_t mw2 = (s_cl6_wmax[2] < 255u) ? s_cl6_wmax[2] : 255u;
        d_cl6_wmeta[aid] = s_cl6_wovf | (mw0 << 8) | (mw1 << 16) | (mw2 << 24);
        if (d_slot_stats && s_cl6_ovf != 0u) atomicAdd(&d_slot_stats[1], 1u);
    }
}

// ============================================================================
// GPU D_PAIR Builder (Exact 2-sample digest table for a <= b < M)
// ============================================================================
__global__ void __launch_bounds__(256) k_build_d_pair_slot(
    uint32_t M,
    const uint32_t *__restrict__ d_single,
    const uint32_t *__restrict__ d_d5_mask,
    const int8_t   *__restrict__ d_l5_d,
    const uint32_t *__restrict__ d_l5_in_p8,
    const uint32_t *__restrict__ d_cl6_mask,
    const int16_t  *__restrict__ d_cl6_g,
    uint32_t       *__restrict__ d_pair)
{
    const uint32_t a = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t b = a + blockIdx.x * 8u + warp;
    if (a >= M || b >= M) return;

    uint32_t acc = (lane < 8u)
        ? (__ldg(&d_single[(size_t)a * 8u + lane]) + __ldg(&d_single[(size_t)b * 8u + lane]) - c_D0[lane])
        : 0u;

    __shared__ uint8_t s_o[8][32];
    __shared__ int8_t  s_da[8][32], s_db[8][32];

    const uint32_t ov5 = __ldg(&d_d5_mask[a]) & __ldg(&d_d5_mask[b]);
    if (ov5) {
        const int ov_cnt = __popc(ov5);
        if (lane == 0u) {
            uint32_t m = ov5; int idx = 0;
            while (m) {
                const int o = __ffs((int)m) - 1; m &= m - 1u;
                s_o[warp][idx]  = (uint8_t)o;
                s_da[warp][idx] = __ldg(&d_l5_d[(size_t)a * 32u + o]);
                s_db[warp][idx] = __ldg(&d_l5_d[(size_t)b * 32u + o]);
                idx++;
            }
        }
        __syncwarp();
        const uint32_t *xa_p = d_l5_in_p8 + (size_t)a * 96u;
        const uint32_t *xb_p = d_l5_in_p8 + (size_t)b * 96u;
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            const uint32_t off = c_l5in_p8_off((uint32_t)g, lane);
            const uint32_t pa = __ldg(&xa_p[off]);
            const uint32_t pb = __ldg(&xb_p[off]);
            if (pa != 0x88888888u && pb != 0x88888888u) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int qbase = g * 256 + h * 128 + (int)lane;
                    const int s_off = h * 4;
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const uint32_t na = (pa >> (t * 8 + s_off)) & 0xFu;
                        const uint32_t nb = (pb >> (t * 8 + s_off)) & 0xFu;
                        if (na != 8u && nb != 8u) {
                            const int32_t xa = (int32_t)na - 8;
                            const int32_t xb = (int32_t)nb - 8;
                            const int q = qbase + t * 32;
                            for (int i = 0; i < ov_cnt; ++i) {
                                const int o = (int)s_o[warp][i];
                                const int32_t ga = (int32_t)s_da[warp][i] * xa;
                                const int32_t gb = (int32_t)s_db[warp][i] * xb;
                                const uint32_t K = (uint32_t)(o * 768 + q) + 7919u * 5u;
                                acc += ((uint32_t)(ga + gb) ^ K) - ((uint32_t)ga ^ K) - ((uint32_t)gb ^ K) + K;
                            }
                        }
                    }
                }
            }
        }
    }

    const uint32_t *ma = d_cl6_mask + (size_t)a * 45u;
    const uint32_t *mb = d_cl6_mask + (size_t)b * 45u;
    const int16_t  *ca = d_cl6_g    + (size_t)a * CL6_STRIDE;
    const int16_t  *cb = d_cl6_g    + (size_t)b * CL6_STRIDE;
    const uint32_t m2_lo = __ldg(&ma[lane]) & __ldg(&mb[lane]);
    const uint32_t m2_hi = (lane < 13u) ? (__ldg(&ma[32u + lane]) & __ldg(&mb[32u + lane])) : 0u;
    uint32_t act_lo = __ballot_sync(0xFFFFFFFFu, m2_lo != 0u);
    uint32_t act_hi = __ballot_sync(0xFFFFFFFFu, m2_hi != 0u);
    while (act_lo) {
        const int w = __ffs((int)act_lo) - 1; act_lo &= act_lo - 1u;
        const uint32_t m2 = __shfl_sync(0xFFFFFFFFu, m2_lo, w);
        if ((m2 >> lane) & 1u) {
            const int ci = w * 32 + (int)lane;
            const int32_t ga = (int32_t)__ldg(&ca[ci]), gb = (int32_t)__ldg(&cb[ci]);
            const uint32_t K = neb_conv_l6_kconst(ci);
            acc += ((uint32_t)neb_clip256(ga + gb) ^ K) - ((uint32_t)neb_clip256(ga) ^ K) - ((uint32_t)neb_clip256(gb) ^ K) + K;
        }
    }
    while (act_hi) {
        const int wl = __ffs((int)act_hi) - 1; act_hi &= act_hi - 1u;
        const uint32_t m2 = __shfl_sync(0xFFFFFFFFu, m2_hi, wl);
        if ((m2 >> lane) & 1u) {
            const int ci = (32 + wl) * 32 + (int)lane;
            const int32_t ga = (int32_t)__ldg(&ca[ci]), gb = (int32_t)__ldg(&cb[ci]);
            const uint32_t K = neb_conv_l6_kconst(ci);
            acc += ((uint32_t)neb_clip256(ga + gb) ^ K) - ((uint32_t)neb_clip256(ga) ^ K) - ((uint32_t)neb_clip256(gb) ^ K) + K;
        }
    }

    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    if (lane < 8u) d_pair[neb_pair_idx(a, b, M) * 8ull + lane] = acc;
}

// ============================================================================
// GPU D_TRIPLE1 Builder (Exact 3-sample digest table for 0 <= a < b < c < R1)
// 1 CTA (256 threads = 8 warps) per (b, c) pair with 1 <= b < c < R1, c descending.
// Uses d_cl6g_i8 (1.45 MiB in Turing 4 MiB L2) + __stcs streaming stores.
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_build_triple1(
    uint32_t M,
    uint32_t R1,
    const uint32_t *__restrict__ d_single,
    const uint32_t *__restrict__ d_pair,
    const uint32_t *__restrict__ d_d5_mask,
    const int8_t   *__restrict__ d_l5_d,
    const uint32_t *__restrict__ d_l5_in_p8,
    const uint32_t *__restrict__ d_cl6_mask,
    const int8_t   *__restrict__ d_cl6g_i8,
    const int16_t  *__restrict__ d_cl6g,
    uint32_t       *__restrict__ d_triple)
{
    __shared__ uint32_t s_bc[2];
    __shared__ uint32_t s_d5_bc;
    __shared__ uint32_t s_Dbc[8];
    __shared__ uint32_t s_b_p8[96];
    __shared__ uint32_t s_c_p8[96];
    __shared__ int8_t   s_db_cta[32];
    __shared__ int8_t   s_dc_cta[32];
    __shared__ uint8_t  s_o[8][32];
    __shared__ int8_t   s_da[8][32], s_db[8][32], s_dc[8][32];
    __shared__ uint32_t s_cl6m_bc[45];
    __shared__ int16_t  s_cl6_gb[1424];
    __shared__ int16_t  s_cl6_gc[1424];
    __shared__ uint32_t s_out[8][8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint64_t pol  = c_evict_first_policy();

    if (tid == 0u) {
        const uint64_t tri = (uint64_t)(gridDim.x - 1u - blockIdx.x);
        uint32_t c_off = (uint32_t)((-1.0 + sqrt(1.0 + 8.0 * (double)tri)) * 0.5);
        while ((uint64_t)(c_off + 1u) * (uint64_t)c_off > 2ull * tri) --c_off;
        while ((uint64_t)(c_off + 2u) * (uint64_t)(c_off + 1u) <= 2ull * tri) ++c_off;
        const uint32_t cc = c_off + 2u;
        const uint32_t bb = (uint32_t)(tri - (((uint64_t)(c_off + 1u) * (uint64_t)c_off) >> 1)) + 1u;
        s_bc[0] = bb;
        s_bc[1] = cc;
        s_d5_bc = __ldg(&d_d5_mask[bb]) & __ldg(&d_d5_mask[cc]);
    }
    __syncthreads();

    const uint32_t b = s_bc[0];
    const uint32_t c = s_bc[1];
    if (c >= R1 || b >= c || b == 0u) return;
    const uint32_t d5_bc = s_d5_bc;

    if (tid < 8u) {
        s_Dbc[tid] = c_ld_pair0_u32(&d_pair[neb_pair_idx(b, c, M) * 8ull + tid], pol)
                   - __ldg(&d_single[(size_t)b * 8u + tid])
                   - __ldg(&d_single[(size_t)c * 8u + tid])
                   + c_D0[tid];
    }
    if (tid < 96u) {
        s_b_p8[tid] = __ldg(&d_l5_in_p8[(size_t)b * 96u + tid]);
        s_c_p8[tid] = __ldg(&d_l5_in_p8[(size_t)c * 96u + tid]);
    }
    if (tid < 32u) {
        s_db_cta[tid] = __ldg(&d_l5_d[(size_t)b * 32u + tid]);
        s_dc_cta[tid] = __ldg(&d_l5_d[(size_t)c * 32u + tid]);
    }
    if (tid < 45u) {
        s_cl6m_bc[tid] = __ldg(&d_cl6_mask[(size_t)b * 45u + tid])
                       & __ldg(&d_cl6_mask[(size_t)c * 45u + tid]);
    }
    for (uint32_t ci = tid; ci < 1424u; ci += 256u) {
        s_cl6_gb[ci] = (int16_t)c_ld_cl6g_split(d_cl6g_i8, d_cl6g, (size_t)b * CL6_STRIDE + ci);
        s_cl6_gc[ci] = (int16_t)c_ld_cl6g_split(d_cl6g_i8, d_cl6g, (size_t)c * CL6_STRIDE + ci);
    }
    __syncthreads();

    const uint64_t t_base_c = neb_triple_idx(0u, b, c);
    for (uint32_t a_base = 0u; a_base < b; a_base += 8u) {
        const uint32_t a = a_base + warp;
        if (a < b) {
            uint32_t acc = (lane < 8u)
                ? (c_ld_pair0_u32(&d_pair[neb_pair_idx(a, b, M) * 8ull + lane], pol)
                 + c_ld_pair0_u32(&d_pair[neb_pair_idx(a, c, M) * 8ull + lane], pol)
                 - __ldg(&d_single[(size_t)a * 8u + lane])
                 + s_Dbc[lane])
                : 0u;

            const uint32_t ov5 = d5_bc & __ldg(&d_d5_mask[a]);
            if (ov5 != 0u) {
                const int ov_cnt = __popc(ov5);
                if (lane == 0u) {
                    uint32_t m = ov5; int idx = 0;
                    while (m) {
                        const int o = __ffs((int)m) - 1; m &= m - 1u;
                        s_o[warp][idx]  = (uint8_t)o;
                        s_da[warp][idx] = __ldg(&d_l5_d[(size_t)a * 32u + o]);
                        s_db[warp][idx] = s_db_cta[o];
                        s_dc[warp][idx] = s_dc_cta[o];
                        idx++;
                    }
                }
                __syncwarp();
                const uint32_t *xa_p = d_l5_in_p8 + (size_t)a * 96u;
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                    const uint32_t off = c_l5in_p8_off((uint32_t)g, lane);
                    const uint32_t pa = __ldg(&xa_p[off]);
                    const uint32_t pb = s_b_p8[off];
                    const uint32_t pc = s_c_p8[off];
                    if (pa != 0x88888888u && pb != 0x88888888u && pc != 0x88888888u) {
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int qbase = g * 256 + h * 128 + (int)lane;
                            const int s_off = h * 4;
                            #pragma unroll
                            for (int t = 0; t < 4; ++t) {
                                const uint32_t sh = (uint32_t)(t * 8 + s_off);
                                const uint32_t na = (pa >> sh) & 0xFu;
                                const uint32_t nb = (pb >> sh) & 0xFu;
                                const uint32_t nc = (pc >> sh) & 0xFu;
                                if (na != 8u && nb != 8u && nc != 8u) {
                                    const int32_t xa = (int32_t)na - 8;
                                    const int32_t xb = (int32_t)nb - 8;
                                    const int32_t xc = (int32_t)nc - 8;
                                    const uint32_t kq = (uint32_t)(qbase + t * 32) + 39595u;
                                    for (int i = 0; i < ov_cnt; ++i) {
                                        const uint32_t K = (uint32_t)s_o[warp][i] * 768u + kq;
                                        acc += c_corr3_noclip_noK((int32_t)s_da[warp][i] * xa,
                                                                  (int32_t)s_db[warp][i] * xb,
                                                                  (int32_t)s_dc[warp][i] * xc, K) - K;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            const uint32_t *ma = d_cl6_mask + (size_t)a * 45u;
            const uint32_t m3_lo = s_cl6m_bc[lane] & __ldg(&ma[lane]);
            const uint32_t m3_hi = (lane < 13u) ? (s_cl6m_bc[32u + lane] & __ldg(&ma[32u + lane])) : 0u;
            uint32_t act_lo = __ballot_sync(0xFFFFFFFFu, m3_lo != 0u);
            uint32_t act_hi = __ballot_sync(0xFFFFFFFFu, m3_hi != 0u);
            const size_t off_a = (size_t)a * CL6_STRIDE;
            while (act_lo) {
                const int w = __ffs((int)act_lo) - 1; act_lo &= act_lo - 1u;
                const uint32_t m3 = __shfl_sync(0xFFFFFFFFu, m3_lo, w);
                if ((m3 >> lane) & 1u) {
                    const int ci = w * 32 + (int)lane;
                    const int32_t ga = c_ld_cl6g_split(d_cl6g_i8, d_cl6g, off_a + (size_t)ci);
                    acc += c_corr3_clip(ga, (int32_t)s_cl6_gb[ci], (int32_t)s_cl6_gc[ci], neb_conv_l6_kconst(ci));
                }
            }
            while (act_hi) {
                const int wl = __ffs((int)act_hi) - 1; act_hi &= act_hi - 1u;
                const uint32_t m3 = __shfl_sync(0xFFFFFFFFu, m3_hi, wl);
                if ((m3 >> lane) & 1u) {
                    const int ci = (32 + wl) * 32 + (int)lane;
                    const int32_t ga = c_ld_cl6g_split(d_cl6g_i8, d_cl6g, off_a + (size_t)ci);
                    acc += c_corr3_clip(ga, (int32_t)s_cl6_gb[ci], (int32_t)s_cl6_gc[ci], neb_conv_l6_kconst(ci));
                }
            }

            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
            if (lane < 8u) s_out[warp][lane] = acc;
        }
        __syncthreads();
        const uint32_t wid  = tid >> 1;
        const uint32_t part = tid & 1u;
        if (wid < 8u && (a_base + wid) < b) {
            const uint4 outv = make_uint4(
                s_out[wid][part * 4u + 0u], s_out[wid][part * 4u + 1u],
                s_out[wid][part * 4u + 2u], s_out[wid][part * 4u + 3u]);
            c_st_triple_v4(reinterpret_cast<uint4*>(&d_triple[(t_base_c + (uint64_t)(a_base + wid)) * 8ull + part * 4u]), outv);
        }
        __syncthreads();
    }
}

__global__ void k_scan_l4_off(
    uint32_t M,
    const uint32_t *__restrict__ d_d5m,
    uint32_t       *__restrict__ d_l4_row_off)
{
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_carry;
    if (threadIdx.x == 0u) s_carry = 0u;
    __syncthreads();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t chunks = (M + 255u) >> 8;
    for (uint32_t ch = 0u; ch < chunks; ++ch) {
        const uint32_t i   = ch * 256u + threadIdx.x;
        const uint32_t val = (i < M) ? (uint32_t)__popc(d_d5m[i]) : 0u;
        uint32_t x = val;
        #pragma unroll
        for (uint32_t d = 1u; d < 32u; d <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, x, (int)d);
            if (lane >= d) x += up;
        }
        if (lane == 31u) s_wsum[warp] = x;
        __syncthreads();
        if (threadIdx.x < 8u) {
            uint32_t ws = s_wsum[threadIdx.x];
            uint32_t p = ws;
            #pragma unroll
            for (uint32_t d = 1u; d < 8u; d <<= 1) {
                const uint32_t up = __shfl_up_sync(0xFFu, p, (int)d);
                if (threadIdx.x >= d) p += up;
            }
            s_wsum[threadIdx.x] = p - ws;
        }
        __syncthreads();
        const uint32_t exc = s_carry + s_wsum[warp] + (x - val);
        if (i < M) d_l4_row_off[i] = exc;
        __syncthreads();
        if (threadIdx.x == 255u) s_carry = exc + val;
        __syncthreads();
    }
    if (threadIdx.x == 0u) d_l4_row_off[M] = s_carry;
}

__global__ void __launch_bounds__(256) k_build_l4_rows(
    const uint32_t *__restrict__ d_d5m,
    const int8_t   *__restrict__ d_l5d,
    const uint32_t *__restrict__ d_l5in_p4,
    const uint32_t *__restrict__ d_l4_row_off,
    uint32_t       *__restrict__ d_l4_row)
{
    __shared__ int8_t s_in4[768];
    const uint32_t aid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (tid < 192u) {
        const uint32_t grp = tid >> 5;
        const uint32_t ln  = tid & 31u;
        const uint32_t qb  = grp * 128u + ln;
        const uint32_t p4  = d_l5in_p4[(size_t)aid * 192u + c_l5in_p4_off(grp, ln)];
        s_in4[qb +  0u] = (int8_t)( p4        & 0xFFu);
        s_in4[qb + 32u] = (int8_t)((p4 >>  8) & 0xFFu);
        s_in4[qb + 64u] = (int8_t)((p4 >> 16) & 0xFFu);
        s_in4[qb + 96u] = (int8_t)((p4 >> 24) & 0xFFu);
    }
    __syncthreads();
    const uint32_t dm = d_d5m[aid];
    const uint32_t o  = tid >> 3;
    if ((dm >> o) & 1u) {
        const uint32_t c8    = tid & 7u;
        const int32_t  d     = (int32_t)d_l5d[(size_t)aid * 32u + o];
        const uint32_t Kbase = o * 768u + 39595u;
        uint32_t delta = 0u;
        for (uint32_t j = c8; j < 768u; j += 8u) {
            const uint32_t K  = Kbase + j;
            const uint32_t px = (uint32_t)(d * (int32_t)s_in4[j]);
            delta += (px ^ K) - K;
        }
        const uint32_t ridx = d_l4_row_off[aid] + (uint32_t)__popc(dm & ((1u << o) - 1u));
        d_l4_row[(size_t)ridx * 8u + c8] = delta;
    }
}

// ============================================================================
// Warp-Per-Nonce Exact KEP1 Digest Evaluators (Split-Arch sm_80+ vs sm_75!)
// - sm_80+ (>=800, 24-48 MB L2 fits uncompressed): Direct int16x2 d_cl6g + int8x4 d_l5in_p4 (112+ MH/s)
// - sm_75  (< 800,  4-5.5 MB L2 bandwidth-bound): Split-int8 d_cl6g_i8 + c_sum4_i8x4 + d_cl6_ovf skip
//                                                  + biased 4-bit d_l5in_p8 + __dp4a(dp, xp_u, bias_o) (50+ MH/s)
// ============================================================================
// P3+O(1) o_sum unified Stage-2 evaluator (63-64 regs, 0 B spill on both sm_75 & sm_120!)
template <bool SMALL_L2 = false>
__device__ __forceinline__ uint32_t d_eval_kep1_warp_k234(
    uint32_t lane,
    uint32_t k,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    const int8_t   *__restrict__ d_l5d,
    const uint32_t *__restrict__ d_l5in_p4,
    const uint32_t *__restrict__ d_l5in_p8,
    const uint32_t *__restrict__ d_cl6_meta,
    const int8_t   *__restrict__ d_cl6g_i8,
    const int16_t  *__restrict__ d_cl6g_fb)
{
    uint32_t acc = (lane < 8u) ? c_D0_L4[lane] : 0u;

    // 1) Load d4[32] across lanes 0..31 -> pack 4 samples into 1 int32 per row o
    const uint32_t d0 = (uint32_t)(uint8_t)__ldg(&d_l5d[(size_t)a0 * 32u + lane]);
    const uint32_t d1 = (uint32_t)(uint8_t)__ldg(&d_l5d[(size_t)a1 * 32u + lane]);
    const uint32_t d2 = (k >= 3u) ? (uint32_t)(uint8_t)__ldg(&d_l5d[(size_t)a2 * 32u + lane]) : 0u;
    const uint32_t d3 = (k >= 4u) ? (uint32_t)(uint8_t)__ldg(&d_l5d[(size_t)a3 * 32u + lane]) : 0u;
    const uint32_t d_pack_lane = d0 | (d1 << 8) | (d2 << 16) | (d3 << 24);
    const uint32_t d_mask = __ballot_sync(0xFFFFFFFFu, d_pack_lane != 0u);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (!SMALL_L2) {
        (void)d_l5in_p8; (void)d_cl6_meta; (void)d_cl6g_i8;
        // 2A) sm_80+ (!SMALL_L2): Conv + L6 direct int16x2 (712 pairs = 22*32 + 8), 2 accumulators -> low reg pressure!
        const int32_t *g0p = reinterpret_cast<const int32_t*>(d_cl6g_fb + (size_t)a0 * CL6_STRIDE);
        const int32_t *g1p = reinterpret_cast<const int32_t*>(d_cl6g_fb + (size_t)a1 * CL6_STRIDE);
        const int32_t *g2p = reinterpret_cast<const int32_t*>(d_cl6g_fb + (size_t)a2 * CL6_STRIDE);
        const int32_t *g3p = reinterpret_cast<const int32_t*>(d_cl6g_fb + (size_t)a3 * CL6_STRIDE);
        uint32_t acc0 = 0u, acc1 = 0u;
        auto step_pair = [&](uint32_t pi) {
            const int32_t p0 = __ldg(&g0p[pi]);
            const int32_t p1 = __ldg(&g1p[pi]);
            const int32_t p2 = (k >= 3u) ? __ldg(&g2p[pi]) : 0;
            const int32_t p3 = (k == 4u) ? __ldg(&g3p[pi]) : 0;
            const int32_t slo = (int32_t)(int16_t)p0 + (int32_t)(int16_t)p1
                              + (int32_t)(int16_t)p2 + (int32_t)(int16_t)p3;
            const int32_t shi = (p0 >> 16) + (p1 >> 16) + (p2 >> 16) + (p3 >> 16);
            const uint32_t ci = pi * 2u;
            const uint32_t K0 = neb_conv_l6_kconst((int)ci);
            acc0 += (uint32_t)neb_clip256(slo) ^ K0;
            acc1 += (uint32_t)neb_clip256(shi) ^ (K0 + 1u);
        };
        for (uint32_t w = 0u; w < 22u; ++w) step_pair(w * 32u + lane);
        if (lane < 8u) step_pair(704u + lane);

        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 16);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 16);
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 8);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 8);
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 4);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 4);
        {
            const int src = (int)(lane >> 1);
            const uint32_t c0 = __shfl_sync(0xFFFFFFFFu, acc0, src);
            const uint32_t c1 = __shfl_sync(0xFFFFFFFFu, acc1, src);
            if (lane < 8u) acc += ((lane & 1u) ? c1 : c0);
        }

        // 3A) sm_80+ (!SMALL_L2): Layer 4 O(1) popc + 5-POPC o_sum + xp[24] direct int8x4
        if (d_mask) {
            const uint32_t o_cnt = (uint32_t)__popc(d_mask);
            const uint32_t o_sum = c_osum_popc(d_mask);
            acc -= o_cnt * (24u * (lane + 39595u) + 8832u) + o_sum * 18432u;

            const uint32_t *x0_p = d_l5in_p4 + (size_t)a0 * 192u;
            const uint32_t *x1_p = d_l5in_p4 + (size_t)a1 * 192u;
            const uint32_t *x2_p = d_l5in_p4 + (size_t)a2 * 192u;
            const uint32_t *x3_p = d_l5in_p4 + (size_t)a3 * 192u;

            int32_t xp[24];
            auto xpose4 = [&](uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3, int g) {
                const uint32_t a01_lo = __byte_perm(p0, p1, 0x5140u);
                const uint32_t a01_hi = __byte_perm(p0, p1, 0x7362u);
                const uint32_t a23_lo = __byte_perm(p2, p3, 0x5140u);
                const uint32_t a23_hi = __byte_perm(p2, p3, 0x7362u);
                xp[g * 4 + 0] = (int32_t)__byte_perm(a01_lo, a23_lo, 0x5410u);
                xp[g * 4 + 1] = (int32_t)__byte_perm(a01_lo, a23_lo, 0x7632u);
                xp[g * 4 + 2] = (int32_t)__byte_perm(a01_hi, a23_hi, 0x5410u);
                xp[g * 4 + 3] = (int32_t)__byte_perm(a01_hi, a23_hi, 0x7632u);
            };
            const uint4 a0_4 = __ldg(reinterpret_cast<const uint4*>(x0_p) + lane);
            const uint4 a1_4 = __ldg(reinterpret_cast<const uint4*>(x1_p) + lane);
            const uint4 a2_4 = (k >= 3u) ? __ldg(reinterpret_cast<const uint4*>(x2_p) + lane) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 a3_4 = (k >= 4u) ? __ldg(reinterpret_cast<const uint4*>(x3_p) + lane) : make_uint4(0u, 0u, 0u, 0u);
            xpose4(a0_4.x, a1_4.x, a2_4.x, a3_4.x, 0);
            xpose4(a0_4.y, a1_4.y, a2_4.y, a3_4.y, 1);
            xpose4(a0_4.z, a1_4.z, a2_4.z, a3_4.z, 2);
            xpose4(a0_4.w, a1_4.w, a2_4.w, a3_4.w, 3);
            const uint2 a0_2 = __ldg(reinterpret_cast<const uint2*>(x0_p + 128u) + lane);
            const uint2 a1_2 = __ldg(reinterpret_cast<const uint2*>(x1_p + 128u) + lane);
            const uint2 a2_2 = (k >= 3u) ? __ldg(reinterpret_cast<const uint2*>(x2_p + 128u) + lane) : make_uint2(0u, 0u);
            const uint2 a3_2 = (k >= 4u) ? __ldg(reinterpret_cast<const uint2*>(x3_p + 128u) + lane) : make_uint2(0u, 0u);
            xpose4(a0_2.x, a1_2.x, a2_2.x, a3_2.x, 4);
            xpose4(a0_2.y, a1_2.y, a2_2.y, a3_2.y, 5);

            const uint32_t k_base_lane = lane + 39595u;
            uint32_t m = d_mask;
            while (m) {
                const uint32_t o = (uint32_t)(__ffs((int)m) - 1);
                m &= m - 1u;
                const int32_t dp = (int32_t)__shfl_sync(0xFFFFFFFFu, d_pack_lane, (int)o);
                const uint32_t Ko = o * 768u + k_base_lane;
                #pragma unroll
                for (int r = 0; r < 24; ++r) {
                    acc += ((uint32_t)__dp4a(dp, xp[r], 0) ^ (Ko + (uint32_t)(r * 32)));
                }
            }
        }
    } else
#endif
    {
        (void)d_l5in_p4;
        // 2B) sm_75 / SMALL_L2: Split-int8 Conv+L6 via __ldg + d_cl6_meta skip + c_sum4_i8x4
        const uint32_t ovf12 = (__ldg(&d_cl6_meta[a0])
                              | __ldg(&d_cl6_meta[a1])
                              | ((k >= 3u) ? __ldg(&d_cl6_meta[a2]) : 0u)
                              | ((k == 4u) ? __ldg(&d_cl6_meta[a3]) : 0u)) & 0x0FFFu;
        const uint32_t *g0p = reinterpret_cast<const uint32_t*>(d_cl6g_i8 + (size_t)a0 * CL6_STRIDE);
        const uint32_t *g1p = reinterpret_cast<const uint32_t*>(d_cl6g_i8 + (size_t)a1 * CL6_STRIDE);
        const uint32_t *g2p = reinterpret_cast<const uint32_t*>(d_cl6g_i8 + (size_t)a2 * CL6_STRIDE);
        const uint32_t *g3p = reinterpret_cast<const uint32_t*>(d_cl6g_i8 + (size_t)a3 * CL6_STRIDE);
        uint32_t acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;

        auto step_quad = [&](uint32_t qi, bool check_ovf) {
            const uint32_t p0 = c_ld_cl6g_u32(&g0p[qi]);
            const uint32_t p1 = c_ld_cl6g_u32(&g1p[qi]);
            const uint32_t p2 = (k >= 3u) ? c_ld_cl6g_u32(&g2p[qi]) : 0u;
            const uint32_t p3 = (k == 4u) ? c_ld_cl6g_u32(&g3p[qi]) : 0u;
            const uint32_t ci = qi * 4u;
            int32_t s0, s1, s2, s3;
            if (!check_ovf || (c_has_sentinel_i8x4(p0) | c_has_sentinel_i8x4(p1) | c_has_sentinel_i8x4(p2) | c_has_sentinel_i8x4(p3)) == 0u) {
                c_sum4_i8x4(p0, p1, p2, p3, s0, s1, s2, s3);
            } else {
                auto exact_sum = [&](uint32_t off_c) -> int32_t {
                    int32_t s = (int32_t)__ldg(&d_cl6g_fb[(size_t)a0 * CL6_STRIDE + off_c])
                              + (int32_t)__ldg(&d_cl6g_fb[(size_t)a1 * CL6_STRIDE + off_c]);
                    if (k >= 3u) s += (int32_t)__ldg(&d_cl6g_fb[(size_t)a2 * CL6_STRIDE + off_c]);
                    if (k == 4u) s += (int32_t)__ldg(&d_cl6g_fb[(size_t)a3 * CL6_STRIDE + off_c]);
                    return s;
                };
                s0 = exact_sum(ci + 0u); s1 = exact_sum(ci + 1u);
                s2 = exact_sum(ci + 2u); s3 = exact_sum(ci + 3u);
            }
            const uint32_t K0 = neb_conv_l6_kconst((int)ci);
            acc0 += (uint32_t)neb_clip256(s0) ^ (K0 + 0u);
            acc1 += (uint32_t)neb_clip256(s1) ^ (K0 + 1u);
            acc2 += (uint32_t)neb_clip256(s2) ^ (K0 + 2u);
            acc3 += (uint32_t)neb_clip256(s3) ^ (K0 + 3u);
        };

        #pragma unroll 1
        for (uint32_t w = 0u; w < 11u; ++w) step_quad(w * 32u + lane, ((ovf12 >> w) & 1u) != 0u);
        if (lane < 4u) step_quad(352u + lane, ((ovf12 >> 11u) & 1u) != 0u);

        #pragma unroll
        for (int off = 16; off >= 2; off >>= 1) {
            acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, off);
            acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, off);
            acc2 += __shfl_xor_sync(0xFFFFFFFFu, acc2, off);
            acc3 += __shfl_xor_sync(0xFFFFFFFFu, acc3, off);
        }
        {
            const int src = (int)((lane & 7u) >> 2);
            const uint32_t c0 = __shfl_sync(0xFFFFFFFFu, acc0, src);
            const uint32_t c1 = __shfl_sync(0xFFFFFFFFu, acc1, src);
            const uint32_t c2 = __shfl_sync(0xFFFFFFFFu, acc2, src);
            const uint32_t c3 = __shfl_sync(0xFFFFFFFFu, acc3, src);
            const uint32_t r4 = lane & 3u;
            const uint32_t cv = (r4 == 0u) ? c0 : ((r4 == 1u) ? c1 : ((r4 == 2u) ? c2 : c3));
            if (lane < 8u) acc += cv;
        }

        // 3B) sm_75 / SMALL_L2: Layer 4 O(1) popc + 5-POPC o_sum + 1-op bias_lane + biased d_l5in_p8 (<=64r, 0 B spill!)
        if (d_mask) {
            const uint32_t o_cnt = (uint32_t)__popc(d_mask);
            const uint32_t o_sum = c_osum_popc(d_mask);
            acc -= o_cnt * (24u * (lane + 39595u) + 8832u) + o_sum * 18432u;

            const uint32_t *x0_p = d_l5in_p8 + (size_t)a0 * 96u;
            const uint32_t *x1_p = d_l5in_p8 + (size_t)a1 * 96u;
            const uint32_t *x2_p = d_l5in_p8 + (size_t)a2 * 96u;
            const uint32_t *x3_p = d_l5in_p8 + (size_t)a3 * 96u;
            const uint32_t k_base_lane = lane + 39595u;
            const int32_t bias_lane = __dp4a((int32_t)d_pack_lane, (int32_t)0xF8F8F8F8u, 0);

            #pragma unroll 1
            for (uint32_t g3 = 0u; g3 < 3u; ++g3) {
                const uint32_t off = c_l5in_p8_off(g3, lane);
                const uint32_t p0 = __ldg(&x0_p[off]);
                const uint32_t p1 = __ldg(&x1_p[off]);
                const uint32_t p2 = (k >= 3u) ? __ldg(&x2_p[off]) : 0u;
                const uint32_t p3 = (k >= 4u) ? __ldg(&x3_p[off]) : 0u;

                int32_t xp[8];
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t sh = (uint32_t)(h * 4);
                    const uint32_t u0 = (p0 >> sh) & 0x0F0F0F0Fu;
                    const uint32_t u1 = (p1 >> sh) & 0x0F0F0F0Fu;
                    const uint32_t u2 = (p2 >> sh) & 0x0F0F0F0Fu;
                    const uint32_t u3 = (p3 >> sh) & 0x0F0F0F0Fu;
                    const uint32_t a01_lo = __byte_perm(u0, u1, 0x5140u);
                    const uint32_t a01_hi = __byte_perm(u0, u1, 0x7362u);
                    const uint32_t a23_lo = __byte_perm(u2, u3, 0x5140u);
                    const uint32_t a23_hi = __byte_perm(u2, u3, 0x7362u);
                    xp[h * 4 + 0] = (int32_t)__byte_perm(a01_lo, a23_lo, 0x5410u);
                    xp[h * 4 + 1] = (int32_t)__byte_perm(a01_lo, a23_lo, 0x7632u);
                    xp[h * 4 + 2] = (int32_t)__byte_perm(a01_hi, a23_hi, 0x5410u);
                    xp[h * 4 + 3] = (int32_t)__byte_perm(a01_hi, a23_hi, 0x7632u);
                }

                const uint32_t k_gbase = k_base_lane + g3 * 256u;
                uint32_t m = d_mask;
                while (m) {
                    const uint32_t o = (uint32_t)(__ffs((int)m) - 1);
                    m &= m - 1u;
                    const int32_t dp = (int32_t)__shfl_sync(0xFFFFFFFFu, d_pack_lane, (int)o);
                    const int32_t bias_o = __shfl_sync(0xFFFFFFFFu, bias_lane, (int)o);
                    const uint32_t Ko = o * 768u + k_gbase;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        acc += ((uint32_t)__dp4a(dp, xp[r], bias_o) ^ (Ko + (uint32_t)(r * 32)));
                    }
                }
            }
        }
    }

    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    return acc;
}

// General path for ANY 0 <= k <= 16 active samples (used in COMB_HONEST)
template <bool SMALL_L2 = false>
__device__ __forceinline__ uint32_t d_eval_kep1_warp_any(
    uint32_t lane,
    uint32_t k,
    const uint16_t *__restrict__ s_a, // k active indices in SMEM (uniform across warp)
    uint32_t M,
    const uint32_t *__restrict__ d_single,
    const uint32_t *__restrict__ d_pair, // may be nullptr
    const int8_t   *__restrict__ d_l5d,
    const uint32_t *__restrict__ d_l5in_p4,
    const uint32_t *__restrict__ d_l5in_p8,
    const uint32_t *__restrict__ d_cl6_meta,
    const int8_t   *__restrict__ d_cl6g_i8,
    const int16_t  *__restrict__ d_cl6g_fb)
{
    if (k == 0u) {
        return (lane < 8u) ? c_D0[lane] : 0u;
    }
    if (k == 1u) {
        return (lane < 8u) ? __ldg(&d_single[(size_t)s_a[0] * 8u + lane]) : 0u;
    }
    if (k == 2u && d_pair != nullptr) {
        uint32_t a = s_a[0], b = s_a[1];
        if (a > b) { uint32_t t = a; a = b; b = t; }
        return (lane < 8u) ? __ldg(&d_pair[neb_pair_idx(a, b, M) * 8ull + lane]) : 0u;
    }
    if (k <= 4u) {
        const uint32_t a0 = s_a[0];
        const uint32_t a1 = s_a[1];
        const uint32_t a2 = (k >= 3u) ? (uint32_t)s_a[2] : 0u;
        const uint32_t a3 = (k >= 4u) ? (uint32_t)s_a[3] : 0u;
        return d_eval_kep1_warp_k234<SMALL_L2>(lane, k, a0, a1, a2, a3, d_l5d, d_l5in_p4, d_l5in_p8, d_cl6_meta, d_cl6g_i8, d_cl6g_fb);
    }

    // 5 <= k <= 16
    uint32_t acc = (lane < 8u) ? c_D0_L4[lane] : 0u;
    const uint32_t ng = (k + 3u) >> 2; // 2..4 groups of 4 samples

    uint32_t d_pack[4] = {0u, 0u, 0u, 0u};
    uint32_t d_any = 0u;
    for (uint32_t c = 0u; c < ng; ++c) {
        const uint32_t base = c * 4u;
        const uint32_t v0 = (base + 0u < k) ? (uint32_t)(uint8_t)__ldg(&d_l5d[(size_t)s_a[base + 0u] * 32u + lane]) : 0u;
        const uint32_t v1 = (base + 1u < k) ? (uint32_t)(uint8_t)__ldg(&d_l5d[(size_t)s_a[base + 1u] * 32u + lane]) : 0u;
        const uint32_t v2 = (base + 2u < k) ? (uint32_t)(uint8_t)__ldg(&d_l5d[(size_t)s_a[base + 2u] * 32u + lane]) : 0u;
        const uint32_t v3 = (base + 3u < k) ? (uint32_t)(uint8_t)__ldg(&d_l5d[(size_t)s_a[base + 3u] * 32u + lane]) : 0u;
        const uint32_t p = v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
        d_pack[c] = p;
        d_any |= p;
    }
    const uint32_t d_mask = __ballot_sync(0xFFFFFFFFu, d_any != 0u);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (!SMALL_L2) {
        (void)d_l5in_p8; (void)d_cl6_meta; (void)d_cl6g_i8;
        // Conv + L6 direct int16 on sm_80+ (!SMALL_L2)
        for (int w = 0; w < 44; ++w) {
            const int ci = w * 32 + (int)lane;
            int32_t s = 0;
            for (uint32_t i = 0u; i < k; ++i) s += (int32_t)__ldg(&d_cl6g_fb[(size_t)s_a[i] * CL6_STRIDE + (size_t)ci]);
            acc += (uint32_t)neb_clip256(s) ^ neb_conv_l6_kconst(ci);
        }
        if (lane < 16u) {
            const int ci = 1408 + (int)lane;
            int32_t s = 0;
            for (uint32_t i = 0u; i < k; ++i) s += (int32_t)__ldg(&d_cl6g_fb[(size_t)s_a[i] * CL6_STRIDE + (size_t)ci]);
            acc += (uint32_t)neb_clip256(s) ^ neb_conv_l6_kconst(ci);
        }
        if (d_mask) {
            const uint32_t o_cnt = (uint32_t)__popc(d_mask);
            const uint32_t o_sum = c_osum_popc(d_mask);
            acc -= o_cnt * (24u * (lane + 39595u) + 8832u) + o_sum * 18432u;
            for (int g = 0; g < 6; ++g) {
                int32_t xp0[4], xp1[4], xp2[4], xp3[4];
                const uint32_t off = c_l5in_p4_off((uint32_t)g, lane);
                for (uint32_t c = 0u; c < ng; ++c) {
                    const uint32_t base = c * 4u;
                    const uint32_t p0 = (base + 0u < k) ? __ldg(&d_l5in_p4[(size_t)s_a[base + 0u] * 192u + off]) : 0u;
                    const uint32_t p1 = (base + 1u < k) ? __ldg(&d_l5in_p4[(size_t)s_a[base + 1u] * 192u + off]) : 0u;
                    const uint32_t p2 = (base + 2u < k) ? __ldg(&d_l5in_p4[(size_t)s_a[base + 2u] * 192u + off]) : 0u;
                    const uint32_t p3 = (base + 3u < k) ? __ldg(&d_l5in_p4[(size_t)s_a[base + 3u] * 192u + off]) : 0u;
                    const uint32_t a01_lo = __byte_perm(p0, p1, 0x5140u);
                    const uint32_t a01_hi = __byte_perm(p0, p1, 0x7362u);
                    const uint32_t a23_lo = __byte_perm(p2, p3, 0x5140u);
                    const uint32_t a23_hi = __byte_perm(p2, p3, 0x7362u);
                    xp0[c] = (int32_t)__byte_perm(a01_lo, a23_lo, 0x5410u);
                    xp1[c] = (int32_t)__byte_perm(a01_lo, a23_lo, 0x7632u);
                    xp2[c] = (int32_t)__byte_perm(a01_hi, a23_hi, 0x5410u);
                    xp3[c] = (int32_t)__byte_perm(a01_hi, a23_hi, 0x7632u);
                }
                const uint32_t k_gbase = (uint32_t)(g * 128) + lane + 39595u;
                uint32_t m = d_mask;
                while (m) {
                    const uint32_t o = (uint32_t)(__ffs((int)m) - 1);
                    m &= m - 1u;
                    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    for (uint32_t c = 0u; c < ng; ++c) {
                        const int32_t dp = (int32_t)__shfl_sync(0xFFFFFFFFu, d_pack[c], (int)o);
                        s0 = __dp4a(dp, xp0[c], s0);
                        s1 = __dp4a(dp, xp1[c], s1);
                        s2 = __dp4a(dp, xp2[c], s2);
                        s3 = __dp4a(dp, xp3[c], s3);
                    }
                    const uint32_t K0 = o * 768u + k_gbase;
                    acc += ((uint32_t)neb_clip256(s0) ^ (K0       ));
                    acc += ((uint32_t)neb_clip256(s1) ^ (K0 + 32u ));
                    acc += ((uint32_t)neb_clip256(s2) ^ (K0 + 64u ));
                    acc += ((uint32_t)neb_clip256(s3) ^ (K0 + 96u ));
                }
            }
        }
    } else
#endif
    {
        (void)d_l5in_p4; (void)d_cl6_meta;
        // Conv + L6 (1424 weights) via Split-int8 + cold fallback on sm_75 / SMALL_L2
        for (int w = 0; w < 44; ++w) {
            const int ci = w * 32 + (int)lane;
            int32_t s = 0;
            for (uint32_t i = 0u; i < k; ++i) s += c_ld_cl6g_split(d_cl6g_i8, d_cl6g_fb, (size_t)s_a[i] * CL6_STRIDE + (size_t)ci);
            acc += (uint32_t)neb_clip256(s) ^ neb_conv_l6_kconst(ci);
        }
        if (lane < 16u) {
            const int ci = 1408 + (int)lane;
            int32_t s = 0;
            for (uint32_t i = 0u; i < k; ++i) s += c_ld_cl6g_split(d_cl6g_i8, d_cl6g_fb, (size_t)s_a[i] * CL6_STRIDE + (size_t)ci);
            acc += (uint32_t)neb_clip256(s) ^ neb_conv_l6_kconst(ci);
        }

        // Layer 4 (32 x 768 weights, WITH clip256 since k >= 5) using biased 4-bit d_l5in_p8
        if (d_mask) {
            const uint32_t o_cnt = (uint32_t)__popc(d_mask);
            const uint32_t o_sum = c_osum_popc(d_mask);
            acc -= o_cnt * (24u * (lane + 39595u) + 8832u) + o_sum * 18432u;

            for (int g = 0; g < 6; ++g) {
                const uint32_t g3 = (uint32_t)(g >> 1);
                const uint32_t sh = (uint32_t)((g & 1) * 4);
                const uint32_t off = c_l5in_p8_off(g3, lane);
                int32_t xp0[4], xp1[4], xp2[4], xp3[4];
                for (uint32_t c = 0u; c < ng; ++c) {
                    const uint32_t base = c * 4u;
                    const uint32_t p0 = (base + 0u < k) ? __ldg(&d_l5in_p8[(size_t)s_a[base + 0u] * 96u + off]) : 0x88888888u;
                    const uint32_t p1 = (base + 1u < k) ? __ldg(&d_l5in_p8[(size_t)s_a[base + 1u] * 96u + off]) : 0x88888888u;
                    const uint32_t p2 = (base + 2u < k) ? __ldg(&d_l5in_p8[(size_t)s_a[base + 2u] * 96u + off]) : 0x88888888u;
                    const uint32_t p3 = (base + 3u < k) ? __ldg(&d_l5in_p8[(size_t)s_a[base + 3u] * 96u + off]) : 0x88888888u;
                    const uint32_t u0 = (p0 >> sh) & 0x0F0F0F0Fu;
                    const uint32_t u1 = (p1 >> sh) & 0x0F0F0F0Fu;
                    const uint32_t u2 = (p2 >> sh) & 0x0F0F0F0Fu;
                    const uint32_t u3 = (p3 >> sh) & 0x0F0F0F0Fu;
                    const uint32_t a01_lo = __byte_perm(u0, u1, 0x5140u);
                    const uint32_t a01_hi = __byte_perm(u0, u1, 0x7362u);
                    const uint32_t a23_lo = __byte_perm(u2, u3, 0x5140u);
                    const uint32_t a23_hi = __byte_perm(u2, u3, 0x7362u);
                    xp0[c] = (int32_t)__byte_perm(a01_lo, a23_lo, 0x5410u);
                    xp1[c] = (int32_t)__byte_perm(a01_lo, a23_lo, 0x7632u);
                    xp2[c] = (int32_t)__byte_perm(a01_hi, a23_hi, 0x5410u);
                    xp3[c] = (int32_t)__byte_perm(a01_hi, a23_hi, 0x7632u);
                }
                const uint32_t k_gbase = (uint32_t)(g * 128) + lane + 39595u;
                uint32_t m = d_mask;
                while (m) {
                    const uint32_t o = (uint32_t)(__ffs((int)m) - 1);
                    m &= m - 1u;
                    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    for (uint32_t c = 0u; c < ng; ++c) {
                        const int32_t dp = (int32_t)__shfl_sync(0xFFFFFFFFu, d_pack[c], (int)o);
                        const int32_t bo = -8 * __dp4a(dp, 0x01010101, 0);
                        s0 = __dp4a(dp, xp0[c], s0 + bo);
                        s1 = __dp4a(dp, xp1[c], s1 + bo);
                        s2 = __dp4a(dp, xp2[c], s2 + bo);
                        s3 = __dp4a(dp, xp3[c], s3 + bo);
                    }
                    const uint32_t K0 = o * 768u + k_gbase;
                    acc += ((uint32_t)neb_clip256(s0) ^ (K0       ));
                    acc += ((uint32_t)neb_clip256(s1) ^ (K0 + 32u ));
                    acc += ((uint32_t)neb_clip256(s2) ^ (K0 + 64u ));
                    acc += ((uint32_t)neb_clip256(s3) ^ (K0 + 96u ));
                }
            }
        }
    }

    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    return acc;
}

// Ultra-fast Stage-1 ChaCha8 + 1-byte SMEM count filter (zero bit-shift, zero SELP, zero branches!)
// Uses IMAD FMA-pipe balance (c_add_fma) + 4-accumulator s0..s3 tree matching neb_tess_engine.cu!
template <uint32_t CTR>
__device__ __forceinline__ uint32_t c_chacha8_count_fma(
    const uint32_t k[8], uint32_t N, uint32_t s_base, uint32_t one)
{
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=CTR, x13=0u, x14=0u, x15=0u;
    #define CQR_P2(a,b,c,d) \
        a=c_add_s1_fma(a,b,one); d=c_rotr16(d^a); c=c_add_s1_c_fma(c,d,one); b=c_rotl12(b^c); \
        a=c_add_s1_fma(a,b,one); d=c_rotl8(d^a);  c=c_add_s1_c_fma(c,d,one); b=c_rotl7(b^c);
    #define CQR_P2Z(a,b,c,d) \
        a=c_add_s1_fma(a,b,one); d=c_rotr16(a);   c=c_add_s1_c_fma(c,d,one); b=c_rotl12(b^c); \
        a=c_add_s1_fma(a,b,one); d=c_rotl8(d^a);  c=c_add_s1_c_fma(c,d,one); b=c_rotl7(b^c);
    if constexpr (CTR == 0u) { CQR_P2Z(x0,x4,x8,x12); } else { CQR_P2(x0,x4,x8,x12); }
    CQR_P2Z(x1,x5,x9,x13); CQR_P2Z(x2,x6,x10,x14); CQR_P2Z(x3,x7,x11,x15);
    CQR_P2(x0,x5,x10,x15); CQR_P2(x1,x6,x11,x12);  CQR_P2(x2,x7,x8,x13); CQR_P2(x3,x4,x9,x14);
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        CQR_P2(x0,x4,x8,x12);  CQR_P2(x1,x5,x9,x13);  CQR_P2(x2,x6,x10,x14); CQR_P2(x3,x7,x11,x15);
        CQR_P2(x0,x5,x10,x15); CQR_P2(x1,x6,x11,x12); CQR_P2(x2,x7,x8,x13);  CQR_P2(x3,x4,x9,x14);
    }
    #undef CQR_P2
    #undef CQR_P2Z

    if constexpr (CTR != 0u) x12 = c_add_s1_fma(x12, CTR, one);
    auto ld_b = [&](uint32_t u) -> uint32_t {
        const uint32_t idx = __umulhi(u, N);
        uint32_t off, val;
        asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(off) : "r"(idx), "r"(one), "r"(s_base));
        asm("ld.shared.u8 %0, [%1];" : "=r"(val) : "r"(off));
        return val;
    };

    uint32_t s0 = ld_b(x12), s1 = ld_b(x13), s2 = ld_b(x14), s3 = ld_b(x15);
    auto acc4 = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) {
        s0 = c_add_s1_c_fma(s0, ld_b(u0), one);
        s1 = c_add_s1_c_fma(s1, ld_b(u1), one);
        s2 = c_add_s1_c_fma(s2, ld_b(u2), one);
        s3 = c_add_s1_c_fma(s3, ld_b(u3), one);
    };
    acc4(c_add_s1_fma(x0,0x61707865u,one), c_add_s1_fma(x1,0x3320646eu,one), c_add_s1_fma(x2,0x79622d32u,one), c_add_s1_fma(x3,0x6b206574u,one));
    acc4(c_add_s1_fma(x4,k[0],one),        c_add_s1_fma(x5,k[1],one),        c_add_s1_fma(x6,k[2],one),        c_add_s1_fma(x7,k[3],one));
    acc4(c_add_s1_fma(x8,k[4],one),        c_add_s1_fma(x9,k[5],one),        c_add_s1_fma(x10,k[6],one),       c_add_s1_fma(x11,k[7],one));
    return (s0 + s1) + (s2 + s3);
}

// Pure-SELP branchless streaming ChaCha8 + active index extractor (runs ONLY in drain_warp on passing 1.8%-6.5%!)
template <uint32_t CTR, int KMAX>
__device__ __forceinline__ uint32_t c_chacha8_extract_selp(
    const uint32_t k[8], uint32_t N, const uint32_t *__restrict__ d_bits, uint32_t one,
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3)
{
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=CTR, x13=0u, x14=0u, x15=0u;
    #define CQR_F(a,b,c,d) \
        a=c_add_fma(a,b,one); d=c_rotr16(d^a); c=c_add_s1_c_fma(c,d,one); b=c_rotl12(b^c); \
        a=c_add_fma(a,b,one); d=c_rotl8(d^a);  c=c_add_s1_c_fma(c,d,one); b=c_rotl7(b^c);
    #define CQR_FZ(a,b,c,d) \
        a=c_add_fma(a,b,one); d=c_rotr16(a);   c=c_add_s1_c_fma(c,d,one); b=c_rotl12(b^c); \
        a=c_add_fma(a,b,one); d=c_rotl8(d^a);  c=c_add_s1_c_fma(c,d,one); b=c_rotl7(b^c);
    if constexpr (CTR == 0u) { CQR_FZ(x0,x4,x8,x12); } else { CQR_F(x0,x4,x8,x12); }
    CQR_FZ(x1,x5,x9,x13); CQR_FZ(x2,x6,x10,x14); CQR_FZ(x3,x7,x11,x15);
    CQR_F(x0,x5,x10,x15); CQR_F(x1,x6,x11,x12);  CQR_F(x2,x7,x8,x13); CQR_F(x3,x4,x9,x14);
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        CQR_F(x0,x4,x8,x12);  CQR_F(x1,x5,x9,x13);  CQR_F(x2,x6,x10,x14); CQR_F(x3,x7,x11,x15);
        CQR_F(x0,x5,x10,x15); CQR_F(x1,x6,x11,x12); CQR_F(x2,x7,x8,x13);  CQR_F(x3,x4,x9,x14);
    }
    #undef CQR_F
    #undef CQR_FZ

    if (CTR) x12 = c_add_s1_c_fma(x12, CTR, one);
    x0  = c_add_fma(x0, 0x61707865u, one);      x1  = c_add_fma(x1, 0x3320646eu, one);
    x2  = c_add_fma(x2, 0x79622d32u, one);      x3  = c_add_fma(x3, 0x6b206574u, one);
    x4  = c_add_fma(x4, k[0], one);             x5  = c_add_fma(x5, k[1], one);
    x6  = c_add_s1_c_fma(x6, k[2], one);        x7  = c_add_s1_c_fma(x7, k[3], one);
    x8  = c_add_s1_c_fma(x8, k[4], one);        x9  = c_add_s1_c_fma(x9, k[5], one);
    x10 = c_add_s1_c_fma(x10, k[6], one);       x11 = c_add_s1_c_fma(x11, k[7], one);

    uint32_t cnt = 0u;
    #define SELP_CHK(uval) do { \
        const uint32_t _idx = __umulhi((uval), N); \
        const uint32_t _b = (__ldg(&d_bits[_idx >> 5]) >> (_idx & 31u)) & 1u; \
        if constexpr (KMAX >= 1) r0 = (_b && (cnt == 0u)) ? _idx : r0; \
        if constexpr (KMAX >= 2) r1 = (_b && (cnt == 1u)) ? _idx : r1; \
        if constexpr (KMAX >= 3) r2 = (_b && (cnt == 2u)) ? _idx : r2; \
        if constexpr (KMAX >= 4) r3 = (_b && (cnt == 3u)) ? _idx : r3; \
        cnt += _b; \
    } while (0)

    SELP_CHK(x12); SELP_CHK(x13); SELP_CHK(x14); SELP_CHK(x15);
    asm("" : "+r"(cnt));
    SELP_CHK(x0);  SELP_CHK(x1);  SELP_CHK(x2);  SELP_CHK(x3);
    asm("" : "+r"(cnt));
    SELP_CHK(x4);  SELP_CHK(x5);  SELP_CHK(x6);  SELP_CHK(x7);
    asm("" : "+r"(cnt));
    SELP_CHK(x8);  SELP_CHK(x9);  SELP_CHK(x10); SELP_CHK(x11);
    #undef SELP_CHK
    return cnt;
}

template <uint32_t CTR, int KMAX>
__device__ __forceinline__ uint32_t c_chacha8_extract_selp_rolled(
    const uint32_t k[8], uint32_t N, const uint32_t *__restrict__ d_bits, uint32_t one,
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3)
{
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=CTR, x13=0u, x14=0u, x15=0u;
    #define CQR_FR(a,b,c,d) \
        a=c_add_s1_fma(a,b,one); d=c_rotr16(d^a); c=c_add_s1_c_fma(c,d,one); b=c_rotl12(b^c); \
        a=c_add_s1_fma(a,b,one); d=c_rotl8(d^a);  c=c_add_s1_c_fma(c,d,one); b=c_rotl7(b^c);
    #define CQR_FZR(a,b,c,d) \
        a=c_add_s1_fma(a,b,one); d=c_rotr16(a);   c=c_add_s1_c_fma(c,d,one); b=c_rotl12(b^c); \
        a=c_add_s1_fma(a,b,one); d=c_rotl8(d^a);  c=c_add_s1_c_fma(c,d,one); b=c_rotl7(b^c);
    if constexpr (CTR == 0u) { CQR_FZR(x0,x4,x8,x12); } else { CQR_FR(x0,x4,x8,x12); }
    CQR_FZR(x1,x5,x9,x13); CQR_FZR(x2,x6,x10,x14); CQR_FZR(x3,x7,x11,x15);
    CQR_FR(x0,x5,x10,x15); CQR_FR(x1,x6,x11,x12);  CQR_FR(x2,x7,x8,x13); CQR_FR(x3,x4,x9,x14);
    #pragma unroll 1
    for (int r = 1; r < 4; ++r) {
        CQR_FR(x0,x4,x8,x12);  CQR_FR(x1,x5,x9,x13);  CQR_FR(x2,x6,x10,x14); CQR_FR(x3,x7,x11,x15);
        CQR_FR(x0,x5,x10,x15); CQR_FR(x1,x6,x11,x12); CQR_FR(x2,x7,x8,x13);  CQR_FR(x3,x4,x9,x14);
    }
    #undef CQR_FR
    #undef CQR_FZR

    if (CTR) x12 = c_add_s1_c_fma(x12, CTR, one);
    x0  = c_add_s1_fma(x0, 0x61707865u, one);   x1  = c_add_s1_fma(x1, 0x3320646eu, one);
    x2  = c_add_s1_fma(x2, 0x79622d32u, one);   x3  = c_add_s1_fma(x3, 0x6b206574u, one);
    x4  = c_add_s1_fma(x4, k[0], one);          x5  = c_add_s1_fma(x5, k[1], one);
    x6  = c_add_s1_c_fma(x6, k[2], one);        x7  = c_add_s1_c_fma(x7, k[3], one);
    x8  = c_add_s1_c_fma(x8, k[4], one);        x9  = c_add_s1_c_fma(x9, k[5], one);
    x10 = c_add_s1_c_fma(x10, k[6], one);       x11 = c_add_s1_c_fma(x11, k[7], one);

    uint32_t cnt = 0u;
    #define SELP_CHK2(uval) do { \
        const uint32_t _idx = __umulhi((uval), N); \
        const uint32_t _b = (__ldg(&d_bits[_idx >> 5]) >> (_idx & 31u)) & 1u; \
        if constexpr (KMAX >= 1) r0 = (_b && (cnt == 0u)) ? _idx : r0; \
        if constexpr (KMAX >= 2) r1 = (_b && (cnt == 1u)) ? _idx : r1; \
        if constexpr (KMAX >= 3) r2 = (_b && (cnt == 2u)) ? _idx : r2; \
        if constexpr (KMAX >= 4) r3 = (_b && (cnt == 3u)) ? _idx : r3; \
        cnt += _b; \
    } while (0)

    SELP_CHK2(x12); SELP_CHK2(x13); SELP_CHK2(x14); SELP_CHK2(x15);
    asm("" : "+r"(cnt));
    SELP_CHK2(x0);  SELP_CHK2(x1);  SELP_CHK2(x2);  SELP_CHK2(x3);
    asm("" : "+r"(cnt));
    SELP_CHK2(x4);  SELP_CHK2(x5);  SELP_CHK2(x6);  SELP_CHK2(x7);
    asm("" : "+r"(cnt));
    SELP_CHK2(x8);  SELP_CHK2(x9);  SELP_CHK2(x10); SELP_CHK2(x11);
    #undef SELP_CHK2
    return cnt;
}

template <uint32_t CTR, int KMAX>
__device__ __forceinline__ uint32_t c_chacha8_extract_selp_smem(
    const uint32_t k[8], uint32_t N, const uint8_t *__restrict__ s_b0, uint32_t one,
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3)
{
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=CTR, x13=0u, x14=0u, x15=0u;
    #define CQR_FS(a,b,c,d) \
        a=c_add_fma(a,b,one); d=c_rotr16(d^a); c=c_add_s1_c_fma(c,d,one); b=c_rotl12(b^c); \
        a=c_add_fma(a,b,one); d=c_rotl8(d^a);  c=c_add_s1_c_fma(c,d,one); b=c_rotl7(b^c);
    #define CQR_FZS(a,b,c,d) \
        a=c_add_fma(a,b,one); d=c_rotr16(a);   c=c_add_s1_c_fma(c,d,one); b=c_rotl12(b^c); \
        a=c_add_fma(a,b,one); d=c_rotl8(d^a);  c=c_add_s1_c_fma(c,d,one); b=c_rotl7(b^c);
    if constexpr (CTR == 0u) { CQR_FZS(x0,x4,x8,x12); } else { CQR_FS(x0,x4,x8,x12); }
    CQR_FZS(x1,x5,x9,x13); CQR_FZS(x2,x6,x10,x14); CQR_FZS(x3,x7,x11,x15);
    CQR_FS(x0,x5,x10,x15); CQR_FS(x1,x6,x11,x12);  CQR_FS(x2,x7,x8,x13); CQR_FS(x3,x4,x9,x14);
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        CQR_FS(x0,x4,x8,x12);  CQR_FS(x1,x5,x9,x13);  CQR_FS(x2,x6,x10,x14); CQR_FS(x3,x7,x11,x15);
        CQR_FS(x0,x5,x10,x15); CQR_FS(x1,x6,x11,x12); CQR_FS(x2,x7,x8,x13);  CQR_FS(x3,x4,x9,x14);
    }
    #undef CQR_FS
    #undef CQR_FZS

    if (CTR) x12 = c_add_s1_c_fma(x12, CTR, one);
    x0  = c_add_fma(x0, 0x61707865u, one);      x1  = c_add_fma(x1, 0x3320646eu, one);
    x2  = c_add_fma(x2, 0x79622d32u, one);      x3  = c_add_fma(x3, 0x6b206574u, one);
    x4  = c_add_fma(x4, k[0], one);             x5  = c_add_fma(x5, k[1], one);
    x6  = c_add_s1_c_fma(x6, k[2], one);        x7  = c_add_s1_c_fma(x7, k[3], one);
    x8  = c_add_s1_c_fma(x8, k[4], one);        x9  = c_add_s1_c_fma(x9, k[5], one);
    x10 = c_add_s1_c_fma(x10, k[6], one);       x11 = c_add_s1_c_fma(x11, k[7], one);

    uint32_t cnt = 0u;
    #define SELP_SM(uval) do { \
        const uint32_t _idx = __umulhi((uval), N); \
        const uint32_t _b = (uint32_t)s_b0[_idx]; \
        if constexpr (KMAX >= 1) r0 = (_b && (cnt == 0u)) ? _idx : r0; \
        if constexpr (KMAX >= 2) r1 = (_b && (cnt == 1u)) ? _idx : r1; \
        if constexpr (KMAX >= 3) r2 = (_b && (cnt == 2u)) ? _idx : r2; \
        if constexpr (KMAX >= 4) r3 = (_b && (cnt == 3u)) ? _idx : r3; \
        cnt += _b; \
    } while (0)

    SELP_SM(x12); SELP_SM(x13); SELP_SM(x14); SELP_SM(x15);
    asm("" : "+r"(cnt));
    SELP_SM(x0);  SELP_SM(x1);  SELP_SM(x2);  SELP_SM(x3);
    asm("" : "+r"(cnt));
    SELP_SM(x4);  SELP_SM(x5);  SELP_SM(x6);  SELP_SM(x7);
    asm("" : "+r"(cnt));
    SELP_SM(x8);  SELP_SM(x9);  SELP_SM(x10); SELP_SM(x11);
    #undef SELP_SM
    return cnt;
}

template <uint32_t CTR>
__device__ __forceinline__ void c_chacha8_s1_block(
    const uint32_t k[8], uint32_t one, uint32_t y[16])
{
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=CTR, x13=0u, x14=0u, x15=0u;
    #define CQR_LZ(a,b,c,d) \
        a=c_add_s1_fma(a,b,one); d=c_rotr16(d^a); c=c_add_s1_c_fma(c,d,one); b=c_rotl12(b^c); \
        a=c_add_s1_fma(a,b,one); d=c_rotl8(d^a);  c=c_add_s1_c_fma(c,d,one); b=c_rotl7(b^c);
    #define CQR_LZZ(a,b,c,d) \
        a=c_add_s1_fma(a,b,one); d=c_rotr16(a);   c=c_add_s1_c_fma(c,d,one); b=c_rotl12(b^c); \
        a=c_add_s1_fma(a,b,one); d=c_rotl8(d^a);  c=c_add_s1_c_fma(c,d,one); b=c_rotl7(b^c);
    if constexpr (CTR == 0u) { CQR_LZZ(x0,x4,x8,x12); } else { CQR_LZ(x0,x4,x8,x12); }
    CQR_LZZ(x1,x5,x9,x13); CQR_LZZ(x2,x6,x10,x14); CQR_LZZ(x3,x7,x11,x15);
    CQR_LZ(x0,x5,x10,x15); CQR_LZ(x1,x6,x11,x12);  CQR_LZ(x2,x7,x8,x13); CQR_LZ(x3,x4,x9,x14);
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        CQR_LZ(x0,x4,x8,x12);  CQR_LZ(x1,x5,x9,x13);  CQR_LZ(x2,x6,x10,x14); CQR_LZ(x3,x7,x11,x15);
        CQR_LZ(x0,x5,x10,x15); CQR_LZ(x1,x6,x11,x12); CQR_LZ(x2,x7,x8,x13);  CQR_LZ(x3,x4,x9,x14);
    }
    #undef CQR_LZ
    #undef CQR_LZZ

    if constexpr (CTR != 0u) x12 = c_add_s1_fma(x12, CTR, one);
    y[0]  = c_add_s1_fma(x0,  0x61707865u, one);
    y[1]  = c_add_s1_fma(x1,  0x3320646eu, one);
    y[2]  = c_add_s1_fma(x2,  0x79622d32u, one);
    y[3]  = c_add_s1_fma(x3,  0x6b206574u, one);
    y[4]  = c_add_s1_fma(x4,  k[0], one);
    y[5]  = c_add_s1_fma(x5,  k[1], one);
    y[6]  = c_add_s1_fma(x6,  k[2], one);
    y[7]  = c_add_s1_fma(x7,  k[3], one);
    y[8]  = c_add_s1_fma(x8,  k[4], one);
    y[9]  = c_add_s1_fma(x9,  k[5], one);
    y[10] = c_add_s1_fma(x10, k[6], one);
    y[11] = c_add_s1_fma(x11, k[7], one);
    y[12] = x12; y[13] = x13; y[14] = x14; y[15] = x15;
}

template <uint32_t CTR>
__device__ __forceinline__ uint32_t c_chacha8_count_s1_zerooff(
    const uint32_t k[8], uint32_t N, const uint8_t *__restrict__ s_b0, uint32_t one)
{
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=CTR, x13=0u, x14=0u, x15=0u;
    #define CQR_LZ(a,b,c,d) \
        a=c_add_s1_fma(a,b,one); d=c_rotr16(d^a); c=c_add_s1_c_fma(c,d,one); b=c_rotl12(b^c); \
        a=c_add_s1_fma(a,b,one); d=c_rotl8(d^a);  c=c_add_s1_c_fma(c,d,one); b=c_rotl7(b^c);
    #define CQR_LZZ(a,b,c,d) \
        a=c_add_s1_fma(a,b,one); d=c_rotr16(a);   c=c_add_s1_c_fma(c,d,one); b=c_rotl12(b^c); \
        a=c_add_s1_fma(a,b,one); d=c_rotl8(d^a);  c=c_add_s1_c_fma(c,d,one); b=c_rotl7(b^c);
    if constexpr (CTR == 0u) { CQR_LZZ(x0,x4,x8,x12); } else { CQR_LZ(x0,x4,x8,x12); }
    CQR_LZZ(x1,x5,x9,x13); CQR_LZZ(x2,x6,x10,x14); CQR_LZZ(x3,x7,x11,x15);
    CQR_LZ(x0,x5,x10,x15); CQR_LZ(x1,x6,x11,x12);  CQR_LZ(x2,x7,x8,x13); CQR_LZ(x3,x4,x9,x14);
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        CQR_LZ(x0,x4,x8,x12);  CQR_LZ(x1,x5,x9,x13);  CQR_LZ(x2,x6,x10,x14); CQR_LZ(x3,x7,x11,x15);
        CQR_LZ(x0,x5,x10,x15); CQR_LZ(x1,x6,x11,x12); CQR_LZ(x2,x7,x8,x13);  CQR_LZ(x3,x4,x9,x14);
    }
    #undef CQR_LZ
    #undef CQR_LZZ

    if constexpr (CTR != 0u) x12 = c_add_s1_fma(x12, CTR, one);
    // Convert s_b0 once so s_dyn@0 (lut23) and s_dyn@0x400 (combined_filter) fold into LDS.U8 [idx + imm]
    const uint32_t s_base = (uint32_t)__cvta_generic_to_shared(s_b0);
    auto ld_b = [&](uint32_t u) -> uint32_t {
        uint32_t idx, val;
        asm("mul.hi.u32 %0, %1, %2;" : "=r"(idx) : "r"(u), "r"(N));
        asm("ld.shared.u8 %0, [%1];" : "=r"(val) : "r"(s_base + idx) : "memory");
        return val;
    };

    const uint32_t t0   = ld_b(x12) + ld_b(x13) + ld_b(x14);
    const uint32_t b15  = ld_b(x15);
    const uint32_t t1   = ld_b(c_add_s1_fma(x0,0x61707865u,one)) + ld_b(c_add_s1_fma(x1,0x3320646eu,one)) + ld_b(c_add_s1_fma(x2,0x79622d32u,one));
    const uint32_t t2   = ld_b(c_add_s1_fma(x3,0x6b206574u,one)) + ld_b(c_add_s1_fma(x4,k[0],one))        + ld_b(c_add_s1_fma(x5,k[1],one));
    const uint32_t s012 = t0 + t1 + t2;
    const uint32_t t3   = ld_b(c_add_s1_fma(x6,k[2],one))        + ld_b(c_add_s1_fma(x7,k[3],one))        + ld_b(c_add_s1_fma(x8,k[4],one));
    const uint32_t t4   = ld_b(c_add_s1_fma(x9,k[5],one))        + ld_b(c_add_s1_fma(x10,k[6],one))       + ld_b(c_add_s1_fma(x11,k[7],one));
    return s012 + (t3 + t4 + b15);
}

// ============================================================================
// STAGE 1 (P13A): 64-Reg 4 blk/SM + Zero-Offset SMEM + __noinline__ Warp Drain
// ============================================================================
#define NEB_STAGE1_LB(FUSED) __launch_bounds__(256, 4)

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define NEB_S1_DRAIN_NOINLINE __noinline__
#else
#define NEB_S1_DRAIN_NOINLINE __forceinline__
#endif

enum CombS1Mode : int {
    S1_FUSED_K11    = 0,
    S1_LUT_K2_K2    = 1,
    S1_IE2_K3       = 2,
    S1_SPLIT_K4     = 3,
    S1_FALLBACK_K4  = 4,
    S1_CROSS_L      = 5,
    S1_HYBRID_K2_K4 = 6,
    S1_FUSED_LUT23  = 7,
    S1_LUT_K2_K3    = 8,
    S1_HYBRID_K3_K3 = 9,
    S1_IE3_M0_LUT3  = 10,
    S1_HYBRID_K4_K3 = 11,
    S1_CROSS_43     = 12
};

template <int K0_MAX, int K1_MAX, int S1_MODE, bool SLOT0_FIRST, bool SMALL_L2 = false>
static __device__ __forceinline__ CandJob c_stage1_eval_cand(
    uint32_t nonce,
    uint32_t k0_hint,
    uint32_t qidx,
    uint32_t k_one,
    uint32_t &out_qid)
{
    uint32_t key[8];
    c_b3_header_key_s1(c_pre, nonce, key, k_one);

    uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
    uint32_t k0 = 0u, k1 = 0u;
    uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
    uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
    bool pass_both = false;
    static constexpr bool USE_TRIPLE1 = (S1_MODE == S1_FUSED_LUT23 || S1_MODE == S1_LUT_K2_K3 || S1_MODE == S1_HYBRID_K3_K3 || S1_MODE == S1_IE3_M0_LUT3 || S1_MODE == S1_HYBRID_K4_K3 || S1_MODE == S1_CROSS_43);
    out_qid = 0u;

    if constexpr (S1_MODE == S1_CROSS_L) {
        // Cross-L zero-waste drain: k0_hint (0..4) selects exact k1_allow (4 if k0<=2 else 2) BEFORE CC8<1>!
        const uint32_t k1_allow = (k0_hint <= 2u) ? 4u : 2u;
        k1 = c_chacha8_extract_selp<1u, 4>(key, c_s1.N1, c_s1.d_bits1, k_one, r0, r1, r2, r3);
        if (k1 <= k1_allow) {
            if (k1 >= 1u) c0 = (uint32_t)__ldg(&c_s1.d_aid1[r0]);
            if (k1 >= 2u) c1 = (uint32_t)__ldg(&c_s1.d_aid1[r1]);
            if (k1 >= 3u) c2 = (uint32_t)__ldg(&c_s1.d_aid1[r2]);
            if (k1 >= 4u) c3 = (uint32_t)__ldg(&c_s1.d_aid1[r3]);
            k0 = c_chacha8_extract_selp<0u, 4>(key, c_s1.N0, c_s1.d_bits0, k_one, r0, r1, r2, r3);
            if (k0 <= 4u && ((k0 <= 2u && k1 <= 4u) || k1 <= 2u)) {
                if (k0 >= 1u) b0 = (uint32_t)__ldg(&c_s1.d_aid0[r0]);
                if (k0 >= 2u) b1 = (uint32_t)__ldg(&c_s1.d_aid0[r1]);
                if (k0 >= 3u) b2 = (uint32_t)__ldg(&c_s1.d_aid0[r2]);
                if (k0 >= 4u) b3 = (uint32_t)__ldg(&c_s1.d_aid0[r3]);
                pass_both = true;
            }
        }
    } else if constexpr (S1_MODE == S1_CROSS_43) {
        // Cross-43 zero-waste drain: compact c01/c23 + cov bit into k1 BEFORE CC8<0> to keep <=64r, 0 B spill!
        const uint32_t k1_allow = (k0_hint <= 2u) ? 4u : 3u;
        k1 = c_chacha8_extract_selp<1u, 4>(key, c_s1.N1, c_s1.d_bits1, k_one, r0, r1, r2, r3);
        bool ok1 = (k1 <= k1_allow);
        bool t1_cov = (k1 <= 2u);
        if (ok1) {
            uint32_t l0 = (k1 >= 1u) ? (uint32_t)__ldg(&c_s1.d_aid1[r0]) : 0u;
            uint32_t l1 = (k1 >= 2u) ? (uint32_t)__ldg(&c_s1.d_aid1[r1]) : 0u;
            uint32_t l2 = (k1 >= 3u) ? (uint32_t)__ldg(&c_s1.d_aid1[r2]) : 0u;
            uint32_t l3 = (k1 >= 4u) ? (uint32_t)__ldg(&c_s1.d_aid1[r3]) : 0u;
            if (k1 == 3u) {
                if (l0 > l1) { uint32_t t = l0; l0 = l1; l1 = t; }
                if (l1 > l2) { uint32_t t = l1; l1 = l2; l2 = t; }
                if (l0 > l1) { uint32_t t = l0; l0 = l1; l1 = t; }
                t1_cov = (l2 < c_s1.R1 && l0 != l1 && l1 != l2);
                if (!t1_cov && k0_hint > 2u) ok1 = false;
            }
            c0 = l0 | (l1 << 16); // c0 holds packed c01
            c1 = l2 | (l3 << 16); // c1 holds packed c23
            if (t1_cov) k1 |= 0x80000000u;
        }
        if (ok1) {
            k0 = c_chacha8_extract_selp<0u, 4>(key, c_s1.N0, c_s1.d_bits0, k_one, r0, r1, r2, r3);
            const bool cov = (k1 >> 31) != 0u;
            bool ok0 = (k0 <= 4u) && ((k0 <= 2u) || cov);
            if (ok0) {
                if (k0 >= 1u) b0 = (uint32_t)__ldg(&c_s1.d_aid0[r0]);
                if (k0 >= 2u) b1 = (uint32_t)__ldg(&c_s1.d_aid0[r1]);
                if (k0 >= 3u) b2 = (uint32_t)__ldg(&c_s1.d_aid0[r2]);
                if (k0 >= 4u) b3 = (uint32_t)__ldg(&c_s1.d_aid0[r3]);
                if (k0 == 3u && c_s1.m3_ov_max < 32u) {
                    const uint32_t d0 = __ldg(&c_s1.d_d5m0[b0]);
                    const uint32_t d1 = __ldg(&c_s1.d_d5m0[b1]);
                    const uint32_t d2 = __ldg(&c_s1.d_d5m0[b2]);
                    const uint32_t m_ov = (d0 & d1) | (d0 & d2) | (d1 & d2);
                    if ((uint32_t)__popc(m_ov) > c_s1.m3_ov_max) ok0 = false;
                } else if (k0 == 4u && c_s1.m4_ov_max < 32u) {
                    const uint32_t d0 = __ldg(&c_s1.d_d5m0[b0]);
                    const uint32_t d1 = __ldg(&c_s1.d_d5m0[b1]);
                    const uint32_t d2 = __ldg(&c_s1.d_d5m0[b2]);
                    const uint32_t d3 = __ldg(&c_s1.d_d5m0[b3]);
                    const uint32_t p0 = d0 ^ d1, a0 = d0 & d1;
                    const uint32_t p1 = d2 ^ d3, a1 = d2 & d3;
                    const uint32_t m_ov = a0 | a1 | (p0 & p1);
                    if ((uint32_t)__popc(m_ov) > c_s1.m4_ov_max) ok0 = false;
                }
                pass_both = ok0;
            }
        }
    } else if constexpr (S1_MODE == S1_HYBRID_K2_K4) {
        (void)k0_hint;
        k1 = c_chacha8_extract_selp<1u, 4>(key, c_s1.N1, c_s1.d_bits1, k_one, r0, r1, r2, r3);
        if (k1 <= 4u) {
            if (k1 >= 1u) c0 = (uint32_t)__ldg(&c_s1.d_aid1[r0]);
            if (k1 >= 2u) c1 = (uint32_t)__ldg(&c_s1.d_aid1[r1]);
            if (k1 >= 3u) c2 = (uint32_t)__ldg(&c_s1.d_aid1[r2]);
            if (k1 >= 4u) c3 = (uint32_t)__ldg(&c_s1.d_aid1[r3]);
            k0 = c_chacha8_extract_selp<0u, 2>(key, c_s1.N0, c_s1.d_bits0, k_one, r0, r1, r2, r3);
            if (k0 <= 2u) {
                if (k0 >= 1u) b0 = (uint32_t)__ldg(&c_s1.d_aid0[r0]);
                if (k0 >= 2u) b1 = (uint32_t)__ldg(&c_s1.d_aid0[r1]);
                pass_both = true;
            }
        }
    } else if constexpr (SLOT0_FIRST && (S1_MODE != S1_IE2_K3)) {
        (void)k0_hint;
        // Slot 0 already passed in outer loop -> check Slot 1 FIRST (including c0<c1<c2<R1 for USE_TRIPLE1)!
        k1 = c_chacha8_extract_selp<1u, K1_MAX>(key, c_s1.N1, c_s1.d_bits1, k_one, r0, r1, r2, r3);
        bool ok1 = (k1 <= (uint32_t)K1_MAX);
        if (ok1) {
            if (k1 >= 1u) c0 = (uint32_t)__ldg(&c_s1.d_aid1[r0]);
            if (k1 >= 2u) c1 = (uint32_t)__ldg(&c_s1.d_aid1[r1]);
            if constexpr (USE_TRIPLE1) {
                if (k1 == 3u) {
                    c2 = (uint32_t)__ldg(&c_s1.d_aid1[r2]);
                    if (c0 > c1) { uint32_t t = c0; c0 = c1; c1 = t; }
                    if (c1 > c2) { uint32_t t = c1; c1 = c2; c2 = t; }
                    if (c0 > c1) { uint32_t t = c0; c0 = c1; c1 = t; }
                    if (c2 >= c_s1.R1 || c0 == c1 || c1 == c2) ok1 = false;
                }
            }
        }
        if (ok1) {
            k0 = c_chacha8_extract_selp<0u, K0_MAX>(key, c_s1.N0, c_s1.d_bits0, k_one, r0, r1, r2, r3);
            bool ok0 = (k0 <= (uint32_t)K0_MAX);
            if (ok0) {
                if (k0 >= 1u) b0 = (uint32_t)__ldg(&c_s1.d_aid0[r0]);
                if (k0 >= 2u) b1 = (uint32_t)__ldg(&c_s1.d_aid0[r1]);
                if constexpr (K0_MAX >= 3) if (k0 >= 3u) b2 = (uint32_t)__ldg(&c_s1.d_aid0[r2]);
                if constexpr (K0_MAX >= 4) if (k0 >= 4u) b3 = (uint32_t)__ldg(&c_s1.d_aid0[r3]);
                if constexpr (S1_MODE == S1_IE3_M0_LUT3) {
                    if (k0 == 3u) {
                        if ((__ldg(&c_s1.d_d5m0[b0]) & __ldg(&c_s1.d_d5m0[b1]) & __ldg(&c_s1.d_d5m0[b2])) != 0u) ok0 = false;
                    }
                } else if constexpr (S1_MODE == S1_HYBRID_K3_K3 || S1_MODE == S1_HYBRID_K4_K3) {
                    if (k0 == 3u && c_s1.m3_ov_max < 32u) {
                        const uint32_t d0 = __ldg(&c_s1.d_d5m0[b0]);
                        const uint32_t d1 = __ldg(&c_s1.d_d5m0[b1]);
                        const uint32_t d2 = __ldg(&c_s1.d_d5m0[b2]);
                        const uint32_t m_ov = (d0 & d1) | (d0 & d2) | (d1 & d2);
                        if ((uint32_t)__popc(m_ov) > c_s1.m3_ov_max) ok0 = false;
                    } else if constexpr (S1_MODE == S1_HYBRID_K4_K3) {
                        if (k0 == 4u && c_s1.m4_ov_max < 32u) {
                            const uint32_t d0 = __ldg(&c_s1.d_d5m0[b0]);
                            const uint32_t d1 = __ldg(&c_s1.d_d5m0[b1]);
                            const uint32_t d2 = __ldg(&c_s1.d_d5m0[b2]);
                            const uint32_t d3 = __ldg(&c_s1.d_d5m0[b3]);
                            const uint32_t p0 = d0 ^ d1, a0 = d0 & d1;
                            const uint32_t p1 = d2 ^ d3, a1 = d2 & d3;
                            const uint32_t m_ov = a0 | a1 | (p0 & p1);
                            if ((uint32_t)__popc(m_ov) > c_s1.m4_ov_max) ok0 = false;
                        }
                    }
                }
                pass_both = ok0;
            }
        }
    } else if constexpr (SLOT0_FIRST && (S1_MODE == S1_IE2_K3)) {
        (void)k0_hint;
        // IE2_K3: Filter k0==3 via d_d5m0 BEFORE running Slot 1 ChaCha8<1> extraction.
        k0 = c_chacha8_extract_selp<0u, K0_MAX>(key, c_s1.N0, c_s1.d_bits0, k_one, r0, r1, r2, r3);
        bool ok0 = (k0 <= (uint32_t)K0_MAX);
        if (ok0) {
            if (k0 >= 1u) b0 = (uint32_t)__ldg(&c_s1.d_aid0[r0]);
            if (k0 >= 2u) b1 = (uint32_t)__ldg(&c_s1.d_aid0[r1]);
            if (k0 >= 3u) b2 = (uint32_t)__ldg(&c_s1.d_aid0[r2]);
            if (k0 == 3u) {
                const uint32_t m_all3 = __ldg(&c_s1.d_d5m0[b0]) & __ldg(&c_s1.d_d5m0[b1]) & __ldg(&c_s1.d_d5m0[b2]);
                if ((uint32_t)__popc(m_all3) > c_s1.m3_max) ok0 = false;
            }
        }
        if (ok0) {
            k1 = c_chacha8_extract_selp<1u, K1_MAX>(key, c_s1.N1, c_s1.d_bits1, k_one, r0, r1, r2, r3);
            if (k1 <= (uint32_t)K1_MAX) {
                if (k1 >= 1u) c0 = (uint32_t)__ldg(&c_s1.d_aid1[r0]);
                if (k1 >= 2u) c1 = (uint32_t)__ldg(&c_s1.d_aid1[r1]);
                pass_both = true;
            }
        }
    } else {
        (void)k0_hint;
        k1 = c_chacha8_extract_selp<1u, K1_MAX>(key, c_s1.N1, c_s1.d_bits1, k_one, r0, r1, r2, r3);
        bool ok1 = (k1 <= (uint32_t)K1_MAX);
        if (ok1) {
            if (k1 >= 1u) c0 = (uint32_t)__ldg(&c_s1.d_aid1[r0]);
            if (k1 >= 2u) c1 = (uint32_t)__ldg(&c_s1.d_aid1[r1]);
            if constexpr (USE_TRIPLE1) {
                if (k1 == 3u) {
                    c2 = (uint32_t)__ldg(&c_s1.d_aid1[r2]);
                    if (c0 > c1) { uint32_t t = c0; c0 = c1; c1 = t; }
                    if (c1 > c2) { uint32_t t = c1; c1 = c2; c2 = t; }
                    if (c0 > c1) { uint32_t t = c0; c0 = c1; c1 = t; }
                    if (c2 >= c_s1.R1 || c0 == c1 || c1 == c2) ok1 = false;
                }
            }
        }
        if (ok1) {
            k0 = c_chacha8_extract_selp<0u, K0_MAX>(key, c_s1.N0, c_s1.d_bits0, k_one, r0, r1, r2, r3);
            bool ok0 = (k0 <= (uint32_t)K0_MAX);
            if (ok0) {
                if (k0 >= 1u) b0 = (uint32_t)__ldg(&c_s1.d_aid0[r0]);
                if (k0 >= 2u) b1 = (uint32_t)__ldg(&c_s1.d_aid0[r1]);
                if constexpr (K0_MAX >= 3) if (k0 >= 3u) b2 = (uint32_t)__ldg(&c_s1.d_aid0[r2]);
                if constexpr (K0_MAX >= 4) if (k0 >= 4u) b3 = (uint32_t)__ldg(&c_s1.d_aid0[r3]);
                if constexpr (S1_MODE == S1_IE2_K3) {
                    if (k0 == 3u) {
                        const uint32_t m_all3 = __ldg(&c_s1.d_d5m0[b0]) & __ldg(&c_s1.d_d5m0[b1]) & __ldg(&c_s1.d_d5m0[b2]);
                        if ((uint32_t)__popc(m_all3) > c_s1.m3_max) ok0 = false;
                    }
                } else if constexpr (S1_MODE == S1_HYBRID_K3_K3 || S1_MODE == S1_HYBRID_K4_K3) {
                    if (k0 == 3u && c_s1.m3_ov_max < 32u) {
                        const uint32_t d0 = __ldg(&c_s1.d_d5m0[b0]);
                        const uint32_t d1 = __ldg(&c_s1.d_d5m0[b1]);
                        const uint32_t d2 = __ldg(&c_s1.d_d5m0[b2]);
                        const uint32_t m_ov = (d0 & d1) | (d0 & d2) | (d1 & d2);
                        if ((uint32_t)__popc(m_ov) > c_s1.m3_ov_max) ok0 = false;
                    } else if constexpr (S1_MODE == S1_HYBRID_K4_K3) {
                        if (k0 == 4u && c_s1.m4_ov_max < 32u) {
                            const uint32_t d0 = __ldg(&c_s1.d_d5m0[b0]);
                            const uint32_t d1 = __ldg(&c_s1.d_d5m0[b1]);
                            const uint32_t d2 = __ldg(&c_s1.d_d5m0[b2]);
                            const uint32_t d3 = __ldg(&c_s1.d_d5m0[b3]);
                            const uint32_t p0 = d0 ^ d1, a0 = d0 & d1;
                            const uint32_t p1 = d2 ^ d3, a1 = d2 & d3;
                            const uint32_t m_ov = a0 | a1 | (p0 & p1);
                            if ((uint32_t)__popc(m_ov) > c_s1.m4_ov_max) ok0 = false;
                        }
                    }
                }
            }
            pass_both = ok0;
        }
    }

    if constexpr (S1_MODE == S1_FUSED_K11) {
        if (pass_both) {
            uint32_t dig0[8], dig1[8];
            if (k0 == 0u) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) dig0[j] = c_D0[j];
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) dig0[j] = __ldg(&c_s1.d_single0[(size_t)b0 * 8u + j]);
            }
            if (k1 == 0u) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) dig1[j] = c_D0[j];
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) dig1[j] = __ldg(&c_s1.d_single1[(size_t)c0 * 8u + j]);
            }
            if (c_b3_combined_le_fast_s1(dig0, dig1, key, k_one)) {
                c_record_hit(nonce, c_s1.d_hits[qidx], c_s1.max_hits);
            }
        }
        return CandJob{nonce, 0u, 0u, pass_both ? 0u : 0xFFFFFFFFu};
    } else if constexpr (S1_MODE == S1_FUSED_LUT23) {
        if (pass_both) {
            uint32_t dig0[8], dig1[8];
            if (k0 == 0u) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) dig0[j] = c_D0[j];
            } else if (k0 == 1u) {
                const uint4 *sp = reinterpret_cast<const uint4*>(&c_s1.d_single0[(size_t)b0 * 8u]);
                const uint4 v0 = __ldg(&sp[0]), v1 = __ldg(&sp[1]);
                dig0[0]=v0.x; dig0[1]=v0.y; dig0[2]=v0.z; dig0[3]=v0.w;
                dig0[4]=v1.x; dig0[5]=v1.y; dig0[6]=v1.z; dig0[7]=v1.w;
            } else {
                if (b0 > b1) { uint32_t t = b0; b0 = b1; b1 = t; }
                c_ld_pair0_32B_p5(&c_s1.d_pair0[neb_pair_idx(b0, b1, c_s1.M0) * 8ull], dig0);
            }
            if (k1 == 0u) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) dig1[j] = c_D0[j];
            } else if (k1 == 1u) {
                const uint4 *sp = reinterpret_cast<const uint4*>(&c_s1.d_single1[(size_t)c0 * 8u]);
                const uint4 v0 = __ldg(&sp[0]), v1 = __ldg(&sp[1]);
                dig1[0]=v0.x; dig1[1]=v0.y; dig1[2]=v0.z; dig1[3]=v0.w;
                dig1[4]=v1.x; dig1[5]=v1.y; dig1[6]=v1.z; dig1[7]=v1.w;
            } else if (k1 == 2u) {
                if (c0 > c1) { uint32_t t = c0; c0 = c1; c1 = t; }
                const uint4 *pp = reinterpret_cast<const uint4*>(&c_s1.d_pair1[neb_pair_idx(c0, c1, c_s1.M1) * 8ull]);
                const uint4 v0 = c_ld_pair1_v4<SMALL_L2>(&pp[0]), v1 = c_ld_pair1_v4<SMALL_L2>(&pp[1]);
                dig1[0]=v0.x; dig1[1]=v0.y; dig1[2]=v0.z; dig1[3]=v0.w;
                dig1[4]=v1.x; dig1[5]=v1.y; dig1[6]=v1.z; dig1[7]=v1.w;
            } else {
                c_ld_pair0_32B_p5(&c_s1.d_triple1[neb_triple_idx(c0, c1, c2) * 8ull], dig1);
            }
            if (c_b3_combined_le_fast_s1(dig0, dig1, key, k_one)) {
                c_record_hit(nonce, c_s1.d_hits[qidx], c_s1.max_hits);
            }
        }
        return CandJob{nonce, 0u, 0u, pass_both ? 0u : 0xFFFFFFFFu};
    } else {
        (void)qidx;
        if (!pass_both) return CandJob{nonce, 0u, 0u, 0xFFFFFFFFu};

        if constexpr (S1_MODE == S1_CROSS_43) {
            const bool cov = (k1 >> 31) != 0u;
            const uint32_t k1v = k1 & 7u;
            const uint32_t c01 = c0;
            const uint32_t c23 = c1;
            if (k0 <= 2u && !cov) {
                out_qid = (k1v == 3u) ? 4u : 5u;
                return CandJob{
                    nonce,
                    c01,
                    c23,
                    (b0 & 0x1FFFu) | ((b1 & 0x1FFFu) << 13) | (k1v << 26) | (k0 << 29)
                };
            } else if (k0 == 4u) {
                out_qid = 3u;
                return CandJob{
                    nonce,
                    (b0 & 0x1FFFu) | ((b1 & 0x1FFFu) << 13) | ((b3 & 0x3Fu) << 26),
                    (b2 & 0x1FFFu) | ((c23 & 0x1FFFu) << 13) | (((b3 >> 6) & 0x3Fu) << 26),
                    (c01 & 0x1FFFu) | (((c01 >> 16) & 0x1FFFu) << 13) | (4u << 26) | ((k1v & 3u) << 29) | (((b3 >> 12) & 1u) << 31)
                };
            } else {
                out_qid = (k0 <= 2u) ? 1u : 2u;
                return CandJob{
                    nonce,
                    b0 | (b1 << 16),
                    (b2 & 0xFFFFu) | ((c23 & 0x1FFFu) << 16),
                    (c01 & 0x1FFFu) | (((c01 >> 16) & 0x1FFFu) << 13) | (k0 << 26) | (k1v << 29)
                };
            }
        }
        if constexpr (S1_MODE == S1_CROSS_L || S1_MODE == S1_HYBRID_K2_K4) {
            if (k0 <= 2u && k1 >= 3u) {
                // SWAP_SLOTS packing: a0_01/a0_23 = Slot 1 eval indices (c0..c3), a1_k = Slot 0 LUT (b0,b1,k1,k0) + bit31 swap flag
                return CandJob{
                    nonce,
                    c0 | (c1 << 16),
                    c2 | (c3 << 16),
                    (b0 & 0x1FFFu) | ((b1 & 0x1FFFu) << 13) | (k1 << 26) | (k0 << 29) | 0x80000000u
                };
            }
        }
        if constexpr (S1_MODE == S1_HYBRID_K4_K3) {
            if (k0 == 4u) {
                return CandJob{
                    nonce,
                    (b0 & 0x1FFFu) | ((b1 & 0x1FFFu) << 13) | ((b3 & 0x3Fu) << 26),
                    (b2 & 0x1FFFu) | ((c2 & 0x1FFFu) << 13) | (((b3 >> 6) & 0x3Fu) << 26),
                    (c0 & 0x1FFFu) | ((c1 & 0x1FFFu) << 13) | (4u << 26) | ((k1 & 3u) << 29) | (((b3 >> 12) & 1u) << 31)
                };
            }
        }
        return CandJob{
            nonce,
            b0 | (b1 << 16),
            USE_TRIPLE1 ? ((b2 & 0xFFFFu) | ((c2 & 0x1FFFu) << 16)) : (b2 | (b3 << 16)),
            (c0 & 0x1FFFu) | ((c1 & 0x1FFFu) << 13) | (k0 << 26) | (k1 << 29)
        };
    }
}

template <int K0_MAX, int K1_MAX, int S1_MODE, bool SLOT0_FIRST, bool SMALL_L2 = false>
static __device__ __noinline__ uint32_t c_stage1_drain_warp(
    uint32_t n_valid, uint32_t qidx, uint32_t k_one)
{
    if (n_valid == 0u) return 0u;
    extern __shared__ uint8_t s_dyn[];
    const uint32_t warp    = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t N_first = SLOT0_FIRST ? c_s1.N0 : c_s1.N1;
    const uint32_t n_al    = (N_first + 15u) & ~15u;
    const uint32_t *__restrict__ wq_w  = reinterpret_cast<const uint32_t*>(s_dyn + n_al) + warp * 64u;
    const uint8_t  *__restrict__ wq_k0 = (S1_MODE == S1_CROSS_L || S1_MODE == S1_CROSS_43) ? (s_dyn + n_al + 2048u + warp * 64u) : nullptr;

    CandJob job{0u, 0u, 0u, 0xFFFFFFFFu};
    uint32_t direct_qid = 0u;
    if (lane < n_valid) {
        const uint32_t nonce = wq_w[lane];
        const uint32_t k0_hint = (S1_MODE == S1_CROSS_L || S1_MODE == S1_CROSS_43) ? (uint32_t)wq_k0[lane] : 0u;
        job = c_stage1_eval_cand<K0_MAX, K1_MAX, S1_MODE, SLOT0_FIRST, SMALL_L2>(
            nonce, k0_hint, qidx, k_one, direct_qid);
    }

    if constexpr (S1_MODE == S1_FUSED_K11 || S1_MODE == S1_FUSED_LUT23) {
        const uint32_t pmask = __ballot_sync(0xFFFFFFFFu, job.a1_k != 0xFFFFFFFFu);
        return pmask ? (uint32_t)__popc(pmask) : 0u;
    } else {
        uint32_t qid = 0u;
        if constexpr (S1_MODE == S1_CROSS_43) {
            qid = direct_qid;
        } else if (job.a1_k != 0xFFFFFFFFu) {
            const uint32_t k_ev = (job.a1_k >> 26) & 7u;
            if constexpr (S1_MODE == S1_CROSS_L || S1_MODE == S1_HYBRID_K2_K4) {
                if (job.a1_k & 0x80000000u) {
                    qid = (k_ev == 3u) ? 4u : 5u;
                    job.a1_k &= 0x7FFFFFFFu;
                }
            }
            if (qid == 0u) {
                const uint32_t lut_thresh = (S1_MODE == S1_FALLBACK_K4) ? 1u : 2u;
                if (k_ev <= lut_thresh) qid = 1u;
                else if constexpr (S1_MODE == S1_FALLBACK_K4) qid = 3u;
                else qid = (k_ev == 3u) ? 2u : 3u;
            }
        }
        const CombS1Queues *__restrict__ d_qs = c_s1.d_qs[qidx];
        uint32_t *__restrict__ cnts = d_qs->q_cnts;
        auto push_q = [&](uint32_t target_qid, CandJob *q_ptr, uint32_t cap, uint32_t cnt_idx) {
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, qid == target_qid);
            if (mask) {
                const uint32_t cnt = (uint32_t)__popc(mask);
                uint32_t base = 0u;
                if (lane == 0u) base = atomicAdd(&cnts[cnt_idx], cnt);
                base = __shfl_sync(0xFFFFFFFFu, base, 0);
                if (qid == target_qid) {
                    const uint32_t pos = base + (uint32_t)__popc(mask & ((1u << lane) - 1u));
                    if (pos < cap) c_st_candjob(&q_ptr[pos], job);
                }
            }
        };
        push_q(1u, d_qs->lut_q, LUT_CAP, 0u);
        if constexpr (S1_MODE == S1_IE2_K3 || S1_MODE == S1_SPLIT_K4 || S1_MODE == S1_CROSS_L || S1_MODE == S1_CROSS_43 || S1_MODE == S1_HYBRID_K3_K3 || S1_MODE == S1_IE3_M0_LUT3 || S1_MODE == S1_HYBRID_K4_K3) {
            push_q(2u, d_qs->eval0_q3, Q3_CAP, 1u);
        }
        if constexpr (S1_MODE == S1_SPLIT_K4 || S1_MODE == S1_FALLBACK_K4 || S1_MODE == S1_CROSS_L || S1_MODE == S1_CROSS_43 || S1_MODE == S1_HYBRID_K4_K3) {
            push_q(3u, d_qs->eval0_q4, Q4_CAP, 2u);
        }
        if constexpr (S1_MODE == S1_CROSS_L || S1_MODE == S1_CROSS_43 || S1_MODE == S1_HYBRID_K2_K4) {
            push_q(4u, d_qs->eval1_q3, Q1_3_CAP, 3u);
            push_q(5u, d_qs->eval1_q4, Q1_4_CAP, 4u);
        }
        return 0u;
    }
}

template <int K0_MAX, int K1_MAX, int S1_MODE, bool SLOT0_FIRST, bool SMALL_L2 = false>
static __device__ __forceinline__ void c_stage1_step_nonce(
    const CombB3HeaderPre &pre,
    uint32_t nonce, bool valid, uint32_t lane, uint32_t qidx,
    const uint8_t *__restrict__ s_b_first,
    uint32_t *__restrict__ wq_w, uint32_t &w_cnt,
    uint32_t N_first, uint32_t k_one, uint32_t &fused_eval)
{
    bool pass_first = false;
    uint32_t k0_cnt = 0u;
    uint32_t key[8];
    if (valid) {
        c_b3_header_key_s1(pre, nonce, key, k_one);
        if constexpr (SLOT0_FIRST) {
            const uint32_t cnt0 = c_chacha8_count_s1_zerooff<0u>(key, N_first, s_b_first, k_one);
            pass_first = (cnt0 <= (uint32_t)K0_MAX);
            if constexpr (S1_MODE == S1_CROSS_L || S1_MODE == S1_CROSS_43) k0_cnt = cnt0;
        } else {
            const uint32_t cnt1 = c_chacha8_count_s1_zerooff<1u>(key, N_first, s_b_first, k_one);
            pass_first = (cnt1 <= (uint32_t)K1_MAX);
        }
    }

    const uint32_t pmask = __ballot_sync(0xFFFFFFFFu, pass_first);
    if (pmask) {
        const uint32_t rank = (uint32_t)__popc(pmask & ((1u << lane) - 1u));
        uint8_t *__restrict__ wq_k0 = (S1_MODE == S1_CROSS_L || S1_MODE == S1_CROSS_43)
            ? (const_cast<uint8_t*>(s_b_first) + ((N_first + 15u) & ~15u) + 2048u + ((threadIdx.x >> 5) << 6))
            : nullptr;
        if (pass_first) {
            wq_w[w_cnt + rank] = nonce;
            if constexpr (S1_MODE == S1_CROSS_L || S1_MODE == S1_CROSS_43) wq_k0[w_cnt + rank] = (uint8_t)k0_cnt;
        }
        w_cnt += (uint32_t)__popc(pmask);
        __syncwarp();
        if (w_cnt >= 32u) {
            const uint32_t ev = c_stage1_drain_warp<K0_MAX, K1_MAX, S1_MODE, SLOT0_FIRST, SMALL_L2>(
                32u, qidx, k_one);
            if constexpr (S1_MODE == S1_FUSED_K11 || S1_MODE == S1_FUSED_LUT23) fused_eval += ev;
            __syncwarp();
            const uint32_t rem = w_cnt - 32u;
            if (lane < rem) {
                wq_w[lane] = wq_w[32u + lane];
                if constexpr (S1_MODE == S1_CROSS_L || S1_MODE == S1_CROSS_43) wq_k0[lane] = wq_k0[32u + lane];
            }
            __syncwarp();
            w_cnt = rem;
        }
    }
}

template <int K0_MAX, int K1_MAX, int S1_MODE, bool SLOT0_FIRST, bool SMALL_L2 = false>
__global__ void NEB_STAGE1_LB(S1_MODE == S1_FUSED_K11 || S1_MODE == S1_FUSED_LUT23) k_stage1_combined_filter(
    uint32_t start_nonce, uint32_t count,
    uint32_t qidx,
    const uint8_t  *__restrict__ d_bytes_first, // 1-byte active table for first-checked slot
    uint32_t k_one,
    const volatile uint32_t *d_abort,
    CombB3HeaderPre pre)
{
    extern __shared__ uint8_t s_dyn[];
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    const uint32_t N_first = SLOT0_FIRST ? c_s1.N0 : c_s1.N1;
    const uint32_t n_al    = (N_first + 15u) & ~15u;
    for (uint32_t i = threadIdx.x; i < N_first; i += 256u) s_dyn[i] = d_bytes_first[i];
    __syncthreads();

    uint32_t *s_wq_nonce = reinterpret_cast<uint32_t*>(s_dyn + n_al); // 8 * 64 * 4 = 2,048 B
    uint32_t *wq_w = s_wq_nonce + warp * 64u;

    uint32_t w_cnt = 0u;
    uint32_t fused_eval = 0u;

    const uint32_t grid_stride32 = gridDim.x * 256u;
    const uint32_t tid_global = blockIdx.x * 256u + threadIdx.x;
    const uint32_t full_iters = count / grid_stride32;
    const uint32_t rem_count  = count - full_iters * grid_stride32;
    uint32_t nonce = start_nonce + tid_global;
    bool aborted = false;
    for (uint32_t it = 0u; it < full_iters; ++it) {
        if (it > 0u && ((it + (blockIdx.x << 3) + warp) & 255u) == 0u && d_abort) {
            uint32_t ab = (lane == 0u) ? *d_abort : 0u;
            if (__shfl_sync(0xFFFFFFFFu, ab, 0)) { aborted = true; break; }
        }
        c_stage1_step_nonce<K0_MAX, K1_MAX, S1_MODE, SLOT0_FIRST, SMALL_L2>(
            pre, nonce, true, lane, qidx, s_dyn, wq_w, w_cnt,
            N_first, k_one, fused_eval);
        nonce += grid_stride32;
    }
    if (!aborted && rem_count > 0u) {
        c_stage1_step_nonce<K0_MAX, K1_MAX, S1_MODE, SLOT0_FIRST, SMALL_L2>(
            pre, nonce, tid_global < rem_count, lane, qidx, s_dyn, wq_w, w_cnt,
            N_first, k_one, fused_eval);
    }
    if (w_cnt > 0u) {
        const uint32_t ev = c_stage1_drain_warp<K0_MAX, K1_MAX, S1_MODE, SLOT0_FIRST, SMALL_L2>(
            w_cnt, qidx, k_one);
        if constexpr (S1_MODE == S1_FUSED_K11 || S1_MODE == S1_FUSED_LUT23) fused_eval += ev;
    }

    if constexpr (S1_MODE == S1_FUSED_K11 || S1_MODE == S1_FUSED_LUT23) {
        if (lane == 0u && fused_eval) atomicAdd(&c_s1.d_qs[qidx]->q_cnts[5], fused_eval);
    }
}

// ============================================================================
// STAGE 1 ULTRA (Phase 12): Lean Dedicated Single-Pass Fused LUT23
// - Zero-offset s_b0[idx] SMEM active byte table (14.4 KB SMEM -> carve_l1 64 KB L1!)
// - Zero live key/ChaCha state across __noinline__ drain (4 blk/SM, <=64r, 0 B spill)
// - Hoists d_pair0 evict-first load BEFORE ChaCha8<1> + PURE IADD3 on sm_120
// ============================================================================
__device__ __forceinline__ uint32_t c_lds_u32(uint32_t addr) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
    return v;
}
__device__ __forceinline__ void c_sts_u32(uint32_t addr, uint32_t v) {
    asm volatile("st.shared.u32 [%0], %1;" : : "r"(addr), "r"(v) : "memory");
}

template <bool SMALL_L2 = false>
static __device__ __noinline__ bool c_lut23_eval_slot(
    bool active,
    uint32_t nonce,
    uint32_t packed_r0,
    uint32_t no_key_mask,
    uint32_t k_one,
    uint32_t s_wq_k_lane,
    uint32_t lane)
{
    if (!active) return false;

    uint32_t key[8];
    if constexpr (SMALL_L2) {
        (void)no_key_mask; (void)s_wq_k_lane; (void)lane;
        c_b3_header_key_s1(c_pre, nonce, key, k_one);
    } else {
        if ((no_key_mask >> lane) & 1u) {
            c_b3_header_key_s1(c_pre, nonce, key, k_one);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) key[j] = c_lds_u32(s_wq_k_lane + (uint32_t)j * 128u);
        }
    }

    // Slot 1 via rolled ChaCha8<1> (smaller I-cache)
    uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
    const uint32_t k1 = c_chacha8_extract_selp_rolled<1u, 3>(key, c_lut23.N1, c_lut23.d_bits1, k_one, r0, r1, r2, r3);
    if (k1 > 3u) return false;

    uint32_t c0 = 0u, c1 = 0u, c2 = 0u;
    if (k1 >= 1u) c0 = (uint32_t)__ldg(&c_lut23.d_aid1[r0]);
    if (k1 >= 2u) c1 = (uint32_t)__ldg(&c_lut23.d_aid1[r1]);
    if (k1 == 3u) {
        c2 = (uint32_t)__ldg(&c_lut23.d_aid1[r2]);
        if (c0 > c1) { uint32_t t = c0; c0 = c1; c1 = t; }
        if (c1 > c2) { uint32_t t = c1; c1 = c2; c2 = t; }
        if (c0 > c1) { uint32_t t = c0; c0 = c1; c1 = t; }
        if (c2 >= c_lut23.R1 || c0 == c1 || c1 == c2) return false;
    } else if (k1 == 2u) {
        if (c0 > c1) { uint32_t t = c0; c0 = c1; c1 = t; }
    }

    uint32_t dig1[8];
    if (k1 == 0u) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) dig1[j] = c_D0[j];
    } else if (k1 == 1u) {
        const uint4 *sp = reinterpret_cast<const uint4*>(&c_lut23.d_single1[(size_t)c0 * 8u]);
        const uint4 v0 = __ldg(&sp[0]), v1 = __ldg(&sp[1]);
        dig1[0]=v0.x; dig1[1]=v0.y; dig1[2]=v0.z; dig1[3]=v0.w;
        dig1[4]=v1.x; dig1[5]=v1.y; dig1[6]=v1.z; dig1[7]=v1.w;
    } else if (k1 == 2u) {
        const uint4 *pp = reinterpret_cast<const uint4*>(&c_lut23.d_pair1[neb_pair_idx(c0, c1, c_lut23.M1) * 8ull]);
        const uint4 v0 = c_ld_pair1_v4<SMALL_L2>(&pp[0]), v1 = c_ld_pair1_v4<SMALL_L2>(&pp[1]);
        dig1[0]=v0.x; dig1[1]=v0.y; dig1[2]=v0.z; dig1[3]=v0.w;
        dig1[4]=v1.x; dig1[5]=v1.y; dig1[6]=v1.z; dig1[7]=v1.w;
    } else {
        c_ld_pair0_32B_p5(&c_lut23.d_triple1[neb_triple_idx(c0, c1, c2) * 8ull], dig1);
    }

    // Slot 0 via unpacked (k0, r0, r1) from Stage-1
    const uint32_t k0 = packed_r0 & 3u;
    const uint32_t s0_r0 = (packed_r0 >> 2) & 0x3FFFu;
    const uint32_t s0_r1 = (packed_r0 >> 16) & 0x3FFFu;

    uint32_t dig0[8];
    if (k0 == 0u) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) dig0[j] = c_D0[j];
    } else {
        uint32_t b0 = (uint32_t)__ldg(&c_lut23.d_aid0[s0_r0]);
        if (k0 == 1u) {
            const uint4 *sp = reinterpret_cast<const uint4*>(&c_lut23.d_single0[(size_t)b0 * 8u]);
            const uint4 v0 = __ldg(&sp[0]), v1 = __ldg(&sp[1]);
            dig0[0]=v0.x; dig0[1]=v0.y; dig0[2]=v0.z; dig0[3]=v0.w;
            dig0[4]=v1.x; dig0[5]=v1.y; dig0[6]=v1.z; dig0[7]=v1.w;
        } else {
            uint32_t b1 = (uint32_t)__ldg(&c_lut23.d_aid0[s0_r1]);
            if (b0 > b1) { uint32_t t = b0; b0 = b1; b1 = t; }
            c_ld_pair0_32B_p5(&c_lut23.d_pair0[neb_pair_idx(b0, b1, c_lut23.M0) * 8ull], dig0);
        }
    }

    if (c_b3_combined_le_fast_s1(dig0, dig1, key, k_one)) {
        c_record_hit(nonce, c_lut23.d_hits, c_lut23.max_hits);
    }
    return true;
}

template <bool SMALL_L2 = false>
__global__ void __launch_bounds__(256, 4) k_stage1_lut23_fused(
    uint32_t start_nonce, uint32_t count,
    const uint8_t  *__restrict__ d_bytes0,
    uint32_t k_one,
    const volatile uint32_t *d_abort,
    CombB3HeaderPre pre)
{
    extern __shared__ uint8_t s_dyn[];
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    const uint32_t N0    = c_lut23.N0;
    const uint32_t n0_al = (N0 + 15u) & ~15u;
    for (uint32_t i = threadIdx.x; i < N0; i += 256u) s_dyn[i] = d_bytes0[i];
    __syncthreads();

    const uint32_t s_base = (uint32_t)__cvta_generic_to_shared(s_dyn);
    const uint32_t s_wq_n = s_base + n0_al + warp * 128u;                         // +0: wq_n (1024 B), +1024: packed_r (1024 B)
    const uint32_t s_wq_k = SMALL_L2 ? 0u : (s_base + n0_al + 2048u + warp * 1024u); // 8,192 B (stride 32 bank-free)
    const uint32_t s_wq_k_lane = SMALL_L2 ? 0u : (s_wq_k + lane * 4u);

    uint32_t w_cnt = 0u;
    uint32_t no_key_mask = 0u;
    uint32_t fused_eval = 0u;

    const uint32_t grid_stride32 = gridDim.x * 256u;
    const uint32_t tid_global   = blockIdx.x * 256u + threadIdx.x;
    const uint32_t full_iters   = count / grid_stride32;
    const uint32_t rem_count    = count - full_iters * grid_stride32;
    const uint32_t total_iters  = full_iters + ((rem_count > 0u) ? 1u : 0u);
    uint32_t nonce = start_nonce + tid_global;

    for (uint32_t it = 0u; it < total_iters; ++it) {
        if (it > 0u && ((it + (blockIdx.x << 3) + warp) & 255u) == 0u && d_abort) {
            uint32_t ab = (lane == 0u) ? *d_abort : 0u;
            if (__shfl_sync(0xFFFFFFFFu, ab, 0)) break;
        }
        const bool valid = (it < full_iters) || (tid_global < rem_count);
        bool pass_first = false;
        uint32_t ks0=0u, ks1=0u, ks2=0u, ks3=0u, ks4=0u, ks5=0u, ks6=0u, ks7=0u;
        uint32_t packed_r = 0u;
        if (valid) {
            uint32_t key[8];
            c_b3_header_key_s1(pre, nonce, key, k_one);
            uint32_t y[16];
            c_chacha8_s1_block<0u>(key, k_one, y);
            auto ld_b = [&](uint32_t u) -> uint32_t {
                uint32_t idx, val;
                asm("mul.hi.u32 %0, %1, %2;" : "=r"(idx) : "r"(u), "r"(N0));
                asm("ld.shared.u8 %0, [%1];" : "=r"(val) : "r"(s_base + idx) : "memory");
                return val;
            };
            const uint32_t t0   = ld_b(y[12]) + ld_b(y[13]) + ld_b(y[14]);
            const uint32_t b15  = ld_b(y[15]);
            const uint32_t t1   = ld_b(y[0])  + ld_b(y[1])  + ld_b(y[2]);
            const uint32_t t2   = ld_b(y[3])  + ld_b(y[4])  + ld_b(y[5]);
            const uint32_t s012 = t0 + t1 + t2;
            const uint32_t t3   = ld_b(y[6])  + ld_b(y[7])  + ld_b(y[8]);
            const uint32_t t4   = ld_b(y[9])  + ld_b(y[10]) + ld_b(y[11]);
            const uint32_t cnt0 = s012 + (t3 + t4 + b15);
            pass_first = (cnt0 <= 2u);
            if (pass_first) {
                if constexpr (!SMALL_L2) {
                    ks0=key[0]; ks1=key[1]; ks2=key[2]; ks3=key[3];
                    ks4=key[4]; ks5=key[5]; ks6=key[6]; ks7=key[7];
                }
                uint32_t r0 = 0u, r1 = 0u;
                if (cnt0 > 0u) {
                    uint32_t c = 0u;
                    #pragma unroll
                    for (int wi = 0; wi < 16; ++wi) {
                        uint32_t idx, b;
                        asm("mul.hi.u32 %0, %1, %2;" : "=r"(idx) : "r"(y[wi]), "r"(N0));
                        asm("ld.shared.u8 %0, [%1];" : "=r"(b) : "r"(s_base + idx) : "memory");
                        r0 = (c == 0u) ? idx : r0;
                        r1 = (c == 1u) ? idx : r1;
                        c += b;
                    }
                }
                packed_r = cnt0 | (r0 << 2) | (r1 << 16);
            }
        }

        const uint32_t pmask = __ballot_sync(0xFFFFFFFFu, pass_first);
        if (pmask) {
            const uint32_t pcnt = (uint32_t)__popc(pmask);
            const uint32_t rank = (uint32_t)__popc(pmask & ((1u << lane) - 1u));
            const uint32_t pos  = w_cnt + rank;
            if (pass_first && pos < 32u) {
                const uint32_t pos4 = pos * 4u;
                c_sts_u32(s_wq_n + pos4, nonce);
                c_sts_u32(s_wq_n + 1024u + pos4, packed_r);
                if constexpr (!SMALL_L2) {
                    const uint32_t pk = s_wq_k + pos4;
                    c_sts_u32(pk + 0u * 128u, ks0); c_sts_u32(pk + 1u * 128u, ks1);
                    c_sts_u32(pk + 2u * 128u, ks2); c_sts_u32(pk + 3u * 128u, ks3);
                    c_sts_u32(pk + 4u * 128u, ks4); c_sts_u32(pk + 5u * 128u, ks5);
                    c_sts_u32(pk + 6u * 128u, ks6); c_sts_u32(pk + 7u * 128u, ks7);
                }
            }
            const uint32_t new_cnt = w_cnt + pcnt;
            __syncwarp();
            if (new_cnt >= 32u) {
                const uint32_t lane4 = lane * 4u;
                const bool ok = c_lut23_eval_slot<SMALL_L2>(
                    true, c_lds_u32(s_wq_n + lane4), c_lds_u32(s_wq_n + 1024u + lane4),
                    no_key_mask, k_one, s_wq_k_lane, lane);
                const uint32_t om = __ballot_sync(0xFFFFFFFFu, ok);
                if (om) fused_eval += (uint32_t)__popc(om);
                __syncwarp();
                if (pass_first && pos >= 32u) {
                    const uint32_t ov4 = (pos - 32u) * 4u;
                    c_sts_u32(s_wq_n + ov4, nonce);
                    c_sts_u32(s_wq_n + 1024u + ov4, packed_r);
                }
                __syncwarp();
                w_cnt = new_cnt - 32u;
                if constexpr (!SMALL_L2) {
                    no_key_mask = (w_cnt >= 32u) ? 0xFFFFFFFFu : ((1u << w_cnt) - 1u);
                }
            } else {
                w_cnt = new_cnt;
            }
        }
        nonce += grid_stride32;
    }
    if (w_cnt > 0u) {
        const bool active = (lane < w_cnt);
        const uint32_t lane4 = lane * 4u;
        const uint32_t qn = active ? c_lds_u32(s_wq_n + lane4) : 0u;
        const uint32_t qr = active ? c_lds_u32(s_wq_n + 1024u + lane4) : 0u;
        const bool ok = c_lut23_eval_slot<SMALL_L2>(active, qn, qr, no_key_mask, k_one, s_wq_k_lane, lane);
        const uint32_t om = __ballot_sync(0xFFFFFFFFu, ok);
        if (om) fused_eval += (uint32_t)__popc(om);
    }
    if (lane == 0u && fused_eval) atomicAdd(c_lut23.d_eval_cnt, fused_eval);
}

// ============================================================================
// STAGE 2D (Phase 12): 1-Thread-Per-Candidate Zero-L4 Order-2 IE Evaluator
// Handles k0==3 with m_all3 == 0 (no SMEM, no warp barrier, 100% scalar regs!)
// + k1<=3 via d_single1 / d_pair1 / d_triple1 (with c2 packed in job.a0_23>>16)
// ============================================================================
template <bool SMALL_L2 = false>
__global__ void __launch_bounds__(256, 4) k_stage2_ie3_m0_thread(
    uint32_t n_cand,
    uint32_t M0, uint32_t M1,
    const CandJob  *__restrict__ d_eval_q,
    const uint32_t *__restrict__ d_single0,
    const uint32_t *__restrict__ d_pair0,
    const uint32_t *__restrict__ d_cl6m0,
    const int8_t   *__restrict__ d_cl6g0_i8,
    const int16_t  *__restrict__ d_cl6g0_fb,
    const uint32_t *__restrict__ d_single1,
    const uint32_t *__restrict__ d_pair1,
    const uint32_t *__restrict__ d_triple1,
    uint32_t       *__restrict__ d_hits,
    uint32_t max_hits,
    uint32_t k_one)
{
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    if (tid >= n_cand) return;
    const CandJob job = c_ld_candjob(&d_eval_q[tid]);

    uint32_t a  = job.a0_01 & 0xFFFFu;
    uint32_t bb = job.a0_01 >> 16;
    uint32_t c  = job.a0_23 & 0xFFFFu;
    if (a > bb) { uint32_t t = a; a = bb; bb = t; }
    if (bb > c) { uint32_t t = bb; bb = c; c = t; }
    if (a > bb) { uint32_t t = a; a = bb; bb = t; }

    // 3x pair + 3x single -> 4x MLP evict-first base Order-2 IE accumulator in 8 scalar regs
    uint32_t pab[8], pac[8], pbc[8];
    c_ld_pair0_32B_p5(&d_pair0[neb_pair_idx(a,  bb, M0) * 8ull], pab);
    c_ld_pair0_32B_p5(&d_pair0[neb_pair_idx(a,  c,  M0) * 8ull], pac);
    c_ld_pair0_32B_p5(&d_pair0[neb_pair_idx(bb, c,  M0) * 8ull], pbc);

    const uint4 *sa = reinterpret_cast<const uint4*>(&d_single0[(size_t)a  * 8u]);
    const uint4 *sb = reinterpret_cast<const uint4*>(&d_single0[(size_t)bb * 8u]);
    const uint4 *sc = reinterpret_cast<const uint4*>(&d_single0[(size_t)c  * 8u]);
    const uint4 sa0 = __ldg(&sa[0]), sa1 = __ldg(&sa[1]);
    const uint4 sb0 = __ldg(&sb[0]), sb1 = __ldg(&sb[1]);
    const uint4 sc0 = __ldg(&sc[0]), sc1 = __ldg(&sc[1]);

    uint32_t d0_0 = c_D0[0] + pab[0] + pac[0] + pbc[0] - sa0.x - sb0.x - sc0.x;
    uint32_t d0_1 = c_D0[1] + pab[1] + pac[1] + pbc[1] - sa0.y - sb0.y - sc0.y;
    uint32_t d0_2 = c_D0[2] + pab[2] + pac[2] + pbc[2] - sa0.z - sb0.z - sc0.z;
    uint32_t d0_3 = c_D0[3] + pab[3] + pac[3] + pbc[3] - sa0.w - sb0.w - sc0.w;
    uint32_t d0_4 = c_D0[4] + pab[4] + pac[4] + pbc[4] - sa1.x - sb1.x - sc1.x;
    uint32_t d0_5 = c_D0[5] + pab[5] + pac[5] + pbc[5] - sa1.y - sb1.y - sc1.y;
    uint32_t d0_6 = c_D0[6] + pab[6] + pac[6] + pbc[6] - sa1.z - sb1.z - sc1.z;
    uint32_t d0_7 = c_D0[7] + pab[7] + pac[7] + pbc[7] - sa1.w - sb1.w - sc1.w;

    const uint32_t *ma = d_cl6m0 + (size_t)a  * 45u;
    const uint32_t *mb = d_cl6m0 + (size_t)bb * 45u;
    const uint32_t *mc = d_cl6m0 + (size_t)c  * 45u;
    const size_t off_a = (size_t)a  * CL6_STRIDE;
    const size_t off_b = (size_t)bb * CL6_STRIDE;
    const size_t off_c = (size_t)c  * CL6_STRIDE;

    #pragma unroll 1
    for (uint32_t w = 0u; w < 45u; ++w) {
        uint32_t m3 = __ldg(&ma[w]) & __ldg(&mb[w]) & __ldg(&mc[w]);
        while (m3) {
            const uint32_t bit = (uint32_t)(__ffs((int)m3) - 1);
            m3 &= m3 - 1u;
            const uint32_t ci = (w << 5) | bit;
            const int32_t ga = c_ld_cl6g_split(d_cl6g0_i8, d_cl6g0_fb, off_a + (size_t)ci);
            const int32_t gb = c_ld_cl6g_split(d_cl6g0_i8, d_cl6g0_fb, off_b + (size_t)ci);
            const int32_t gc = c_ld_cl6g_split(d_cl6g0_i8, d_cl6g0_fb, off_c + (size_t)ci);
            const uint32_t corr = c_corr3_clip(ga, gb, gc, neb_conv_l6_kconst((int)ci));
            switch (ci & 7u) {
                case 0u: d0_0 += corr; break;
                case 1u: d0_1 += corr; break;
                case 2u: d0_2 += corr; break;
                case 3u: d0_3 += corr; break;
                case 4u: d0_4 += corr; break;
                case 5u: d0_5 += corr; break;
                case 6u: d0_6 += corr; break;
                default: d0_7 += corr; break;
            }
        }
    }

    uint32_t d0[8] = {d0_0, d0_1, d0_2, d0_3, d0_4, d0_5, d0_6, d0_7};
    uint32_t d1[8];
    const uint32_t k1 = (job.a1_k >> 29) & 7u;
    if (k1 == 0u) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) d1[j] = c_D0[j];
    } else if (k1 == 1u) {
        const uint32_t c0 = job.a1_k & 0x1FFFu;
        const uint4 *sp = reinterpret_cast<const uint4*>(&d_single1[(size_t)c0 * 8u]);
        const uint4 v0 = __ldg(&sp[0]), v1 = __ldg(&sp[1]);
        d1[0]=v0.x; d1[1]=v0.y; d1[2]=v0.z; d1[3]=v0.w;
        d1[4]=v1.x; d1[5]=v1.y; d1[6]=v1.z; d1[7]=v1.w;
    } else if (k1 == 2u) {
        uint32_t c0 = job.a1_k & 0x1FFFu;
        uint32_t c1 = (job.a1_k >> 13) & 0x1FFFu;
        if (c0 > c1) { uint32_t t = c0; c0 = c1; c1 = t; }
        const uint4 *pp = reinterpret_cast<const uint4*>(&d_pair1[neb_pair_idx(c0, c1, M1) * 8ull]);
        const uint4 v0 = c_ld_pair1_v4<SMALL_L2>(&pp[0]), v1 = c_ld_pair1_v4<SMALL_L2>(&pp[1]);
        d1[0]=v0.x; d1[1]=v0.y; d1[2]=v0.z; d1[3]=v0.w;
        d1[4]=v1.x; d1[5]=v1.y; d1[6]=v1.z; d1[7]=v1.w;
    } else {
        const uint32_t c0 = job.a1_k & 0x1FFFu;
        const uint32_t c1 = (job.a1_k >> 13) & 0x1FFFu;
        const uint32_t c2 = (job.a0_23 >> 16) & 0x1FFFu;
        c_ld_pair0_32B_p5(&d_triple1[neb_triple_idx(c0, c1, c2) * 8ull], d1);
    }

    uint32_t key[8];
    c_b3_header_key_s1(c_pre, job.nonce, key, k_one);
    if (c_b3_combined_le_fast_s1(d0, d1, key, k_one)) {
        c_record_hit(job.nonce, d_hits, max_hits);
    }
}

// ============================================================================
// STAGE 2A: Pure LUT Evaluator (1 thread / candidate, 100% lane efficiency!)
// Handles (k0 <= 2, k1 <= 2 or 3) via d_single / d_pair / d_triple1 + Combined BLAKE3
// Uses verified evict-first PTX (v8.b32 on sm_120, __ldcs on sm_75) on d_pair0/d_triple1.
// ============================================================================
template <bool ALLOW_PAIR0, bool ALLOW_PAIR1, bool SMALL_L2 = false, bool ALLOW_TRIPLE1 = false>
__global__ void __launch_bounds__(256, 4) k_stage2_lut_eval(
    uint32_t n_cand,
    uint32_t M0, uint32_t M1,
    const CandJob  *__restrict__ d_lut_q,
    const uint32_t *__restrict__ d_single0,
    const uint32_t *__restrict__ d_pair0,
    const uint32_t *__restrict__ d_single1,
    const uint32_t *__restrict__ d_pair1,
    const uint32_t *__restrict__ d_triple1,
    uint32_t       *__restrict__ d_hits,
    uint32_t max_hits,
    uint32_t k_one)
{
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n_cand) return;
    const CandJob job = c_ld_candjob(&d_lut_q[i]);
    const uint32_t k0 = (job.a1_k >> 26) & 7u;
    const uint32_t k1 = (job.a1_k >> 29) & 7u;

    uint32_t d0[8], d1[8], key[8];
    if (k0 == 0u) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) d0[j] = c_D0[j];
    } else if (k0 == 1u) {
        const uint32_t a0 = job.a0_01 & 0xFFFFu;
        const uint4 *sp = reinterpret_cast<const uint4*>(&d_single0[(size_t)a0 * 8u]);
        const uint4 v0 = __ldg(&sp[0]), v1 = __ldg(&sp[1]);
        d0[0]=v0.x; d0[1]=v0.y; d0[2]=v0.z; d0[3]=v0.w;
        d0[4]=v1.x; d0[5]=v1.y; d0[6]=v1.z; d0[7]=v1.w;
    } else if constexpr (ALLOW_PAIR0) {
        uint32_t a = job.a0_01 & 0xFFFFu, b = job.a0_01 >> 16;
        if (a > b) { uint32_t t = a; a = b; b = t; }
        const uint64_t pi = neb_pair_idx(a, b, M0) * 8ull;
        const uint64_t pol = c_evict_first_policy();
        c_ld_pair0_32B(&d_pair0[pi], pol, d0);
    }

    if (k1 == 0u) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) d1[j] = c_D0[j];
    } else if (k1 == 1u) {
        const uint32_t a1 = job.a1_k & 0x1FFFu;
        const uint4 *sp = reinterpret_cast<const uint4*>(&d_single1[(size_t)a1 * 8u]);
        const uint4 v0 = __ldg(&sp[0]), v1 = __ldg(&sp[1]);
        d1[0]=v0.x; d1[1]=v0.y; d1[2]=v0.z; d1[3]=v0.w;
        d1[4]=v1.x; d1[5]=v1.y; d1[6]=v1.z; d1[7]=v1.w;
    } else if (k1 == 2u) {
        if constexpr (ALLOW_PAIR1) {
            uint32_t a = job.a1_k & 0x1FFFu, b = (job.a1_k >> 13) & 0x1FFFu;
            if (a > b) { uint32_t t = a; a = b; b = t; }
            const uint64_t pi = neb_pair_idx(a, b, M1) * 8ull;
            const uint4 *pp = reinterpret_cast<const uint4*>(&d_pair1[pi]);
            const uint4 v0 = c_ld_pair1_v4<SMALL_L2>(&pp[0]), v1 = c_ld_pair1_v4<SMALL_L2>(&pp[1]);
            d1[0]=v0.x; d1[1]=v0.y; d1[2]=v0.z; d1[3]=v0.w;
            d1[4]=v1.x; d1[5]=v1.y; d1[6]=v1.z; d1[7]=v1.w;
        }
    } else if constexpr (ALLOW_TRIPLE1) {
        uint32_t a = job.a1_k & 0x1FFFu, b = (job.a1_k >> 13) & 0x1FFFu, c = (job.a0_23 >> 16) & 0x1FFFu;
        if (a > b) { uint32_t t = a; a = b; b = t; }
        if (b > c) { uint32_t t = b; b = c; c = t; }
        if (a > b) { uint32_t t = a; a = b; b = t; }
        c_ld_pair0_32B_p5(&d_triple1[neb_triple_idx(a, b, c) * 8ull], d1);
    }

    c_b3_header_key_s1(c_pre, job.nonce, key, k_one);
    if (c_b3_combined_le_fast_s1(d0, d1, key, k_one)) {
        c_record_hit(job.nonce, d_hits, max_hits);
    }
}

// ============================================================================
// STAGE 2B (P5): Specialized K_SPEC in {3, 4} + SWAP_SLOTS Hybrid Evaluator
// - sm_80+: Shared d_cl6g_i8 (7.35 MiB, uint4 __ldg) + d_cl6_meta NO_CLIP fast path
//           + s_dp[8][32] 2-row unrolled L4 with LOP3.LUT 0x96 (64r, 0 B spill!)
// - sm_75 : uint4 (__ldg) d_cl6g_i8 + NO_CLIP fast path + s_dpb[8][32] (ZERO YIELD!)
//           + 1-pass xp[24] + IMAD Ko pipe balance (62-64r, 0 B spill, 4 blk/SM!)
// - Also retains P4b generic k_stage2_hybrid_k4_warp for rare M0 > MAX_M_PAIR fallback!
// ============================================================================
template <int K_SPEC>
__device__ __forceinline__ void c_sumk_i8x4(
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
    int32_t &s0, int32_t &s1, int32_t &s2, int32_t &s3)
{
    const uint32_t t01_lo = __byte_perm(p0, p1, 0x5140u);
    const uint32_t t01_hi = __byte_perm(p0, p1, 0x7362u);
    if constexpr (K_SPEC == 4) {
        const uint32_t t23_lo = __byte_perm(p2, p3, 0x5140u);
        const uint32_t t23_hi = __byte_perm(p2, p3, 0x7362u);
        s0 = __dp4a((int32_t)__byte_perm(t01_lo, t23_lo, 0x5410u), 0x01010101, 0);
        s1 = __dp4a((int32_t)__byte_perm(t01_lo, t23_lo, 0x7632u), 0x01010101, 0);
        s2 = __dp4a((int32_t)__byte_perm(t01_hi, t23_hi, 0x5410u), 0x01010101, 0);
        s3 = __dp4a((int32_t)__byte_perm(t01_hi, t23_hi, 0x7632u), 0x01010101, 0);
    } else {
        s0 = __dp4a((int32_t)__byte_perm(t01_lo, p2, 0x0410u), 0x00010101, 0);
        s1 = __dp4a((int32_t)__byte_perm(t01_lo, p2, 0x0532u), 0x00010101, 0);
        s2 = __dp4a((int32_t)__byte_perm(t01_hi, p2, 0x0610u), 0x00010101, 0);
        s3 = __dp4a((int32_t)__byte_perm(t01_hi, p2, 0x0732u), 0x00010101, 0);
    }
}

template <int K_SPEC>
__device__ __forceinline__ void c_xpose_g(
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
    int32_t &x0, int32_t &x1, int32_t &x2, int32_t &x3)
{
    const uint32_t a01_lo = __byte_perm(p0, p1, 0x5140u);
    const uint32_t a01_hi = __byte_perm(p0, p1, 0x7362u);
    if constexpr (K_SPEC == 4) {
        const uint32_t a23_lo = __byte_perm(p2, p3, 0x5140u);
        const uint32_t a23_hi = __byte_perm(p2, p3, 0x7362u);
        x0 = (int32_t)__byte_perm(a01_lo, a23_lo, 0x5410u);
        x1 = (int32_t)__byte_perm(a01_lo, a23_lo, 0x7632u);
        x2 = (int32_t)__byte_perm(a01_hi, a23_hi, 0x5410u);
        x3 = (int32_t)__byte_perm(a01_hi, a23_hi, 0x7632u);
    } else {
        x0 = (int32_t)__byte_perm(a01_lo, p2, 0x0410u);
        x1 = (int32_t)__byte_perm(a01_lo, p2, 0x0532u);
        x2 = (int32_t)__byte_perm(a01_hi, p2, 0x0610u);
        x3 = (int32_t)__byte_perm(a01_hi, p2, 0x0732u);
    }
}


// ============================================================================
// STAGE 2B (P6 sm_80+): Pipelined Full-Burst Evaluator + Persistent Work-Stealing
// - Uses uint4+uint2 d_l5in_p4 (8 vs 24 loads on !SMALL_L2) or uint2+uint32 d_l5in_p8 (SMALL_L2)
// - Coalesced SMEM CandJob pre-load + double-buffered CL6 + L4 prefetch before butterfly
// - s_dp4[8][32] LDS.128 + pinned Ls[8] -> 143 SASS insns / 2 rows, 64r, 0 B spill!
// ============================================================================
// ============================================================================
// Phase 8 CUDA PTX Helpers
// ============================================================================
__global__ void k_pack_meta4(
    uint32_t M,
    const uint32_t *__restrict__ d_d5m,
    const uint32_t *__restrict__ d_cl6_meta,
    const uint32_t *__restrict__ d_l4_row_off,
    const uint32_t *__restrict__ d_cl6_wmeta,
    uint4          *__restrict__ d_meta4)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M) {
        d_meta4[i] = make_uint4(d_d5m[i], d_cl6_meta[i], d_l4_row_off[i], d_cl6_wmeta[i]);
    }
}

template <int K_SPEC, bool ALLOW_PAIR_LUT, bool SWAP_SLOTS, bool SMALL_L2 = false, bool ALLOW_TRIPLE_LUT = false>
__global__ void __launch_bounds__(256, 4) k_stage2_hybrid_p6_sm120(
    uint32_t n_cand,
    uint32_t M_lut,
    uint32_t *__restrict__ d_work_ctr,
    const CandJob  *__restrict__ d_eval_q,
    const int8_t   *__restrict__ d_l5d_ev,
    const uint4    *__restrict__ d_meta4_ev,
    const uint32_t *__restrict__ d_l4_row_ev,
    const uint32_t *__restrict__ d_l5in_ev_p4,
    const uint32_t *__restrict__ d_l5in_ev_p8,
    const int8_t   *__restrict__ d_cl6g_ev_i8,
    const int16_t  *__restrict__ d_cl6g_ev_fb,
    const uint32_t *__restrict__ d_single_lut,
    const uint32_t *__restrict__ d_pair_lut,
    const uint32_t *__restrict__ d_triple_lut,
    uint32_t       *__restrict__ d_hits,
    uint32_t max_hits,
    uint32_t k_one,
    const volatile uint32_t *d_abort)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ uint32_t s_d0[8][8][32]; // 8,192 B
    __shared__ uint32_t s_nonce[8][32]; // 1,024 B
    __shared__ uint32_t s_a1k[8][32];   // 1,024 B
    __shared__ uint4    s_dp4[8][32];   // 4,096 B -> 14,336 B user + 1,024 B drv = 15,360 B (4 blk/SM + 64KB L1 on sm_120!)

    const uint32_t warp = __shfl_sync(0xFFFFFFFFu, threadIdx.x >> 5, 0);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t total_batches = (n_cand + 31u) >> 5;
    const uint32_t total_warps   = gridDim.x * 8u;
    const uint32_t warp_gid      = blockIdx.x * 8u + warp;
    (void)d_work_ctr;

    for (uint32_t batch = warp_gid; batch < total_batches; batch += total_warps) {
        if (batch >= total_warps && ((batch & 63u) == 0u) && d_abort) {
            uint32_t ab = (lane == 0u) ? *d_abort : 0u;
            if (__shfl_sync(0xFFFFFFFFu, ab, 0)) break;
        }

        const uint32_t base = batch << 5;
        const uint32_t n_in = (n_cand - base < 32u) ? (n_cand - base) : 32u;

        uint32_t reg_a01 = 0u, reg_a23 = 0u;
        if (lane < n_in) {
            const uint4 jv = __ldcs(reinterpret_cast<const uint4*>(&d_eval_q[base + lane]));
            s_nonce[warp][lane] = jv.x;
            if constexpr (!(SMALL_L2 && K_SPEC == 4)) {
                reg_a01 = jv.y;
                reg_a23 = jv.z;
            }
            s_a1k[warp][lane]   = jv.w;
        }
        __syncwarp();

        for (uint32_t b = 0u; b < n_in; ++b) {
            uint32_t a01, a23;
            if constexpr (SMALL_L2 && K_SPEC == 4) {
                const CandJob job = c_ld_candjob(&d_eval_q[base + b]);
                a01 = job.a0_01;
                a23 = job.a0_23;
            } else {
                a01 = __shfl_sync(0xFFFFFFFFu, reg_a01, (int)b);
                a23 = __shfl_sync(0xFFFFFFFFu, reg_a23, (int)b);
            }
            const uint32_t a0 = (K_SPEC == 4 && ALLOW_TRIPLE_LUT) ? (a01 & 0x1FFFu) : (a01 & 0xFFFFu);
            const uint32_t a1 = (K_SPEC == 4 && ALLOW_TRIPLE_LUT) ? ((a01 >> 13) & 0x1FFFu) : (a01 >> 16);
            const uint32_t a2 = (K_SPEC == 4 && ALLOW_TRIPLE_LUT) ? (a23 & 0x1FFFu) : (a23 & 0xFFFFu);
            const uint32_t a3 = (K_SPEC == 4 && ALLOW_TRIPLE_LUT)
                ? ((a01 >> 26) | (((a23 >> 26) & 0x3Fu) << 6) | ((s_a1k[warp][b] >> 31) << 12))
                : (a23 >> 16);

            // Burst 1 (Phase 9): 4x LDG.128 d_meta4[a0..a3] with per-wave CL6 meta in .w!
            const uint4 mt0 = __ldg(&d_meta4_ev[a0]);
            const uint4 mt1 = __ldg(&d_meta4_ev[a1]);
            const uint4 mt2 = __ldg(&d_meta4_ev[a2]);
            const uint4 mt3 = (K_SPEC == 4) ? __ldg(&d_meta4_ev[a3]) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t bm0 = mt0.x, bm1 = mt1.x, bm2 = mt2.x, bm3 = mt3.x;
            const uint32_t off0 = mt0.z, off1 = mt1.z, off2 = mt2.z, off3 = mt3.z;
            const uint32_t w0 = mt0.w, w1 = mt1.w, w2 = mt2.w, w3 = mt3.w;

            const uint32_t m_ov  = (bm0 & bm1) | ((bm0 | bm1) & bm2) | ((bm0 | bm1 | bm2) & bm3);
            const uint32_t s_all = (bm0 | bm1 | bm2 | bm3) & ~m_ov;
            const uint32_t n_sing = (uint32_t)__popc(s_all);

            uint32_t d_pack_lane = 0u;
            if (m_ov & (1u << lane)) {
                const uint32_t d0 = (uint32_t)(uint8_t)__ldg(&d_l5d_ev[(size_t)a0 * 32u + lane]);
                const uint32_t d1 = (uint32_t)(uint8_t)__ldg(&d_l5d_ev[(size_t)a1 * 32u + lane]);
                const uint32_t d2 = (uint32_t)(uint8_t)__ldg(&d_l5d_ev[(size_t)a2 * 32u + lane]);
                const uint32_t d3 = (K_SPEC == 4) ? (uint32_t)(uint8_t)__ldg(&d_l5d_ev[(size_t)a3 * 32u + lane]) : 0u;
                d_pack_lane = d0 | (d1 << 8) | (d2 << 16) | (d3 << 24);
            } else if (s_all & (1u << lane)) {
                const uint32_t low  = (1u << lane) - 1u;
                const uint32_t rk   = (uint32_t)__popc(s_all & low);
                const uint32_t bit  = 1u << lane;
                const uint32_t ridx = (bm0 & bit) ? (off0 + (uint32_t)__popc(bm0 & low))
                                    : (bm1 & bit) ? (off1 + (uint32_t)__popc(bm1 & low))
                                    : (bm2 & bit) ? (off2 + (uint32_t)__popc(bm2 & low))
                                    :               (off3 + (uint32_t)__popc(bm3 & low));
                s_dp4[warp][rk].x = ridx;
            }

            const uint4 *g0p = reinterpret_cast<const uint4*>(d_cl6g_ev_i8 + (size_t)a0 * CL6_STRIDE);
            const uint4 *g1p = reinterpret_cast<const uint4*>(d_cl6g_ev_i8 + (size_t)a1 * CL6_STRIDE);
            const uint4 *g2p = reinterpret_cast<const uint4*>(d_cl6g_ev_i8 + (size_t)a2 * CL6_STRIDE);
            const uint4 *g3p = reinterpret_cast<const uint4*>(d_cl6g_ev_i8 + (size_t)a3 * CL6_STRIDE);

            const uint32_t ovf3 = (w0 | w1 | w2 | w3) & 7u;
            const uint32_t cp0 = ((((w0 >>  8) & 255u) + ((w1 >>  8) & 255u) + ((w2 >>  8) & 255u) + ((w3 >>  8) & 255u)) > 256u) ? 1u : 0u;
            const uint32_t cp1 = ((((w0 >> 16) & 255u) + ((w1 >> 16) & 255u) + ((w2 >> 16) & 255u) + ((w3 >> 16) & 255u)) > 256u) ? 2u : 0u;
            const uint32_t cp2 = (((w0 >> 24) + (w1 >> 24) + (w2 >> 24) + (w3 >> 24)) > 256u) ? 4u : 0u;
            const uint32_t meta6 = ovf3 | ((cp0 | cp1 | cp2) << 3);

            uint32_t a_0 = 0u, a_1 = 0u, a_2 = 0u, a_3 = 0u, a_4 = 0u, a_5 = 0u, a_6 = 0u, a_7 = 0u;

            auto do_pair_fast = [&](uint32_t px0, uint32_t px1, uint32_t px2, uint32_t px3,
                                    uint32_t pz0, uint32_t pz1, uint32_t pz2, uint32_t pz3,
                                    uint32_t Kx, uint32_t Kz,
                                    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3) {
                int32_t sx0, sx1, sx2, sx3, sz0, sz1, sz2, sz3;
                c_sumk_i8x4<K_SPEC>(px0, px1, px2, px3, sx0, sx1, sx2, sx3);
                c_sumk_i8x4<K_SPEC>(pz0, pz1, pz2, pz3, sz0, sz1, sz2, sz3);
                r0 += ((uint32_t)sx0 ^ Kx) + ((uint32_t)sz0 ^ Kz);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1000)
                r1 += ((uint32_t)sx1 ^ c_add_imad(Kx, 1u, k_one)) + ((uint32_t)sz1 ^ c_add_imad(Kz, 1u, k_one));
                r2 = c_add_imad(c_add_imad(r2, (uint32_t)sx2 ^ c_add_imad(Kx, 2u, k_one), k_one),
                                (uint32_t)sz2 ^ c_add_imad(Kz, 2u, k_one), k_one);
                r3 = c_add_imad(c_add_imad(r3, (uint32_t)sx3 ^ c_add_imad(Kx, 3u, k_one), k_one),
                                (uint32_t)sz3 ^ c_add_imad(Kz, 3u, k_one), k_one);
#else
                r1 += ((uint32_t)sx1 ^ (Kx + 1u)) + ((uint32_t)sz1 ^ (Kz + 1u));
                r2 += ((uint32_t)sx2 ^ (Kx + 2u)) + ((uint32_t)sz2 ^ (Kz + 2u));
                r3 += ((uint32_t)sx3 ^ (Kx + 3u)) + ((uint32_t)sz3 ^ (Kz + 3u));
#endif
            };

            if (__builtin_expect(meta6 == 0u, 1)) {
                const uint4 w0_0 = __ldg(&g0p[lane]), w0_1 = __ldg(&g1p[lane]), w0_2 = __ldg(&g2p[lane]);
                uint4 w0_3 = {0u, 0u, 0u, 0u}; if constexpr (K_SPEC == 4) w0_3 = __ldg(&g3p[lane]);
                const uint4 w1_0 = __ldg(&g0p[32u + lane]), w1_1 = __ldg(&g1p[32u + lane]), w1_2 = __ldg(&g2p[32u + lane]);
                uint4 w1_3 = {0u, 0u, 0u, 0u}; if constexpr (K_SPEC == 4) w1_3 = __ldg(&g3p[32u + lane]);
                {
                    const uint32_t ci = lane * 16u;
                    const uint32_t K_lo = (lane < 3u) ? (7919u + ci) : (15798u + ci);
                    const uint32_t K_hi = (lane < 2u) ? (7927u + ci) : (15806u + ci);
                    do_pair_fast(w0_0.x, w0_1.x, w0_2.x, w0_3.x, w0_0.z, w0_1.z, w0_2.z, w0_3.z, K_lo,      K_hi,      a_0, a_1, a_2, a_3);
                    do_pair_fast(w0_0.y, w0_1.y, w0_2.y, w0_3.y, w0_0.w, w0_1.w, w0_2.w, w0_3.w, K_lo + 4u, K_hi + 4u, a_4, a_5, a_6, a_7);
                }
                uint4 w2_0 = {0u, 0u, 0u, 0u}, w2_1 = {0u, 0u, 0u, 0u}, w2_2 = {0u, 0u, 0u, 0u}, w2_3 = {0u, 0u, 0u, 0u};
                if (lane < 25u) {
                    w2_0 = __ldg(&g0p[64u + lane]); w2_1 = __ldg(&g1p[64u + lane]); w2_2 = __ldg(&g2p[64u + lane]);
                    if constexpr (K_SPEC == 4) w2_3 = __ldg(&g3p[64u + lane]);
                }
                {
                    const uint32_t ci = 512u + lane * 16u;
                    const uint32_t K_lo = (lane < 11u) ? (15798u + ci) : ((lane < 13u) ? (23077u + ci) : (30956u + ci));
                    const uint32_t K_hi = (lane < 10u) ? (15806u + ci) : ((lane < 13u) ? (23085u + ci) : (30964u + ci));
                    do_pair_fast(w1_0.x, w1_1.x, w1_2.x, w1_3.x, w1_0.z, w1_1.z, w1_2.z, w1_3.z, K_lo,      K_hi,      a_0, a_1, a_2, a_3);
                    do_pair_fast(w1_0.y, w1_1.y, w1_2.y, w1_3.y, w1_0.w, w1_1.w, w1_2.w, w1_3.w, K_lo + 4u, K_hi + 4u, a_4, a_5, a_6, a_7);
                }
                if (lane < 25u) {
                    const uint32_t ci = 1024u + lane * 16u;
                    const uint32_t K_lo = (lane < 21u) ? (30956u + ci) : (46154u + ci);
                    const uint32_t K_hi = K_lo + 8u;
                    do_pair_fast(w2_0.x, w2_1.x, w2_2.x, w2_3.x, w2_0.z, w2_1.z, w2_2.z, w2_3.z, K_lo,      K_hi,      a_0, a_1, a_2, a_3);
                    do_pair_fast(w2_0.y, w2_1.y, w2_2.y, w2_3.y, w2_0.w, w2_1.w, w2_2.w, w2_3.w, K_lo + 4u, K_hi + 4u, a_4, a_5, a_6, a_7);
                }
            } else {
                auto do_word_chk = [&](uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
                                       uint32_t ci, uint32_t K0, bool chk, bool nc_w,
                                       uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3) {
                    int32_t s0, s1, s2, s3;
                    const uint32_t sen = chk
                        ? (c_has_sentinel_i8x4(p0) | c_has_sentinel_i8x4(p1) | c_has_sentinel_i8x4(p2)
                           | ((K_SPEC == 4) ? c_has_sentinel_i8x4(p3) : 0u))
                        : 0u;
                    if (__builtin_expect(sen == 0u, 1)) {
                        c_sumk_i8x4<K_SPEC>(p0, p1, p2, p3, s0, s1, s2, s3);
                    } else {
                        auto ex = [&](uint32_t off) -> int32_t {
                            int32_t s = (int32_t)__ldg(&d_cl6g_ev_fb[(size_t)a0 * CL6_STRIDE + off])
                                      + (int32_t)__ldg(&d_cl6g_ev_fb[(size_t)a1 * CL6_STRIDE + off])
                                      + (int32_t)__ldg(&d_cl6g_ev_fb[(size_t)a2 * CL6_STRIDE + off]);
                            if constexpr (K_SPEC == 4) s += (int32_t)__ldg(&d_cl6g_ev_fb[(size_t)a3 * CL6_STRIDE + off]);
                            return s;
                        };
                        s0 = ex(ci + 0u); s1 = ex(ci + 1u); s2 = ex(ci + 2u); s3 = ex(ci + 3u);
                    }
                    if (nc_w) { s0 = neb_clip256(s0); s1 = neb_clip256(s1); s2 = neb_clip256(s2); s3 = neb_clip256(s3); }
                    r0 += (uint32_t)s0 ^ (K0 + 0u);
                    r1 += (uint32_t)s1 ^ (K0 + 1u);
                    r2 += (uint32_t)s2 ^ (K0 + 2u);
                    r3 += (uint32_t)s3 ^ (K0 + 3u);
                };
                #pragma unroll 1
                for (uint32_t w = 0u; w < 3u; ++w) {
                    if (w == 2u && lane >= 25u) break;
                    const uint32_t wi = w * 32u + lane, ci = wi * 16u;
                    const uint4 v0 = __ldg(&g0p[wi]), v1 = __ldg(&g1p[wi]), v2 = __ldg(&g2p[wi]);
                    uint4 v3 = {0u, 0u, 0u, 0u};
                    if constexpr (K_SPEC == 4) v3 = __ldg(&g3p[wi]);
                    const bool chk  = ((meta6 >> w) & 1u) != 0u;
                    const bool nc_w = chk || (((meta6 >> (w + 3u)) & 1u) != 0u);
                    const uint32_t K_lo = (ci < 48u) ? (7919u + ci) : (ci < 688u) ? (15798u + ci) : (ci < 720u) ? (23077u + ci) : (ci < 1360u) ? (30956u + ci) : (46154u + ci);
                    const uint32_t ci8 = ci + 8u;
                    const uint32_t K_hi = (ci8 < 40u) ? (7919u + ci8) : (ci8 < 680u) ? (15798u + ci8) : (ci8 < 720u) ? (23077u + ci8) : (ci8 < 1360u) ? (30956u + ci8) : (46154u + ci8);
                    do_word_chk(v0.x, v1.x, v2.x, v3.x, ci +  0u, K_lo,      chk, nc_w, a_0, a_1, a_2, a_3);
                    do_word_chk(v0.y, v1.y, v2.y, v3.y, ci +  4u, K_lo + 4u, chk, nc_w, a_4, a_5, a_6, a_7);
                    do_word_chk(v0.z, v1.z, v2.z, v3.z, ci +  8u, K_hi,      chk, nc_w, a_0, a_1, a_2, a_3);
                    do_word_chk(v0.w, v1.w, v2.w, v3.w, ci + 12u, K_hi + 4u, chk, nc_w, a_4, a_5, a_6, a_7);
                }
            }

            // Burst 2: Issue L4 loads ONLY if m_ov != 0!
            uint4 q0 = {0u,0u,0u,0u}, q1 = {0u,0u,0u,0u}, q2 = {0u,0u,0u,0u}, q3 = {0u,0u,0u,0u};
            uint2 h0 = {0u,0u}, h1 = {0u,0u}, h2 = {0u,0u}, h3 = {0u,0u};
            uint2 p8q0 = {0u,0u}, p8q1 = {0u,0u}, p8q2 = {0u,0u}, p8q3 = {0u,0u};
            uint32_t p8h0 = 0u, p8h1 = 0u, p8h2 = 0u, p8h3 = 0u;
            if (m_ov) {
                if constexpr (SMALL_L2) {
                    (void)d_l5in_ev_p4;
                    const uint2 *u2_0 = reinterpret_cast<const uint2*>(d_l5in_ev_p8 + (size_t)a0 * 96u);
                    const uint2 *u2_1 = reinterpret_cast<const uint2*>(d_l5in_ev_p8 + (size_t)a1 * 96u);
                    const uint2 *u2_2 = reinterpret_cast<const uint2*>(d_l5in_ev_p8 + (size_t)a2 * 96u);
                    const uint2 *u2_3 = reinterpret_cast<const uint2*>(d_l5in_ev_p8 + (size_t)a3 * 96u);
                    p8q0 = __ldg(&u2_0[lane]); p8q1 = __ldg(&u2_1[lane]); p8q2 = __ldg(&u2_2[lane]);
                    if constexpr (K_SPEC == 4) p8q3 = __ldg(&u2_3[lane]);
                    p8h0 = __ldg(&d_l5in_ev_p8[(size_t)a0 * 96u + 64u + lane]);
                    p8h1 = __ldg(&d_l5in_ev_p8[(size_t)a1 * 96u + 64u + lane]);
                    p8h2 = __ldg(&d_l5in_ev_p8[(size_t)a2 * 96u + 64u + lane]);
                    if constexpr (K_SPEC == 4) p8h3 = __ldg(&d_l5in_ev_p8[(size_t)a3 * 96u + 64u + lane]);
                } else {
                    (void)d_l5in_ev_p8;
                    const uint4 *u4_0 = reinterpret_cast<const uint4*>(d_l5in_ev_p4 + (size_t)a0 * 192u);
                    const uint4 *u4_1 = reinterpret_cast<const uint4*>(d_l5in_ev_p4 + (size_t)a1 * 192u);
                    const uint4 *u4_2 = reinterpret_cast<const uint4*>(d_l5in_ev_p4 + (size_t)a2 * 192u);
                    const uint4 *u4_3 = reinterpret_cast<const uint4*>(d_l5in_ev_p4 + (size_t)a3 * 192u);
                    const uint2 *u2_0 = reinterpret_cast<const uint2*>(d_l5in_ev_p4 + (size_t)a0 * 192u + 128u);
                    const uint2 *u2_1 = reinterpret_cast<const uint2*>(d_l5in_ev_p4 + (size_t)a1 * 192u + 128u);
                    const uint2 *u2_2 = reinterpret_cast<const uint2*>(d_l5in_ev_p4 + (size_t)a2 * 192u + 128u);
                    const uint2 *u2_3 = reinterpret_cast<const uint2*>(d_l5in_ev_p4 + (size_t)a3 * 192u + 128u);
                    q0 = __ldg(&u4_0[lane]); q1 = __ldg(&u4_1[lane]); q2 = __ldg(&u4_2[lane]);
                    if constexpr (K_SPEC == 4) q3 = __ldg(&u4_3[lane]);
                    h0 = __ldg(&u2_0[lane]); h1 = __ldg(&u2_1[lane]); h2 = __ldg(&u2_2[lane]);
                    if constexpr (K_SPEC == 4) h3 = __ldg(&u2_3[lane]);
                }
            }

            // 7-shfl butterfly overlaps with L4 L2 loads
            const uint32_t b0 = lane & 1u;
            uint32_t bf0 = (b0 ? a_1 : a_0) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? a_0 : a_1, 1);
            uint32_t bf1 = (b0 ? a_3 : a_2) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? a_2 : a_3, 1);
            uint32_t bf2 = (b0 ? a_5 : a_4) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? a_4 : a_5, 1);
            uint32_t bf3 = (b0 ? a_7 : a_6) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? a_6 : a_7, 1);
            const uint32_t b1 = lane & 2u;
            uint32_t br0 = (b1 ? bf1 : bf0) + __shfl_xor_sync(0xFFFFFFFFu, b1 ? bf0 : bf1, 2);
            uint32_t br1 = (b1 ? bf3 : bf2) + __shfl_xor_sync(0xFFFFFFFFu, b1 ? bf2 : bf3, 2);
            const uint32_t b2 = lane & 4u;
            uint32_t acc = ((lane < 8u) ? c_D0_L4[lane] : 0u)
                         + ((b2 ? br1 : br0) + __shfl_xor_sync(0xFFFFFFFFu, b2 ? br0 : br1, 4));

            __syncwarp();
            if (n_sing) {
                const uint32_t sub = lane >> 3;
                const uint32_t c8  = lane & 7u;
                uint32_t k = sub;
                #pragma unroll 1
                for (; k + 4u < n_sing; k += 8u) {
                    const uint32_t v0 = __ldg(&d_l4_row_ev[(size_t)s_dp4[warp][k     ].x * 8u + c8]);
                    const uint32_t v1 = __ldg(&d_l4_row_ev[(size_t)s_dp4[warp][k + 4u].x * 8u + c8]);
                    acc += v0 + v1;
                }
                if (k < n_sing) acc += __ldg(&d_l4_row_ev[(size_t)s_dp4[warp][k].x * 8u + c8]);
            }

            if (m_ov) {
                if (n_sing) __syncwarp();
                if (m_ov & (1u << lane)) {
                    const uint32_t A0l = lane * 768u + 39424u;
                    if constexpr (SMALL_L2) {
                        const uint32_t bi_l = (uint32_t)__dp4a((int32_t)d_pack_lane, (int32_t)0xF8F8F8F8u, 0);
                        s_dp4[warp][lane] = make_uint4(d_pack_lane, bi_l, A0l, A0l + 256u);
                    } else {
                        s_dp4[warp][lane] = make_uint4(d_pack_lane, A0l, A0l + 256u, A0l + 512u);
                    }
                }
                __syncwarp();
                const uint32_t o_cnt = (uint32_t)__popc(m_ov);
                const uint32_t o_sum = c_osum_popc(m_ov);
                uint32_t acc0 = acc - (o_cnt * (24u * (lane + 39595u) + 8832u) + o_sum * 18432u);
                uint32_t acc1 = 0u;

                int32_t xp[24];
                if constexpr (SMALL_L2) {
                    auto xp_p8 = [&](uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3, int dst) {
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const uint32_t sh = (uint32_t)(h * 4);
                            c_xpose_g<K_SPEC>(
                                (p0 >> sh) & 0x0F0F0F0Fu, (p1 >> sh) & 0x0F0F0F0Fu,
                                (p2 >> sh) & 0x0F0F0F0Fu, (p3 >> sh) & 0x0F0F0F0Fu,
                                xp[dst + h * 4 + 0], xp[dst + h * 4 + 1],
                                xp[dst + h * 4 + 2], xp[dst + h * 4 + 3]);
                        }
                    };
                    xp_p8(p8q0.x, p8q1.x, p8q2.x, p8q3.x, 0);
                    xp_p8(p8q0.y, p8q1.y, p8q2.y, p8q3.y, 8);
                    xp_p8(p8h0,   p8h1,   p8h2,   p8h3,   16);
                } else {
                    c_xpose_g<K_SPEC>(q0.x, q1.x, q2.x, q3.x, xp[ 0], xp[ 1], xp[ 2], xp[ 3]);
                    c_xpose_g<K_SPEC>(q0.y, q1.y, q2.y, q3.y, xp[ 4], xp[ 5], xp[ 6], xp[ 7]);
                    c_xpose_g<K_SPEC>(q0.z, q1.z, q2.z, q3.z, xp[ 8], xp[ 9], xp[10], xp[11]);
                    c_xpose_g<K_SPEC>(q0.w, q1.w, q2.w, q3.w, xp[12], xp[13], xp[14], xp[15]);
                    c_xpose_g<K_SPEC>(h0.x, h1.x, h2.x, h3.x, xp[16], xp[17], xp[18], xp[19]);
                    c_xpose_g<K_SPEC>(h0.y, h1.y, h2.y, h3.y, xp[20], xp[21], xp[22], xp[23]);
                }

                uint32_t Ls[8] = {
                    (171u + lane +   0u) & 255u, (171u + lane +  32u) & 255u,
                    (171u + lane +  64u) & 255u, (171u + lane +  96u) & 255u,
                    (171u + lane + 128u) & 255u, (171u + lane + 160u) & 255u,
                    (171u + lane + 192u) & 255u, (171u + lane + 224u) & 255u
                };
                #pragma unroll
                for (int k = 0; k < 8; ++k) asm("" : "+r"(Ls[k]));
                const uint32_t adj = (lane >= 21u) ? 256u : 0u;

                uint32_t m = m_ov;
                while (m & (m - 1u)) {
                    const uint32_t o0 = (uint32_t)(__ffs((int)m) - 1); m &= m - 1u;
                    const uint32_t o1 = (uint32_t)(__ffs((int)m) - 1); m &= m - 1u;
                    const uint4 u0 = s_dp4[warp][o0], u1 = s_dp4[warp][o1];
                    const int32_t dp0 = (int32_t)u0.x, dp1 = (int32_t)u1.x;
                    const int32_t bi0 = SMALL_L2 ? (int32_t)u0.y : 0;
                    const int32_t bi1 = SMALL_L2 ? (int32_t)u1.y : 0;
                    const uint32_t A0 = SMALL_L2 ? u0.z : u0.y;
                    const uint32_t A1 = SMALL_L2 ? u0.w : u0.z;
                    const uint32_t A2 = SMALL_L2 ? (u0.w + 256u) : u0.w;
                    const uint32_t A3 = A2 + 256u;
                    const uint32_t B0 = SMALL_L2 ? u1.z : u1.y;
                    const uint32_t B1 = SMALL_L2 ? u1.w : u1.z;
                    const uint32_t B2 = SMALL_L2 ? (u1.w + 256u) : u1.w;
                    const uint32_t B3 = B2 + 256u;
                    const uint32_t A0a = A0 + adj, A1a = A1 + adj, A2a = A2 + adj;
                    const uint32_t B0a = B0 + adj, B1a = B1 + adj, B2a = B2 + adj;
                    const uint32_t As[24] = {
                        A0, A0, A0a, A1, A1, A1, A1, A1,  A1, A1, A1a, A2, A2, A2, A2, A2,  A2, A2, A2a, A3, A3, A3, A3, A3
                    };
                    const uint32_t Bs[24] = {
                        B0, B0, B0a, B1, B1, B1, B1, B1,  B1, B1, B1a, B2, B2, B2, B2, B2,  B2, B2, B2a, B3, B3, B3, B3, B3
                    };
                    #pragma unroll
                    for (int r = 0; r < 24; ++r) {
                        uint32_t t0 = ((uint32_t)__dp4a(dp0, xp[r], bi0) ^ As[r]) ^ Ls[r & 7];
                        uint32_t t1 = ((uint32_t)__dp4a(dp1, xp[r], bi1) ^ Bs[r]) ^ Ls[r & 7];
                        if (r & 1) acc1 += t0 + t1;
                        else       acc0 += t0 + t1;
                    }
                }
                if (m) {
                    const uint32_t o = (uint32_t)(__ffs((int)m) - 1);
                    const uint4 u = s_dp4[warp][o];
                    const int32_t dp = (int32_t)u.x;
                    const int32_t bi = SMALL_L2 ? (int32_t)u.y : 0;
                    const uint32_t B0 = SMALL_L2 ? u.z : u.y;
                    const uint32_t B1 = SMALL_L2 ? u.w : u.z;
                    const uint32_t B2 = SMALL_L2 ? (u.w + 256u) : u.w;
                    const uint32_t B3 = B2 + 256u;
                    const uint32_t B0a = B0 + adj, B1a = B1 + adj, B2a = B2 + adj;
                    const uint32_t Bs[24] = {
                        B0, B0, B0a, B1, B1, B1, B1, B1,  B1, B1, B1a, B2, B2, B2, B2, B2,  B2, B2, B2a, B3, B3, B3, B3, B3
                    };
                    #pragma unroll
                    for (int r = 0; r < 24; r += 2) {
                        uint32_t t0 = ((uint32_t)__dp4a(dp, xp[r],      bi) ^ Bs[r])      ^ Ls[r & 7];
                        uint32_t t1 = ((uint32_t)__dp4a(dp, xp[r + 1],  bi) ^ Bs[r + 1])  ^ Ls[(r + 1) & 7];
                        if (r & 2) acc1 += t0 + t1;
                        else       acc0 += t0 + t1;
                    }
                }
                acc = acc0 + acc1;
            }
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
            if (lane < 8u) s_d0[warp][lane][b ^ lane] = acc;
        }
        __syncwarp();

        if (lane < n_in) {
            uint32_t d_ev[8], d_lu[8], key[8];
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) d_ev[w] = s_d0[warp][w][lane ^ w];
            const uint32_t nonce = s_nonce[warp][lane];
            const uint32_t a1_k  = s_a1k[warp][lane];
            const uint32_t k_lu  = (K_SPEC == 4 && ALLOW_TRIPLE_LUT) ? ((a1_k >> 29) & 3u) : ((a1_k >> 29) & 7u);
            if (k_lu == 0u) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) d_lu[j] = c_D0[j];
            } else if (k_lu == 1u) {
                const uint32_t s1 = a1_k & 0x1FFFu;
                const uint4 *sp = reinterpret_cast<const uint4*>(&d_single_lut[(size_t)s1 * 8u]);
                const uint4 v0 = __ldg(&sp[0]), v1 = __ldg(&sp[1]);
                d_lu[0]=v0.x; d_lu[1]=v0.y; d_lu[2]=v0.z; d_lu[3]=v0.w;
                d_lu[4]=v1.x; d_lu[5]=v1.y; d_lu[6]=v1.z; d_lu[7]=v1.w;
            } else if constexpr (ALLOW_TRIPLE_LUT) {
                if (k_lu == 2u) {
                    if constexpr (ALLOW_PAIR_LUT) {
                        uint32_t x = a1_k & 0x1FFFu, y = (a1_k >> 13) & 0x1FFFu;
                        if (x > y) { uint32_t t = x; x = y; y = t; }
                        const uint64_t pi = neb_pair_idx(x, y, M_lut) * 8ull;
                        if constexpr (SWAP_SLOTS) {
                            c_ld_pair0_32B_p5(&d_pair_lut[pi], d_lu);
                        } else {
                            const uint4 *pp = reinterpret_cast<const uint4*>(&d_pair_lut[pi]);
                            const uint4 v0 = c_ld_pair1_v4<SMALL_L2>(&pp[0]), v1 = c_ld_pair1_v4<SMALL_L2>(&pp[1]);
                            d_lu[0]=v0.x; d_lu[1]=v0.y; d_lu[2]=v0.z; d_lu[3]=v0.w;
                            d_lu[4]=v1.x; d_lu[5]=v1.y; d_lu[6]=v1.z; d_lu[7]=v1.w;
                        }
                    }
                } else {
                    uint32_t x = a1_k & 0x1FFFu, y = (a1_k >> 13) & 0x1FFFu;
                    uint32_t raw_a23 = SMALL_L2 ? __ldg(&d_eval_q[base + lane].a0_23) : reg_a23;
                    uint32_t z = ((K_SPEC == 4) ? (raw_a23 >> 13) : (raw_a23 >> 16)) & 0x1FFFu;
                    if (x > y) { uint32_t t = x; x = y; y = t; }
                    if (y > z) { uint32_t t = y; y = z; z = t; }
                    if (x > y) { uint32_t t = x; x = y; y = t; }
                    c_ld_pair0_32B_p5(&d_triple_lut[neb_triple_idx(x, y, z) * 8ull], d_lu);
                }
            } else if constexpr (ALLOW_PAIR_LUT) {
                uint32_t x = a1_k & 0x1FFFu, y = (a1_k >> 13) & 0x1FFFu;
                if (x > y) { uint32_t t = x; x = y; y = t; }
                const uint64_t pi = neb_pair_idx(x, y, M_lut) * 8ull;
                if constexpr (SWAP_SLOTS) {
                    c_ld_pair0_32B_p5(&d_pair_lut[pi], d_lu);
                } else {
                    const uint4 *pp = reinterpret_cast<const uint4*>(&d_pair_lut[pi]);
                    const uint4 v0 = c_ld_pair1_v4<SMALL_L2>(&pp[0]), v1 = c_ld_pair1_v4<SMALL_L2>(&pp[1]);
                    d_lu[0]=v0.x; d_lu[1]=v0.y; d_lu[2]=v0.z; d_lu[3]=v0.w;
                    d_lu[4]=v1.x; d_lu[5]=v1.y; d_lu[6]=v1.z; d_lu[7]=v1.w;
                }
            }
            if constexpr (!ALLOW_TRIPLE_LUT) (void)d_triple_lut;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
            c_b3_header_key_s1(c_pre, nonce, key, k_one);
            const bool hit = SWAP_SLOTS
                ? c_b3_combined_le_fast_s1(d_lu, d_ev, key, k_one)
                : c_b3_combined_le_fast_s1(d_ev, d_lu, key, k_one);
#else
            c_b3_header_key_fma(c_pre, nonce, key, k_one);
            const bool hit = SWAP_SLOTS
                ? c_b3_combined_le_fast(d_lu, d_ev, key, k_one)
                : c_b3_combined_le_fast(d_ev, d_lu, key, k_one);
#endif
            if (hit) c_record_hit(nonce, d_hits, max_hits);
        }
        __syncwarp();
    }
#else
    (void)n_cand; (void)M_lut; (void)d_work_ctr; (void)d_eval_q; (void)d_l5d_ev;
    (void)d_meta4_ev; (void)d_l4_row_ev;
    (void)d_l5in_ev_p4; (void)d_l5in_ev_p8; (void)d_cl6g_ev_i8;
    (void)d_cl6g_ev_fb; (void)d_single_lut; (void)d_pair_lut; (void)d_triple_lut; (void)d_hits;
    (void)max_hits; (void)k_one; (void)d_abort;
#endif
}

// ============================================================================
// STAGE 2B-PS (P6 sm_80+ !SMALL_L2): Self-Adaptive Pair+Single k0=3
// Uses c = argmin popc(d5m) + d_pair0(a,bb) evict-first + CL6 delta + m_ov/m_only L4
// ============================================================================
template <bool ALLOW_PAIR_LUT, bool SWAP_SLOTS = false>
__global__ void __launch_bounds__(256, 4) k_stage2_pair_single_k3_sm120(
    uint32_t n_cand,
    uint32_t M_ev,
    uint32_t M_lut,
    uint32_t *__restrict__ d_work_ctr,
    const CandJob  *__restrict__ d_eval_q,
    const uint32_t *__restrict__ d_pair_ev,
    const uint32_t *__restrict__ d_d5m_ev,
    const int8_t   *__restrict__ d_l5d_ev,
    const uint32_t *__restrict__ d_l5in_ev_p4,
    const uint32_t *__restrict__ d_cl6_meta_ev,
    const int8_t   *__restrict__ d_cl6g_ev_i8,
    const int16_t  *__restrict__ d_cl6g_ev_fb,
    const uint32_t *__restrict__ d_single_lut,
    const uint32_t *__restrict__ d_pair_lut,
    uint32_t       *__restrict__ d_hits,
    uint32_t max_hits,
    uint32_t k_one,
    const volatile uint32_t *d_abort)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ uint32_t s_d0[8][8][32];
    __shared__ uint32_t s_nonce[8][32];
    __shared__ uint32_t s_a1k[8][32];
    __shared__ uint32_t s_a01[8][32];
    __shared__ uint32_t s_a23[8][32];
    __shared__ uint4    s_dp4[8][32]; // {dp_ab, dp_abc, B0, B1}

    const uint32_t warp = __shfl_sync(0xFFFFFFFFu, threadIdx.x >> 5, 0);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t total_batches = (n_cand + 31u) >> 5;
    const uint32_t total_warps   = gridDim.x * 8u;
    const uint32_t warp_gid      = blockIdx.x * 8u + warp;
    const uint64_t pol = c_evict_first_policy();
    (void)d_work_ctr;

    for (uint32_t batch = warp_gid; batch < total_batches; batch += total_warps) {
        if (batch >= total_warps && ((batch & 63u) == 0u) && d_abort) {
            uint32_t ab = (lane == 0u) ? *d_abort : 0u;
            if (__shfl_sync(0xFFFFFFFFu, ab, 0)) break;
        }

        const uint32_t base = batch << 5;
        const uint32_t n_in = (n_cand - base < 32u) ? (n_cand - base) : 32u;

        if (lane < n_in) {
            const uint4 jv = __ldcs(reinterpret_cast<const uint4*>(&d_eval_q[base + lane]));
            s_nonce[warp][lane] = jv.x;
            s_a01[warp][lane]   = jv.y;
            s_a23[warp][lane]   = jv.z;
            s_a1k[warp][lane]   = jv.w;
        }
        __syncwarp();

        for (uint32_t b = 0u; b < n_in; ++b) {
            const uint32_t a01 = s_a01[warp][b];
            const uint32_t a23 = s_a23[warp][b];
            uint32_t a = a01 & 0xFFFFu, bb = a01 >> 16, c = a23 & 0xFFFFu;
            uint32_t ma = __ldg(&d_d5m_ev[a]), mb = __ldg(&d_d5m_ev[bb]), mc = __ldg(&d_d5m_ev[c]);
            uint32_t pa = (uint32_t)__popc(ma), pb = (uint32_t)__popc(mb), pc = (uint32_t)__popc(mc);
            if (pa < pc) { uint32_t t=a; a=c; c=t; t=ma; ma=mc; mc=t; t=pa; pa=pc; pc=t; }
            if (pb < pc) { uint32_t t=bb; bb=c; c=t; t=mb; mb=mc; mc=t; }
            if (a > bb)  { uint32_t t=a; a=bb; bb=t; t=ma; ma=mb; mb=t; }

            // Prefetch d_pair_ev(a, bb) evict-first at top of loop (overlaps ~1100 compute cycles!)
            const uint32_t base_term = (lane < 8u)
                ? c_ld_pair0_u32(&d_pair_ev[neb_pair_idx(a, bb, M_ev) * 8ull + lane], pol) : 0u;

            const uint32_t cm0 = __ldg(&d_cl6_meta_ev[a]), cm1 = __ldg(&d_cl6_meta_ev[bb]), cm2 = __ldg(&d_cl6_meta_ev[c]);
            const uint32_t ovf12 = (cm0 | cm1 | cm2) & 0x0FFFu;
            const uint32_t max_sum = (cm0 >> 16) + (cm1 >> 16) + (cm2 >> 16);
            const uint4 *g0p = reinterpret_cast<const uint4*>(d_cl6g_ev_i8 + (size_t)a * CL6_STRIDE);
            const uint4 *g1p = reinterpret_cast<const uint4*>(d_cl6g_ev_i8 + (size_t)bb * CL6_STRIDE);
            const uint4 *g2p = reinterpret_cast<const uint4*>(d_cl6g_ev_i8 + (size_t)c * CL6_STRIDE);

            uint32_t a_0 = 0u, a_1 = 0u, a_2 = 0u, a_3 = 0u, a_4 = 0u, a_5 = 0u, a_6 = 0u, a_7 = 0u;
            auto do_dw = [&](uint32_t p0, uint32_t p1, uint32_t p2, uint32_t K0, bool nc,
                             uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3) {
                const uint32_t t01_lo = __byte_perm(p0, p1, 0x5140u), t01_hi = __byte_perm(p0, p1, 0x7362u);
                const int32_t q0 = (int32_t)__byte_perm(t01_lo, p2, 0x0410u), q1 = (int32_t)__byte_perm(t01_lo, p2, 0x0532u);
                const int32_t q2 = (int32_t)__byte_perm(t01_hi, p2, 0x0610u), q3 = (int32_t)__byte_perm(t01_hi, p2, 0x0732u);
                int32_t ab0 = __dp4a(q0, 0x00000101, 0), abc0 = __dp4a(q0, 0x00010101, 0);
                int32_t ab1 = __dp4a(q1, 0x00000101, 0), abc1 = __dp4a(q1, 0x00010101, 0);
                int32_t ab2 = __dp4a(q2, 0x00000101, 0), abc2 = __dp4a(q2, 0x00010101, 0);
                int32_t ab3 = __dp4a(q3, 0x00000101, 0), abc3 = __dp4a(q3, 0x00010101, 0);
                if (nc) {
                    ab0 = neb_clip256(ab0); abc0 = neb_clip256(abc0); ab1 = neb_clip256(ab1); abc1 = neb_clip256(abc1);
                    ab2 = neb_clip256(ab2); abc2 = neb_clip256(abc2); ab3 = neb_clip256(ab3); abc3 = neb_clip256(abc3);
                }
                r0 += ((uint32_t)abc0 ^ (K0 + 0u)) - ((uint32_t)ab0 ^ (K0 + 0u));
                r1 += ((uint32_t)abc1 ^ (K0 + 1u)) - ((uint32_t)ab1 ^ (K0 + 1u));
                r2 += ((uint32_t)abc2 ^ (K0 + 2u)) - ((uint32_t)ab2 ^ (K0 + 2u));
                r3 += ((uint32_t)abc3 ^ (K0 + 3u)) - ((uint32_t)ab3 ^ (K0 + 3u));
            };
            auto run_cl6 = [&](bool nc) {
                const uint4 w0_0 = __ldg(&g0p[lane]), w0_1 = __ldg(&g1p[lane]), w0_2 = __ldg(&g2p[lane]);
                const uint4 w1_0 = __ldg(&g0p[32u + lane]), w1_1 = __ldg(&g1p[32u + lane]), w1_2 = __ldg(&g2p[32u + lane]);
                {
                    const uint32_t ci = lane * 16u, K_lo = (lane < 3u) ? (7919u + ci) : (15798u + ci), K_hi = (lane < 2u) ? (7927u + ci) : (15806u + ci);
                    do_dw(w0_0.x, w0_1.x, w0_2.x, K_lo,      nc, a_0, a_1, a_2, a_3);
                    do_dw(w0_0.y, w0_1.y, w0_2.y, K_lo + 4u, nc, a_4, a_5, a_6, a_7);
                    do_dw(w0_0.z, w0_1.z, w0_2.z, K_hi,      nc, a_0, a_1, a_2, a_3);
                    do_dw(w0_0.w, w0_1.w, w0_2.w, K_hi + 4u, nc, a_4, a_5, a_6, a_7);
                }
                uint4 w2_0 = {0u, 0u, 0u, 0u}, w2_1 = {0u, 0u, 0u, 0u}, w2_2 = {0u, 0u, 0u, 0u};
                if (lane < 25u) {
                    w2_0 = __ldg(&g0p[64u + lane]); w2_1 = __ldg(&g1p[64u + lane]); w2_2 = __ldg(&g2p[64u + lane]);
                }
                {
                    const uint32_t ci = 512u + lane * 16u;
                    const uint32_t K_lo = (lane < 11u) ? (15798u + ci) : ((lane < 13u) ? (23077u + ci) : (30956u + ci));
                    const uint32_t K_hi = (lane < 10u) ? (15806u + ci) : ((lane < 13u) ? (23085u + ci) : (30964u + ci));
                    do_dw(w1_0.x, w1_1.x, w1_2.x, K_lo,      nc, a_0, a_1, a_2, a_3);
                    do_dw(w1_0.y, w1_1.y, w1_2.y, K_lo + 4u, nc, a_4, a_5, a_6, a_7);
                    do_dw(w1_0.z, w1_1.z, w1_2.z, K_hi,      nc, a_0, a_1, a_2, a_3);
                    do_dw(w1_0.w, w1_1.w, w1_2.w, K_hi + 4u, nc, a_4, a_5, a_6, a_7);
                }
                if (lane < 25u) {
                    const uint32_t ci = 1024u + lane * 16u, K_lo = (lane < 21u) ? (30956u + ci) : (46154u + ci), K_hi = K_lo + 8u;
                    do_dw(w2_0.x, w2_1.x, w2_2.x, K_lo,      nc, a_0, a_1, a_2, a_3);
                    do_dw(w2_0.y, w2_1.y, w2_2.y, K_lo + 4u, nc, a_4, a_5, a_6, a_7);
                    do_dw(w2_0.z, w2_1.z, w2_2.z, K_hi,      nc, a_0, a_1, a_2, a_3);
                    do_dw(w2_0.w, w2_1.w, w2_2.w, K_hi + 4u, nc, a_4, a_5, a_6, a_7);
                }
            };
            if (__builtin_expect(ovf12 == 0u, 1)) {
                if (__builtin_expect(max_sum <= 256u, 1)) run_cl6(false);
                else                                      run_cl6(true);
            } else {
                auto do_dw_chk = [&](uint32_t p0, uint32_t p1, uint32_t p2,
                                     uint32_t ci, uint32_t K0, bool chk,
                                     uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3) {
                    const uint32_t sen = chk
                        ? (c_has_sentinel_i8x4(p0) | c_has_sentinel_i8x4(p1) | c_has_sentinel_i8x4(p2))
                        : 0u;
                    if (__builtin_expect(sen == 0u, 1)) {
                        do_dw(p0, p1, p2, K0, true, r0, r1, r2, r3);
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const int32_t gab = (int32_t)__ldg(&d_cl6g_ev_fb[(size_t)a  * CL6_STRIDE + ci + j])
                                              + (int32_t)__ldg(&d_cl6g_ev_fb[(size_t)bb * CL6_STRIDE + ci + j]);
                            const int32_t g3  = gab + (int32_t)__ldg(&d_cl6g_ev_fb[(size_t)c * CL6_STRIDE + ci + j]);
                            const uint32_t dv = ((uint32_t)neb_clip256(g3) ^ (K0 + j)) - ((uint32_t)neb_clip256(gab) ^ (K0 + j));
                            if (j == 0u) r0 += dv; else if (j == 1u) r1 += dv; else if (j == 2u) r2 += dv; else r3 += dv;
                        }
                    }
                };
                #pragma unroll 1
                for (uint32_t w = 0u; w < 3u; ++w) {
                    if (w == 2u && lane >= 25u) break;
                    const uint32_t wi = w * 32u + lane, ci = wi * 16u;
                    const uint4 v0 = __ldg(&g0p[wi]), v1 = __ldg(&g1p[wi]), v2 = __ldg(&g2p[wi]);
                    const bool chk = ((ovf12 >> (ci >> 7)) & 1u) != 0u;
                    const uint32_t K_lo = (ci < 48u) ? (7919u + ci) : (ci < 688u) ? (15798u + ci) : (ci < 720u) ? (23077u + ci) : (ci < 1360u) ? (30956u + ci) : (46154u + ci);
                    const uint32_t ci8 = ci + 8u;
                    const uint32_t K_hi = (ci8 < 40u) ? (7919u + ci8) : (ci8 < 680u) ? (15798u + ci8) : (ci8 < 720u) ? (23077u + ci8) : (ci8 < 1360u) ? (30956u + ci8) : (46154u + ci8);
                    do_dw_chk(v0.x, v1.x, v2.x, ci +  0u, K_lo,      chk, a_0, a_1, a_2, a_3);
                    do_dw_chk(v0.y, v1.y, v2.y, ci +  4u, K_lo + 4u, chk, a_4, a_5, a_6, a_7);
                    do_dw_chk(v0.z, v1.z, v2.z, ci +  8u, K_hi,      chk, a_0, a_1, a_2, a_3);
                    do_dw_chk(v0.w, v1.w, v2.w, ci + 12u, K_hi + 4u, chk, a_4, a_5, a_6, a_7);
                }
            }

            uint4 v0 = {0u,0u,0u,0u}, v1 = {0u,0u,0u,0u}, v2 = {0u,0u,0u,0u};
            uint2 h0 = {0u,0u}, h1 = {0u,0u}, h2 = {0u,0u};
            if (mc) {
                const uint32_t da = (uint32_t)(uint8_t)__ldg(&d_l5d_ev[(size_t)a  * 32u + lane]);
                const uint32_t db = (uint32_t)(uint8_t)__ldg(&d_l5d_ev[(size_t)bb * 32u + lane]);
                const uint32_t dc = (uint32_t)(uint8_t)__ldg(&d_l5d_ev[(size_t)c  * 32u + lane]);
                const uint32_t dp_ab = da | (db << 8), dp_abc = dp_ab | (dc << 16), B0l = lane * 768u + 39424u;
                s_dp4[warp][lane] = make_uint4(dp_ab, dp_abc, B0l, B0l + 256u);
                const uint4 *u4_0 = reinterpret_cast<const uint4*>(d_l5in_ev_p4 + (size_t)a  * 192u);
                const uint4 *u4_1 = reinterpret_cast<const uint4*>(d_l5in_ev_p4 + (size_t)bb * 192u);
                const uint4 *u4_2 = reinterpret_cast<const uint4*>(d_l5in_ev_p4 + (size_t)c  * 192u);
                const uint2 *u2_0 = reinterpret_cast<const uint2*>(d_l5in_ev_p4 + (size_t)a  * 192u + 128u);
                const uint2 *u2_1 = reinterpret_cast<const uint2*>(d_l5in_ev_p4 + (size_t)bb * 192u + 128u);
                const uint2 *u2_2 = reinterpret_cast<const uint2*>(d_l5in_ev_p4 + (size_t)c  * 192u + 128u);
                v0 = __ldg(&u4_0[lane]); v1 = __ldg(&u4_1[lane]); v2 = __ldg(&u4_2[lane]);
                h0 = __ldg(&u2_0[lane]); h1 = __ldg(&u2_1[lane]); h2 = __ldg(&u2_2[lane]);
            }

            const uint32_t b0 = lane & 1u;
            uint32_t q0 = (b0 ? a_1 : a_0) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? a_0 : a_1, 1);
            uint32_t q1 = (b0 ? a_3 : a_2) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? a_2 : a_3, 1);
            uint32_t q2 = (b0 ? a_5 : a_4) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? a_4 : a_5, 1);
            uint32_t q3 = (b0 ? a_7 : a_6) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? a_6 : a_7, 1);
            const uint32_t b1 = lane & 2u;
            uint32_t r0 = (b1 ? q1 : q0) + __shfl_xor_sync(0xFFFFFFFFu, b1 ? q0 : q1, 2);
            uint32_t r1 = (b1 ? q3 : q2) + __shfl_xor_sync(0xFFFFFFFFu, b1 ? q2 : q3, 2);
            const uint32_t b2 = lane & 4u;
            uint32_t acc = (b2 ? r1 : r0) + __shfl_xor_sync(0xFFFFFFFFu, b2 ? r0 : r1, 4);

            if (mc) {
                int32_t xp[24];
                c_xpose_g<3>(v0.x, v1.x, v2.x, 0u, xp[ 0], xp[ 1], xp[ 2], xp[ 3]);
                c_xpose_g<3>(v0.y, v1.y, v2.y, 0u, xp[ 4], xp[ 5], xp[ 6], xp[ 7]);
                c_xpose_g<3>(v0.z, v1.z, v2.z, 0u, xp[ 8], xp[ 9], xp[10], xp[11]);
                c_xpose_g<3>(v0.w, v1.w, v2.w, 0u, xp[12], xp[13], xp[14], xp[15]);
                c_xpose_g<3>(h0.x, h1.x, h2.x, 0u, xp[16], xp[17], xp[18], xp[19]);
                c_xpose_g<3>(h0.y, h1.y, h2.y, 0u, xp[20], xp[21], xp[22], xp[23]);

                uint32_t Ls[8] = {
                    (171u + lane +   0u) & 255u, (171u + lane +  32u) & 255u,
                    (171u + lane +  64u) & 255u, (171u + lane +  96u) & 255u,
                    (171u + lane + 128u) & 255u, (171u + lane + 160u) & 255u,
                    (171u + lane + 192u) & 255u, (171u + lane + 224u) & 255u
                };
                #pragma unroll
                for (int k = 0; k < 8; ++k) asm("" : "+r"(Ls[k]));
                const uint32_t adj = (lane >= 21u) ? 256u : 0u;
                __syncwarp();

                uint32_t acc0 = 0u, acc1 = 0u;
                uint32_t m_ov = mc & (ma | mb);
                while (m_ov) {
                    const uint32_t o = (uint32_t)(__ffs((int)m_ov) - 1); m_ov &= m_ov - 1u;
                    const uint4 u = s_dp4[warp][o];
                    const int32_t dpab = (int32_t)u.x, dpabc = (int32_t)u.y;
                    const uint32_t B0 = u.z, B1 = u.w, B2 = B1 + 256u, B3 = B1 + 512u;
                    const uint32_t B0a = B0 + adj, B1a = B1 + adj, B2a = B2 + adj;
                    const uint32_t Bs[24] = {
                        B0, B0, B0a, B1, B1, B1, B1, B1,  B1, B1, B1a, B2, B2, B2, B2, B2,  B2, B2, B2a, B3, B3, B3, B3, B3
                    };
                    #pragma unroll
                    for (int r = 0; r < 24; ++r) {
                        uint32_t x3 = ((uint32_t)__dp4a(dpabc, xp[r], 0) ^ Bs[r]) ^ Ls[r & 7];
                        uint32_t x2 = ((uint32_t)__dp4a(dpab,  xp[r], 0) ^ Bs[r]) ^ Ls[r & 7];
                        if (r & 1) acc1 += x3 - x2;
                        else       acc0 += x3 - x2;
                    }
                }
                uint32_t m_only = mc & ~(ma | mb);
                if (m_only) {
                    const uint32_t o_cnt = (uint32_t)__popc(m_only);
                    const uint32_t o_sum = c_osum_popc(m_only);
                    acc0 -= o_cnt * (24u * (lane + 39595u) + 8832u) + o_sum * 18432u;
                    while (m_only) {
                        const uint32_t o = (uint32_t)(__ffs((int)m_only) - 1); m_only &= m_only - 1u;
                        const uint4 u = s_dp4[warp][o];
                        const int32_t dpabc = (int32_t)u.y;
                        const uint32_t B0 = u.z, B1 = u.w, B2 = B1 + 256u, B3 = B1 + 512u;
                        const uint32_t B0a = B0 + adj, B1a = B1 + adj, B2a = B2 + adj;
                        const uint32_t Bs[24] = {
                            B0, B0, B0a, B1, B1, B1, B1, B1,  B1, B1, B1a, B2, B2, B2, B2, B2,  B2, B2, B2a, B3, B3, B3, B3, B3
                        };
                        #pragma unroll
                        for (int r = 0; r < 24; r += 2) {
                            uint32_t t0 = ((uint32_t)__dp4a(dpabc, xp[r],     0) ^ Bs[r])     ^ Ls[r & 7];
                            uint32_t t1 = ((uint32_t)__dp4a(dpabc, xp[r + 1], 0) ^ Bs[r + 1]) ^ Ls[(r + 1) & 7];
                            if (r & 2) acc1 += t0 + t1;
                            else       acc0 += t0 + t1;
                        }
                    }
                }
                acc += acc0 + acc1;
            }
            acc += base_term;
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
            if (lane < 8u) s_d0[warp][lane][b ^ lane] = acc;
        }
        __syncwarp();

        if (lane < n_in) {
            uint32_t d_ev[8], d_lu[8], key[8];
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) d_ev[w] = s_d0[warp][w][lane ^ w];
            const uint32_t nonce = s_nonce[warp][lane];
            const uint32_t a1_k  = s_a1k[warp][lane];
            const uint32_t k_lu  = (a1_k >> 29) & 7u;
            if (k_lu == 0u) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) d_lu[j] = c_D0[j];
            } else if (k_lu == 1u) {
                const uint32_t s1 = a1_k & 0x1FFFu;
                const uint4 *sp = reinterpret_cast<const uint4*>(&d_single_lut[(size_t)s1 * 8u]);
                const uint4 v0 = __ldg(&sp[0]), v1 = __ldg(&sp[1]);
                d_lu[0]=v0.x; d_lu[1]=v0.y; d_lu[2]=v0.z; d_lu[3]=v0.w;
                d_lu[4]=v1.x; d_lu[5]=v1.y; d_lu[6]=v1.z; d_lu[7]=v1.w;
            } else if constexpr (ALLOW_PAIR_LUT) {
                uint32_t x = a1_k & 0x1FFFu, y = (a1_k >> 13) & 0x1FFFu;
                if (x > y) { uint32_t t = x; x = y; y = t; }
                const uint64_t pi = neb_pair_idx(x, y, M_lut) * 8ull;
                if constexpr (SWAP_SLOTS) {
                    c_ld_pair0_32B_p5(&d_pair_lut[pi], d_lu);
                } else {
                    const uint4 *pp = reinterpret_cast<const uint4*>(&d_pair_lut[pi]);
                    const uint4 v0 = c_ld_pair1_v4<false>(&pp[0]), v1 = c_ld_pair1_v4<false>(&pp[1]);
                    d_lu[0]=v0.x; d_lu[1]=v0.y; d_lu[2]=v0.z; d_lu[3]=v0.w;
                    d_lu[4]=v1.x; d_lu[5]=v1.y; d_lu[6]=v1.z; d_lu[7]=v1.w;
                }
            }
            c_b3_header_key_s1(c_pre, nonce, key, k_one);
            const bool hit = SWAP_SLOTS
                ? c_b3_combined_le_fast_s1(d_lu, d_ev, key, k_one)
                : c_b3_combined_le_fast_s1(d_ev, d_lu, key, k_one);
            if (hit) c_record_hit(nonce, d_hits, max_hits);
        }
        __syncwarp();
    }
#else
    (void)n_cand; (void)M_ev; (void)M_lut; (void)d_work_ctr; (void)d_eval_q;
    (void)d_pair_ev; (void)d_d5m_ev; (void)d_l5d_ev; (void)d_l5in_ev_p4;
    (void)d_cl6_meta_ev; (void)d_cl6g_ev_i8; (void)d_cl6g_ev_fb;
    (void)d_single_lut; (void)d_pair_lut; (void)d_hits; (void)max_hits; (void)k_one; (void)d_abort;
#endif
}

// ============================================================================
// STAGE 2B (P6 sm_75): IMAD-Balanced CL6 + Biased d_l5in_p8 (uint2+u32)
// + s_dpb4[8][32] LDS.U.128 + c_add_imad + Persistent Work-Stealing
// Target: 64 regs, 0 B stack/spill, 14,336 B SMEM (4 blk/SM = 100% occ on sm_75!)
// ============================================================================
template <int K_SPEC>
__device__ __forceinline__ void d_eval_cl6_u4_p6_sm75(
    uint32_t lane,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t meta6, uint32_t k_one,
    const int8_t   *__restrict__ d_cl6g_i8,
    const int16_t  *__restrict__ d_cl6g_fb,
    uint32_t &a_0, uint32_t &a_1, uint32_t &a_2, uint32_t &a_3,
    uint32_t &a_4, uint32_t &a_5, uint32_t &a_6, uint32_t &a_7)
{
    const uint4 *g0p = reinterpret_cast<const uint4*>(d_cl6g_i8 + (size_t)a0 * CL6_STRIDE);
    const uint4 *g1p = reinterpret_cast<const uint4*>(d_cl6g_i8 + (size_t)a1 * CL6_STRIDE);
    const uint4 *g2p = reinterpret_cast<const uint4*>(d_cl6g_i8 + (size_t)a2 * CL6_STRIDE);
    const uint4 *g3p = reinterpret_cast<const uint4*>(d_cl6g_i8 + (size_t)a3 * CL6_STRIDE);

    a_0 = 0u; a_1 = 0u; a_2 = 0u; a_3 = 0u; a_4 = 0u; a_5 = 0u; a_6 = 0u; a_7 = 0u;
    auto do_pair_fast = [&](uint32_t px0, uint32_t px1, uint32_t px2, uint32_t px3,
                            uint32_t pz0, uint32_t pz1, uint32_t pz2, uint32_t pz3,
                            uint32_t Kx, uint32_t Kz,
                            uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3) {
        int32_t sx0, sx1, sx2, sx3, sz0, sz1, sz2, sz3;
        c_sumk_i8x4<K_SPEC>(px0, px1, px2, px3, sx0, sx1, sx2, sx3);
        c_sumk_i8x4<K_SPEC>(pz0, pz1, pz2, pz3, sz0, sz1, sz2, sz3);
        r0 += ((uint32_t)sx0 ^ Kx)                         + ((uint32_t)sz0 ^ Kz);
        r1 += ((uint32_t)sx1 ^ c_add_imad(Kx, 1u, k_one)) + ((uint32_t)sz1 ^ c_add_imad(Kz, 1u, k_one));
        r2 += ((uint32_t)sx2 ^ c_add_imad(Kx, 2u, k_one)) + ((uint32_t)sz2 ^ c_add_imad(Kz, 2u, k_one));
        r3 += ((uint32_t)sx3 ^ c_add_imad(Kx, 3u, k_one)) + ((uint32_t)sz3 ^ c_add_imad(Kz, 3u, k_one));
    };
    auto do_chk = [&](uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3, uint32_t ci, uint32_t K0,
                      bool chk, bool nc_w, uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3) {
        int32_t s0, s1, s2, s3;
        const uint32_t sen = chk
            ? (c_has_sentinel_i8x4(p0) | c_has_sentinel_i8x4(p1) | c_has_sentinel_i8x4(p2)
               | ((K_SPEC == 4) ? c_has_sentinel_i8x4(p3) : 0u))
            : 0u;
        if (__builtin_expect(sen == 0u, 1)) {
            c_sumk_i8x4<K_SPEC>(p0, p1, p2, p3, s0, s1, s2, s3);
        } else {
            auto ex = [&](uint32_t off) -> int32_t {
                int32_t s = (int32_t)__ldg(&d_cl6g_fb[(size_t)a0 * CL6_STRIDE + off])
                          + (int32_t)__ldg(&d_cl6g_fb[(size_t)a1 * CL6_STRIDE + off])
                          + (int32_t)__ldg(&d_cl6g_fb[(size_t)a2 * CL6_STRIDE + off]);
                if constexpr (K_SPEC == 4) s += (int32_t)__ldg(&d_cl6g_fb[(size_t)a3 * CL6_STRIDE + off]);
                return s;
            };
            s0 = ex(ci); s1 = ex(ci + 1u); s2 = ex(ci + 2u); s3 = ex(ci + 3u);
        }
        if (nc_w) { s0 = neb_clip256(s0); s1 = neb_clip256(s1); s2 = neb_clip256(s2); s3 = neb_clip256(s3); }
        r0 += (uint32_t)s0 ^ (K0 + 0u);
        r1 += (uint32_t)s1 ^ (K0 + 1u);
        r2 += (uint32_t)s2 ^ (K0 + 2u);
        r3 += (uint32_t)s3 ^ (K0 + 3u);
    };
    if (__builtin_expect(meta6 == 0u, 1)) {
        const uint4 w0_0 = __ldg(&g0p[lane]), w0_1 = __ldg(&g1p[lane]), w0_2 = __ldg(&g2p[lane]);
        uint4 w0_3 = {0u,0u,0u,0u}; if constexpr (K_SPEC == 4) w0_3 = __ldg(&g3p[lane]);
        const uint4 w1_0 = __ldg(&g0p[32u + lane]), w1_1 = __ldg(&g1p[32u + lane]);
        uint4 w1_2 = {0u,0u,0u,0u}, w1_3 = {0u,0u,0u,0u};
        {
            const uint32_t ci = lane * 16u;
            const uint32_t K_lo = (lane < 3u) ? (7919u + ci) : (15798u + ci);
            const uint32_t K_hi = (lane < 2u) ? (7927u + ci) : (15806u + ci);
            do_pair_fast(w0_0.x, w0_1.x, w0_2.x, w0_3.x, w0_0.z, w0_1.z, w0_2.z, w0_3.z, K_lo,      K_hi,      a_0, a_1, a_2, a_3);
            w1_2 = __ldg(&g2p[32u + lane]);
            if constexpr (K_SPEC == 4) w1_3 = __ldg(&g3p[32u + lane]);
            do_pair_fast(w0_0.y, w0_1.y, w0_2.y, w0_3.y, w0_0.w, w0_1.w, w0_2.w, w0_3.w, K_lo + 4u, K_hi + 4u, a_4, a_5, a_6, a_7);
        }
        uint4 w2_0 = {0u,0u,0u,0u}, w2_1 = {0u,0u,0u,0u}, w2_2 = {0u,0u,0u,0u}, w2_3 = {0u,0u,0u,0u};
        if (lane < 25u) {
            w2_0 = __ldg(&g0p[64u + lane]); w2_1 = __ldg(&g1p[64u + lane]);
        }
        {
            const uint32_t ci = 512u + lane * 16u;
            const uint32_t K_lo = (lane < 11u) ? (15798u + ci) : ((lane < 13u) ? (23077u + ci) : (30956u + ci));
            const uint32_t K_hi = (lane < 10u) ? (15806u + ci) : ((lane < 13u) ? (23085u + ci) : (30964u + ci));
            do_pair_fast(w1_0.x, w1_1.x, w1_2.x, w1_3.x, w1_0.z, w1_1.z, w1_2.z, w1_3.z, K_lo,      K_hi,      a_0, a_1, a_2, a_3);
            if (lane < 25u) {
                w2_2 = __ldg(&g2p[64u + lane]);
                if constexpr (K_SPEC == 4) w2_3 = __ldg(&g3p[64u + lane]);
            }
            do_pair_fast(w1_0.y, w1_1.y, w1_2.y, w1_3.y, w1_0.w, w1_1.w, w1_2.w, w1_3.w, K_lo + 4u, K_hi + 4u, a_4, a_5, a_6, a_7);
        }
        if (lane < 25u) {
            const uint32_t ci = 1024u + lane * 16u;
            const uint32_t K_lo = (lane < 21u) ? (30956u + ci) : (46154u + ci);
            const uint32_t K_hi = K_lo + 8u;
            do_pair_fast(w2_0.x, w2_1.x, w2_2.x, w2_3.x, w2_0.z, w2_1.z, w2_2.z, w2_3.z, K_lo,      K_hi,      a_0, a_1, a_2, a_3);
            do_pair_fast(w2_0.y, w2_1.y, w2_2.y, w2_3.y, w2_0.w, w2_1.w, w2_2.w, w2_3.w, K_lo + 4u, K_hi + 4u, a_4, a_5, a_6, a_7);
        }
    } else {
        #pragma unroll 1
        for (uint32_t w = 0u; w < 3u; ++w) {
            if (w == 2u && lane >= 25u) break;
            const uint32_t wi = w * 32u + lane, ci = wi * 16u;
            const uint4 v0 = __ldg(&g0p[wi]), v1 = __ldg(&g1p[wi]), v2 = __ldg(&g2p[wi]);
            uint4 v3 = {0u,0u,0u,0u}; if constexpr (K_SPEC == 4) v3 = __ldg(&g3p[wi]);
            const bool chk  = ((meta6 >> w) & 1u) != 0u;
            const bool nc_w = chk || (((meta6 >> (w + 3u)) & 1u) != 0u);
            const uint32_t K_lo = (ci < 48u) ? (7919u + ci) : (ci < 688u) ? (15798u + ci) : (ci < 720u) ? (23077u + ci) : (ci < 1360u) ? (30956u + ci) : (46154u + ci);
            const uint32_t ci8 = ci + 8u;
            const uint32_t K_hi = (ci8 < 40u) ? (7919u + ci8) : (ci8 < 680u) ? (15798u + ci8) : (ci8 < 720u) ? (23077u + ci8) : (ci8 < 1360u) ? (30956u + ci8) : (46154u + ci8);
            do_chk(v0.x, v1.x, v2.x, v3.x, ci +  0u, K_lo,      chk, nc_w, a_0, a_1, a_2, a_3);
            do_chk(v0.y, v1.y, v2.y, v3.y, ci +  4u, K_lo + 4u, chk, nc_w, a_4, a_5, a_6, a_7);
            do_chk(v0.z, v1.z, v2.z, v3.z, ci +  8u, K_hi,      chk, nc_w, a_0, a_1, a_2, a_3);
            do_chk(v0.w, v1.w, v2.w, v3.w, ci + 12u, K_hi + 4u, chk, nc_w, a_4, a_5, a_6, a_7);
        }
    }
}

template <int K_SPEC, bool ALLOW_PAIR_LUT, bool SWAP_SLOTS, bool ALLOW_TRIPLE_LUT = false>
__global__ void __launch_bounds__(256, 4) k_stage2_hybrid_p6_sm75(
    uint32_t n_cand,
    uint32_t M_lut,
    uint32_t *__restrict__ d_work_ctr,
    const CandJob  *__restrict__ d_eval_q,
    const int8_t   *__restrict__ d_l5d_ev,
    const uint4    *__restrict__ d_meta4_ev,
    const uint32_t *__restrict__ d_l4_row_ev,
    const uint32_t *__restrict__ d_l5in_ev_p8,
    const int8_t   *__restrict__ d_cl6g_ev_i8,
    const int16_t  *__restrict__ d_cl6g_ev_fb,
    const uint32_t *__restrict__ d_single_lut,
    const uint32_t *__restrict__ d_pair_lut,
    const uint32_t *__restrict__ d_triple_lut,
    uint32_t       *__restrict__ d_hits,
    uint32_t max_hits,
    uint32_t k_one,
    const volatile uint32_t *d_abort)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    __shared__ uint32_t s_d0[8][8][32]; // 8,192 B
    __shared__ uint32_t s_nonce[8][32]; // 1,024 B
    __shared__ uint32_t s_a1k[8][32];   // 1,024 B
    __shared__ uint4    s_dpb4[8][32];  // 4,096 B
    __shared__ uint32_t s_sidx[8][32];  // 1,024 B -> 15,360 B <= 16,384 B (4 blk/SM on sm_75!)

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t total_batches = (n_cand + 31u) >> 5;
    const uint32_t total_warps   = gridDim.x * 8u;
    const uint32_t warp_gid      = blockIdx.x * 8u + warp;
    (void)d_work_ctr;

    for (uint32_t batch = warp_gid; batch < total_batches; batch += total_warps) {
        if (batch >= total_warps && ((batch & 63u) == 0u) && d_abort) {
            uint32_t ab = (lane == 0u) ? *d_abort : 0u;
            if (__shfl_sync(0xFFFFFFFFu, ab, 0)) break;
        }

        const uint32_t base = batch << 5;
        const uint32_t n_in = (n_cand - base < 32u) ? (n_cand - base) : 32u;

        for (uint32_t b = 0u; b < n_in; ++b) {
            const CandJob job = c_ld_candjob(&d_eval_q[base + b]);
            if (lane == 0u) {
                s_nonce[warp][b] = job.nonce;
                s_a1k[warp][b]   = job.a1_k;
            }
            const uint32_t a0 = (K_SPEC == 4 && ALLOW_TRIPLE_LUT) ? (job.a0_01 & 0x1FFFu) : (job.a0_01 & 0xFFFFu);
            const uint32_t a1 = (K_SPEC == 4 && ALLOW_TRIPLE_LUT) ? ((job.a0_01 >> 13) & 0x1FFFu) : (job.a0_01 >> 16);
            const uint32_t a2 = (K_SPEC == 4 && ALLOW_TRIPLE_LUT) ? (job.a0_23 & 0x1FFFu) : (job.a0_23 & 0xFFFFu);
            const uint32_t a3 = (K_SPEC == 4 && ALLOW_TRIPLE_LUT)
                ? ((job.a0_01 >> 26) | (((job.a0_23 >> 26) & 0x3Fu) << 6) | ((job.a1_k >> 31) << 12))
                : (job.a0_23 >> 16);

            // Burst 1 (Phase 8 Turing): d_meta4[a0..a3] BEFORE CL6 + compact s_sidx + overlap d_l5d!
            const uint4 mt0 = __ldg(&d_meta4_ev[a0]);
            const uint4 mt1 = __ldg(&d_meta4_ev[a1]);
            const uint4 mt2 = __ldg(&d_meta4_ev[a2]);
            const uint4 mt3 = (K_SPEC == 4) ? __ldg(&d_meta4_ev[a3]) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t bm0 = mt0.x, bm1 = mt1.x, bm2 = mt2.x, bm3 = mt3.x;
            const uint32_t off0 = mt0.z, off1 = mt1.z, off2 = mt2.z, off3 = mt3.z;
            const uint32_t w0 = mt0.w, w1 = mt1.w, w2 = mt2.w, w3 = mt3.w;

            const uint32_t m_ov  = (bm0 & bm1) | ((bm0 | bm1) & bm2) | ((bm0 | bm1 | bm2) & bm3);
            const uint32_t s_all = (bm0 | bm1 | bm2 | bm3) & ~m_ov;
            const uint32_t n_s   = (uint32_t)__popc(s_all);

            if (m_ov & (1u << lane)) {
                const uint32_t d0 = (uint32_t)(uint8_t)__ldg(&d_l5d_ev[(size_t)a0 * 32u + lane]);
                const uint32_t d1 = (uint32_t)(uint8_t)__ldg(&d_l5d_ev[(size_t)a1 * 32u + lane]);
                const uint32_t d2 = (uint32_t)(uint8_t)__ldg(&d_l5d_ev[(size_t)a2 * 32u + lane]);
                const uint32_t d3 = (K_SPEC == 4) ? (uint32_t)(uint8_t)__ldg(&d_l5d_ev[(size_t)a3 * 32u + lane]) : 0u;
                const uint32_t d_pack_lane = d0 | (d1 << 8) | (d2 << 16) | (d3 << 24);
                const uint32_t A0l  = lane * 768u + 39424u;
                const uint32_t bi_l = (uint32_t)__dp4a((int32_t)d_pack_lane, (int32_t)0xF8F8F8F8u, 0);
                s_dpb4[warp][lane] = make_uint4(d_pack_lane, bi_l, A0l, A0l + 256u);
            } else if (s_all & (1u << lane)) {
                const uint32_t low  = (1u << lane) - 1u;
                const uint32_t rk   = (uint32_t)__popc(s_all & low);
                const uint32_t bit  = 1u << lane;
                const uint32_t ridx = (bm0 & bit) ? (off0 + (uint32_t)__popc(bm0 & low))
                                    : (bm1 & bit) ? (off1 + (uint32_t)__popc(bm1 & low))
                                    : (bm2 & bit) ? (off2 + (uint32_t)__popc(bm2 & low))
                                    :               (off3 + (uint32_t)__popc(bm3 & low));
                s_sidx[warp][rk] = ridx;
            }

            const uint32_t ovf3 = (w0 | w1 | w2 | w3) & 7u;
            const uint32_t cp0 = ((((w0 >>  8) & 255u) + ((w1 >>  8) & 255u) + ((w2 >>  8) & 255u) + ((w3 >>  8) & 255u)) > 256u) ? 1u : 0u;
            const uint32_t cp1 = ((((w0 >> 16) & 255u) + ((w1 >> 16) & 255u) + ((w2 >> 16) & 255u) + ((w3 >> 16) & 255u)) > 256u) ? 2u : 0u;
            const uint32_t cp2 = (((w0 >> 24) + (w1 >> 24) + (w2 >> 24) + (w3 >> 24)) > 256u) ? 4u : 0u;
            const uint32_t meta6 = ovf3 | ((cp0 | cp1 | cp2) << 3);

            uint32_t a_0 = 0u, a_1 = 0u, a_2 = 0u, a_3 = 0u, a_4 = 0u, a_5 = 0u, a_6 = 0u, a_7 = 0u;
            d_eval_cl6_u4_p6_sm75<K_SPEC>(lane, a0, a1, a2, a3, meta6, k_one, d_cl6g_ev_i8, d_cl6g_ev_fb,
                                          a_0, a_1, a_2, a_3, a_4, a_5, a_6, a_7);

            // Burst 2 (Phase 9): Issue d_l5in_p8 BEFORE 7-shfl butterfly AND BEFORE compacted s_sidx loop!
            uint2 q0 = {0u, 0u}, q1 = {0u, 0u}, q2 = {0u, 0u}, q3 = {0u, 0u};
            uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
            if (m_ov) {
                const uint2 *u2_0 = reinterpret_cast<const uint2*>(d_l5in_ev_p8 + (size_t)a0 * 96u);
                const uint2 *u2_1 = reinterpret_cast<const uint2*>(d_l5in_ev_p8 + (size_t)a1 * 96u);
                const uint2 *u2_2 = reinterpret_cast<const uint2*>(d_l5in_ev_p8 + (size_t)a2 * 96u);
                const uint2 *u2_3 = reinterpret_cast<const uint2*>(d_l5in_ev_p8 + (size_t)a3 * 96u);
                q0 = __ldg(&u2_0[lane]); q1 = __ldg(&u2_1[lane]); q2 = __ldg(&u2_2[lane]);
                if constexpr (K_SPEC == 4) q3 = __ldg(&u2_3[lane]);
                r0 = __ldg(&d_l5in_ev_p8[(size_t)a0 * 96u + 64u + lane]);
                r1 = __ldg(&d_l5in_ev_p8[(size_t)a1 * 96u + 64u + lane]);
                r2 = __ldg(&d_l5in_ev_p8[(size_t)a2 * 96u + 64u + lane]);
                if constexpr (K_SPEC == 4) r3 = __ldg(&d_l5in_ev_p8[(size_t)a3 * 96u + 64u + lane]);
            }

            const uint32_t b0 = lane & 1u;
            uint32_t bf0 = (b0 ? a_1 : a_0) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? a_0 : a_1, 1);
            uint32_t bf1 = (b0 ? a_3 : a_2) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? a_2 : a_3, 1);
            uint32_t bf2 = (b0 ? a_5 : a_4) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? a_4 : a_5, 1);
            uint32_t bf3 = (b0 ? a_7 : a_6) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? a_6 : a_7, 1);
            const uint32_t b1 = lane & 2u;
            uint32_t br0 = (b1 ? bf1 : bf0) + __shfl_xor_sync(0xFFFFFFFFu, b1 ? bf0 : bf1, 2);
            uint32_t br1 = (b1 ? bf3 : bf2) + __shfl_xor_sync(0xFFFFFFFFu, b1 ? bf2 : bf3, 2);
            const uint32_t b2 = lane & 4u;
            uint32_t acc = ((lane < 8u) ? c_D0_L4[lane] : 0u)
                         + ((b2 ? br1 : br0) + __shfl_xor_sync(0xFFFFFFFFu, b2 ? br0 : br1, 4));

            if (n_s) {
                const uint32_t sub = lane >> 3, c8 = lane & 7u;
                uint32_t idx = sub;
                #pragma unroll 1
                for (; idx + 4u < n_s; idx += 8u) {
                    const uint32_t v0 = __ldg(&d_l4_row_ev[(size_t)s_sidx[warp][idx     ] * 8u + c8]);
                    const uint32_t v1 = __ldg(&d_l4_row_ev[(size_t)s_sidx[warp][idx + 4u] * 8u + c8]);
                    acc += v0 + v1;
                }
                if (idx < n_s) acc += __ldg(&d_l4_row_ev[(size_t)s_sidx[warp][idx] * 8u + c8]);
            }

            if (m_ov) {
                const uint32_t o_cnt = (uint32_t)__popc(m_ov);
                const uint32_t o_sum = c_osum_popc(m_ov);
                uint32_t acc0 = -(o_cnt * (24u * (lane + 39595u) + 8832u) + o_sum * 18432u);
                uint32_t acc1 = 0u;

                int32_t xp[24];
                auto upk = [&](uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3, int dst) {
                    c_xpose_g<K_SPEC>(
                        p0 & 0x0F0F0F0Fu, p1 & 0x0F0F0F0Fu, p2 & 0x0F0F0F0Fu, p3 & 0x0F0F0F0Fu,
                        xp[dst], xp[dst + 1], xp[dst + 2], xp[dst + 3]);
                    c_xpose_g<K_SPEC>(
                        (p0 >> 4) & 0x0F0F0F0Fu, (p1 >> 4) & 0x0F0F0F0Fu,
                        (p2 >> 4) & 0x0F0F0F0Fu, (p3 >> 4) & 0x0F0F0F0Fu,
                        xp[dst + 4], xp[dst + 5], xp[dst + 6], xp[dst + 7]);
                };
                upk(q0.x, q1.x, q2.x, q3.x, 0);
                upk(q0.y, q1.y, q2.y, q3.y, 8);
                upk(r0,   r1,   r2,   r3,   16);

                const uint32_t Ls[4] = {
                    (171u + lane +  0u) & 255u, (171u + lane + 32u) & 255u,
                    (171u + lane + 64u) & 255u, (171u + lane + 96u) & 255u
                };
                const uint32_t adj = (lane >= 21u) ? 256u : 0u;

                uint32_t m = m_ov;
                while (m & (m - 1u)) {
                    const uint32_t o0 = (uint32_t)(__ffs((int)m) - 1); m &= m - 1u;
                    const uint32_t o1 = (uint32_t)(__ffs((int)m) - 1); m &= m - 1u;
                    const uint4 u0 = s_dpb4[warp][o0], u1 = s_dpb4[warp][o1];
                    const int32_t dp0 = (int32_t)u0.x, bi0 = (int32_t)u0.y;
                    const int32_t dp1 = (int32_t)u1.x, bi1 = (int32_t)u1.y;
                    const uint32_t A0 = u0.z, A1 = u0.w, A2 = c_add_imad(A1, 256u, k_one), A3 = c_add_imad(A1, 512u, k_one);
                    const uint32_t A1x = c_add_imad(A1, 128u, k_one), A2x = c_add_imad(A2, 128u, k_one), A3x = c_add_imad(A3, 128u, k_one);
                    const uint32_t B0 = u1.z, B1 = u1.w, B2 = c_add_imad(B1, 256u, k_one), B3 = c_add_imad(B1, 512u, k_one);
                    const uint32_t B1x = c_add_imad(B1, 128u, k_one), B2x = c_add_imad(B2, 128u, k_one), B3x = c_add_imad(B3, 128u, k_one);
                    const uint32_t A0a = c_add_imad(A0, adj, k_one), A1a = c_add_imad(A1, adj, k_one), A2a = c_add_imad(A2, adj, k_one);
                    const uint32_t B0a = c_add_imad(B0, adj, k_one), B1a = c_add_imad(B1, adj, k_one), B2a = c_add_imad(B2, adj, k_one);
                    const uint32_t As[24] = {
                        A0, A0, A0a, A1, A1x, A1x, A1x, A1x,  A1, A1, A1a, A2, A2x, A2x, A2x, A2x,  A2, A2, A2a, A3, A3x, A3x, A3x, A3x
                    };
                    const uint32_t Bs[24] = {
                        B0, B0, B0a, B1, B1x, B1x, B1x, B1x,  B1, B1, B1a, B2, B2x, B2x, B2x, B2x,  B2, B2, B2a, B3, B3x, B3x, B3x, B3x
                    };
                    #pragma unroll
                    for (int r = 0; r < 24; ++r) {
                        uint32_t t0 = ((uint32_t)__dp4a(dp0, xp[r], bi0) ^ As[r]) ^ Ls[r & 3];
                        uint32_t t1 = ((uint32_t)__dp4a(dp1, xp[r], bi1) ^ Bs[r]) ^ Ls[r & 3];
                        if (r & 1) acc1 += t0 + t1;
                        else       acc0 += t0 + t1;
                    }
                }
                if (m) {
                    const uint32_t o = (uint32_t)(__ffs((int)m) - 1);
                    const uint4 u = s_dpb4[warp][o];
                    const int32_t dp = (int32_t)u.x, bi = (int32_t)u.y;
                    const uint32_t B0 = u.z, B1 = u.w, B2 = c_add_imad(B1, 256u, k_one), B3 = c_add_imad(B1, 512u, k_one);
                    const uint32_t B1x = c_add_imad(B1, 128u, k_one), B2x = c_add_imad(B2, 128u, k_one), B3x = c_add_imad(B3, 128u, k_one);
                    const uint32_t B0a = c_add_imad(B0, adj, k_one), B1a = c_add_imad(B1, adj, k_one), B2a = c_add_imad(B2, adj, k_one);
                    const uint32_t Bs[24] = {
                        B0, B0, B0a, B1, B1x, B1x, B1x, B1x,  B1, B1, B1a, B2, B2x, B2x, B2x, B2x,  B2, B2, B2a, B3, B3x, B3x, B3x, B3x
                    };
                    #pragma unroll
                    for (int r = 0; r < 24; r += 2) {
                        uint32_t t0 = ((uint32_t)__dp4a(dp, xp[r],     bi) ^ Bs[r])     ^ Ls[r & 3];
                        uint32_t t1 = ((uint32_t)__dp4a(dp, xp[r + 1], bi) ^ Bs[r + 1]) ^ Ls[(r + 1) & 3];
                        if (r & 2) acc1 += t0 + t1;
                        else       acc0 += t0 + t1;
                    }
                }
                acc += acc0 + acc1;
            }
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
            if (lane < 8u) s_d0[warp][lane][b ^ lane] = acc;
        }
        __syncwarp();

        if (lane < n_in) {
            uint32_t d_ev[8], d_lu[8], key[8];
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) d_ev[w] = s_d0[warp][w][lane ^ w];
            const uint32_t nonce = s_nonce[warp][lane];
            const uint32_t a1_k  = s_a1k[warp][lane];
            const uint32_t k_lu  = (K_SPEC == 4 && ALLOW_TRIPLE_LUT) ? ((a1_k >> 29) & 3u) : ((a1_k >> 29) & 7u);
            if (k_lu == 0u) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) d_lu[j] = c_D0[j];
            } else if (k_lu == 1u) {
                const uint32_t s1 = a1_k & 0x1FFFu;
                const uint4 *sp = reinterpret_cast<const uint4*>(&d_single_lut[(size_t)s1 * 8u]);
                const uint4 v0 = __ldg(&sp[0]), v1 = __ldg(&sp[1]);
                d_lu[0]=v0.x; d_lu[1]=v0.y; d_lu[2]=v0.z; d_lu[3]=v0.w;
                d_lu[4]=v1.x; d_lu[5]=v1.y; d_lu[6]=v1.z; d_lu[7]=v1.w;
            } else if constexpr (ALLOW_TRIPLE_LUT) {
                if (k_lu == 2u) {
                    if constexpr (ALLOW_PAIR_LUT) {
                        uint32_t x = a1_k & 0x1FFFu, y = (a1_k >> 13) & 0x1FFFu;
                        if (x > y) { uint32_t t = x; x = y; y = t; }
                        const uint64_t pi = neb_pair_idx(x, y, M_lut) * 8ull;
                        if constexpr (SWAP_SLOTS) {
                            c_ld_pair0_32B_p5(&d_pair_lut[pi], d_lu);
                        } else {
                            const uint4 *pp = reinterpret_cast<const uint4*>(&d_pair_lut[pi]);
                            const uint4 v0 = c_ld_pair1_v4<false>(&pp[0]), v1 = c_ld_pair1_v4<false>(&pp[1]);
                            d_lu[0]=v0.x; d_lu[1]=v0.y; d_lu[2]=v0.z; d_lu[3]=v0.w;
                            d_lu[4]=v1.x; d_lu[5]=v1.y; d_lu[6]=v1.z; d_lu[7]=v1.w;
                        }
                    }
                } else {
                    uint32_t x = a1_k & 0x1FFFu, y = (a1_k >> 13) & 0x1FFFu;
                    uint32_t raw_a23 = __ldg(&d_eval_q[base + lane].a0_23);
                    uint32_t z = ((K_SPEC == 4) ? (raw_a23 >> 13) : (raw_a23 >> 16)) & 0x1FFFu;
                    if (x > y) { uint32_t t = x; x = y; y = t; }
                    if (y > z) { uint32_t t = y; y = z; z = t; }
                    if (x > y) { uint32_t t = x; x = y; y = t; }
                    c_ld_pair0_32B_p5(&d_triple_lut[neb_triple_idx(x, y, z) * 8ull], d_lu);
                }
            } else if constexpr (ALLOW_PAIR_LUT) {
                uint32_t x = a1_k & 0x1FFFu, y = (a1_k >> 13) & 0x1FFFu;
                if (x > y) { uint32_t t = x; x = y; y = t; }
                const uint64_t pi = neb_pair_idx(x, y, M_lut) * 8ull;
                if constexpr (SWAP_SLOTS) {
                    c_ld_pair0_32B_p5(&d_pair_lut[pi], d_lu);
                } else {
                    const uint4 *pp = reinterpret_cast<const uint4*>(&d_pair_lut[pi]);
                    const uint4 v0 = c_ld_pair1_v4<false>(&pp[0]), v1 = c_ld_pair1_v4<false>(&pp[1]);
                    d_lu[0]=v0.x; d_lu[1]=v0.y; d_lu[2]=v0.z; d_lu[3]=v0.w;
                    d_lu[4]=v1.x; d_lu[5]=v1.y; d_lu[6]=v1.z; d_lu[7]=v1.w;
                }
            }
            if constexpr (!ALLOW_TRIPLE_LUT) (void)d_triple_lut;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
            c_b3_header_key_s1(c_pre, nonce, key, k_one);
            const bool hit = SWAP_SLOTS
                ? c_b3_combined_le_fast_s1(d_lu, d_ev, key, k_one)
                : c_b3_combined_le_fast_s1(d_ev, d_lu, key, k_one);
#else
            c_b3_header_key_fma(c_pre, nonce, key, k_one);
            const bool hit = SWAP_SLOTS
                ? c_b3_combined_le_fast(d_lu, d_ev, key, k_one)
                : c_b3_combined_le_fast(d_ev, d_lu, key, k_one);
#endif
            if (hit) c_record_hit(nonce, d_hits, max_hits);
        }
        __syncwarp();
    }
#else
    (void)n_cand; (void)M_lut; (void)d_work_ctr; (void)d_eval_q; (void)d_l5d_ev;
    (void)d_meta4_ev; (void)d_l4_row_ev;
    (void)d_l5in_ev_p8; (void)d_cl6g_ev_i8; (void)d_cl6g_ev_fb;
    (void)d_single_lut; (void)d_pair_lut; (void)d_triple_lut; (void)d_hits; (void)max_hits; (void)k_one; (void)d_abort;
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define NEB_K4_WARP_LB __launch_bounds__(256, 3)
#else
#define NEB_K4_WARP_LB __launch_bounds__(256, 4)
#endif
template <bool ALLOW_PAIR1, bool SMALL_L2 = false>
__global__ void NEB_K4_WARP_LB k_stage2_hybrid_k4_warp(
    uint32_t n_cand,
    uint32_t M1,
    const CandJob  *__restrict__ d_eval_q,
    const int8_t   *__restrict__ d_l5d0,
    const uint32_t *__restrict__ d_l5in0_p4,
    const uint32_t *__restrict__ d_l5in0_p8,
    const uint32_t *__restrict__ d_cl6_meta0,
    const int8_t   *__restrict__ d_cl6g0_i8,
    const int16_t  *__restrict__ d_cl6g0_fb,
    const uint32_t *__restrict__ d_single1,
    const uint32_t *__restrict__ d_pair1,
    uint32_t       *__restrict__ d_hits,
    uint32_t max_hits,
    uint32_t k_one,
    const volatile uint32_t *d_abort)
{
    __shared__ uint32_t s_d0[8][8][32]; // 8,192 B (XOR-swizzled [warp][w][b^w], 0 bank conflicts!)
    __shared__ uint32_t s_nonce[8][32]; // 1,024 B
    __shared__ uint32_t s_a1k[8][32];   // 1,024 B
    // Total SMEM = 10,240 B (10.0 KB/block)

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t total_warps   = gridDim.x * 8u;
    const uint32_t warp_gid      = blockIdx.x * 8u + warp;
    const uint32_t total_batches = (n_cand + 31u) >> 5;

    for (uint32_t batch = warp_gid; batch < total_batches; batch += total_warps) {
        if (batch >= total_warps && ((batch & 63u) == 0u) && d_abort) {
            uint32_t ab = (lane == 0u) ? *d_abort : 0u;
            if (__shfl_sync(0xFFFFFFFFu, ab, 0)) break;
        }
        const uint32_t base = batch << 5;
        const uint32_t n_in = (n_cand - base < 32u) ? (n_cand - base) : 32u;

        for (uint32_t b = 0u; b < n_in; ++b) {
            const CandJob job = c_ld_candjob(&d_eval_q[base + b]);
            const uint32_t k0 = (job.a1_k >> 26) & 7u;
            const uint32_t a0 = job.a0_01 & 0xFFFFu;
            const uint32_t a1 = job.a0_01 >> 16;
            const uint32_t a2 = job.a0_23 & 0xFFFFu;
            const uint32_t a3 = job.a0_23 >> 16;

            const uint32_t d0_lane = d_eval_kep1_warp_k234<SMALL_L2>(
                lane, k0, a0, a1, a2, a3, d_l5d0, d_l5in0_p4, d_l5in0_p8, d_cl6_meta0, d_cl6g0_i8, d_cl6g0_fb);
            if (lane < 8u) s_d0[warp][lane][b ^ lane] = d0_lane;
            if (lane == 0u) {
                s_nonce[warp][b] = job.nonce;
                s_a1k[warp][b]   = job.a1_k;
            }
        }
        __syncwarp();

        // 32x SIMT parallel tail: ALL 32 lanes execute Slot-1 LUT + Header BLAKE3 + Combined BLAKE3!
        if (lane < n_in) {
            uint32_t d0[8], d1[8], key[8];
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) d0[w] = s_d0[warp][w][lane ^ w];
            const uint32_t nonce = s_nonce[warp][lane];
            const uint32_t a1_k  = s_a1k[warp][lane];
            const uint32_t k1    = (a1_k >> 29) & 7u;
            if (k1 == 0u) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) d1[j] = c_D0[j];
            } else if (k1 == 1u) {
                const uint32_t s1 = a1_k & 0x1FFFu;
                const uint4 *sp = reinterpret_cast<const uint4*>(&d_single1[(size_t)s1 * 8u]);
                const uint4 v0 = __ldg(&sp[0]), v1 = __ldg(&sp[1]);
                d1[0]=v0.x; d1[1]=v0.y; d1[2]=v0.z; d1[3]=v0.w;
                d1[4]=v1.x; d1[5]=v1.y; d1[6]=v1.z; d1[7]=v1.w;
            } else if constexpr (ALLOW_PAIR1) {
                uint32_t x = a1_k & 0x1FFFu, y = (a1_k >> 13) & 0x1FFFu;
                if (x > y) { uint32_t t = x; x = y; y = t; }
                const uint64_t pi = neb_pair_idx(x, y, M1) * 8ull;
                const uint4 *pp = reinterpret_cast<const uint4*>(&d_pair1[pi]);
                const uint4 v0 = c_ld_pair1_v4<SMALL_L2>(&pp[0]), v1 = c_ld_pair1_v4<SMALL_L2>(&pp[1]);
                d1[0]=v0.x; d1[1]=v0.y; d1[2]=v0.z; d1[3]=v0.w;
                d1[4]=v1.x; d1[5]=v1.y; d1[6]=v1.z; d1[7]=v1.w;
            }
            c_b3_header_key_s1(c_pre, nonce, key, k_one);
            if (c_b3_combined_le_fast_s1(d0, d1, key, k_one)) {
                c_record_hit(nonce, d_hits, max_hits);
            }
        }
        __syncwarp();
    }
}

// ============================================================================
// STAGE 2C: Order-2 IE Evaluator for k0 == 3 (Split-Arch sm_80+ vs sm_75!)
// - sm_80+: Direct int8x4 d_l5in0_p4 + direct int16 d_cl6g0_fb + s_acc8[8][8] (70+ MH/s, 11.5 KB SMEM!)
// - sm_75 : Mod-8 bucket compaction s_qbuf[8][16][8] + biased 4-bit d_l5in0_p8 + Split-int8 d_cl6g0_i8 (33+ MH/s!)
// ============================================================================
template <bool SMALL_L2 = false>
__global__ void __launch_bounds__(256, 4) k_stage2_ie2_k3_warp(
    uint32_t n_cand,
    uint32_t M0, uint32_t M1,
    const CandJob  *__restrict__ d_eval_q,
    const uint32_t *__restrict__ d_single0,
    const uint32_t *__restrict__ d_pair0,
    const uint32_t *__restrict__ d_d5m0,
    const int8_t   *__restrict__ d_l5d0,
    const uint32_t *__restrict__ d_l5in0_p4,
    const uint32_t *__restrict__ d_l5in0_p8,
    const uint32_t *__restrict__ d_cl6m0,
    const int8_t   *__restrict__ d_cl6g0_i8,
    const int16_t  *__restrict__ d_cl6g0_fb,
    const uint32_t *__restrict__ d_single1,
    const uint32_t *__restrict__ d_pair1,
    uint32_t       *__restrict__ d_hits,
    uint32_t max_hits,
    uint32_t k_one,
    const volatile uint32_t *d_abort)
{
    __shared__ uint32_t s_d0[8][8][32];     // 8,192 B (XOR-swizzled [warp][w][b^w], 0 bank conflicts!)
    __shared__ uint32_t s_nonce[8][32];     // 1,024 B
    __shared__ uint32_t s_a1k[8][32];       // 1,024 B
    __shared__ uint8_t  s_o[8][32];         //   256 B
    __shared__ int8_t   s_da[8][32];        //   256 B
    __shared__ int8_t   s_db[8][32];        //   256 B
    __shared__ int8_t   s_dc[8][32];        //   256 B
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static constexpr uint32_t QCAP = 32u;   // P4-4: 8,192 B -> 19,456 B total SMEM (4 blk/SM on sm_120, ZERO atomicAdd!)
#else
    static constexpr uint32_t QCAP = 16u;   // 4,096 B -> 15,360 B total SMEM (4 blk/SM on sm_75!)
#endif
    union SmemIe2Warp {
        uint32_t qbuf[QCAP][8];
        uint16_t ci[32][8];                 // 512 B reused per warp for Mod-8 compacted Conv+L6 (0 B extra SMEM!)
    };
    __shared__ SmemIe2Warp s_work[8];

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t l8   = lane & 7u;
    const uint32_t s4   = lane >> 3;
    const uint32_t bkt_mask  = 0x01010101u << l8;
    const uint32_t below_bkt = ((1u << lane) - 1u) & bkt_mask;
    const uint32_t total_warps   = gridDim.x * 8u;
    const uint32_t warp_gid      = blockIdx.x * 8u + warp;
    const uint32_t total_batches = (n_cand + 31u) >> 5;
    const uint64_t pol = c_evict_first_policy();

    for (uint32_t batch = warp_gid; batch < total_batches; batch += total_warps) {
        if (batch >= total_warps && ((batch & 63u) == 0u) && d_abort) {
            uint32_t ab = (lane == 0u) ? *d_abort : 0u;
            if (__shfl_sync(0xFFFFFFFFu, ab, 0)) break;
        }
        const uint32_t base = batch << 5;
        const uint32_t n_in = (n_cand - base < 32u) ? (n_cand - base) : 32u;

        for (uint32_t b = 0u; b < n_in; ++b) {
            const CandJob job = c_ld_candjob(&d_eval_q[base + b]);
            uint32_t a  = job.a0_01 & 0xFFFFu;
            uint32_t bb = job.a0_01 >> 16;
            uint32_t c  = job.a0_23 & 0xFFFFu;
            // Sort a <= bb <= c (works bit-exactly for a<bb<c, a==bb<c, a<bb==c, and a==bb==c!)
            if (a > bb) { uint32_t t = a; a = bb; bb = t; }
            if (bb > c) { uint32_t t = bb; bb = c; c = t; }
            if (a > bb) { uint32_t t = a; a = bb; bb = t; }

            // 1) Order-2 IE base via 3-pair parallel warp prefetch (3x MLP, overlaps with L5/Conv+L6!)
            uint32_t base_term;
            if (lane < 24u) {
                const uint32_t pa = (lane < 16u) ? a : bb;
                const uint32_t pb = (lane < 8u)  ? bb : c;
                const uint64_t pi = neb_pair_idx(pa, pb, M0) * 8ull;
                base_term = c_ld_pair0_u32(&d_pair0[pi + l8], pol);
            } else {
                base_term = c_D0[l8]
                          - __ldg(&d_single0[(size_t)a  * 8u + l8])
                          - __ldg(&d_single0[(size_t)bb * 8u + l8])
                          - __ldg(&d_single0[(size_t)c  * 8u + l8]);
            }

            const uint32_t m_all3 = __ldg(&d_d5m0[a]) & __ldg(&d_d5m0[bb]) & __ldg(&d_d5m0[c]);
            uint32_t acc = 0u;

            // 2) Layer 5 triple-overlap correction via Mod-8 Bucket Compaction + hoisted -K (ZERO atomicAdd!)
            if (m_all3 != 0u) {
                const uint32_t nv = (uint32_t)__popc(m_all3);
                uint32_t o_sum = 0u;
                if ((m_all3 >> lane) & 1u) {
                    const uint32_t r = (uint32_t)__popc(m_all3 & ((1u << lane) - 1u));
                    s_o[warp][r]  = (uint8_t)lane;
                    s_da[warp][r] = __ldg(&d_l5d0[(size_t)a  * 32u + lane]);
                    s_db[warp][r] = __ldg(&d_l5d0[(size_t)bb * 32u + lane]);
                    s_dc[warp][r] = __ldg(&d_l5d0[(size_t)c  * 32u + lane]);
                    o_sum = lane;
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) o_sum += __shfl_xor_sync(0xFFFFFFFFu, o_sum, off);
                const uint32_t o_sum_768 = o_sum * 768u;
                __syncwarp();

                uint32_t b_cnt = 0u;
                uint32_t q_cnt_lane = 0u, q_sum_lane = 0u;

                auto flush_buckets = [&]() {
                    __syncwarp();
                    for (uint32_t idx = s4; idx < b_cnt; idx += 4u) {
                        const uint32_t pk = s_work[warp].qbuf[idx][l8];
                        const int32_t  xa = (int32_t)(pk & 0xFu) - 8;
                        const int32_t  xb = (int32_t)((pk >> 4) & 0xFu) - 8;
                        const int32_t  xc = (int32_t)((pk >> 8) & 0xFu) - 8;
                        const uint32_t q  = ((pk >> 12) << 3) | l8;
                        const uint32_t kq = q + 39595u;
                        q_cnt_lane++;
                        q_sum_lane += q;
                        for (uint32_t i = 0u; i < nv; ++i) {
                            const uint32_t o  = (uint32_t)s_o[warp][i];
                            const int32_t  ga = (int32_t)s_da[warp][i] * xa;
                            const int32_t  gb = (int32_t)s_db[warp][i] * xb;
                            const int32_t  gc = (int32_t)s_dc[warp][i] * xc;
                            acc += c_corr3_noclip_noK(ga, gb, gc, o * 768u + kq);
                        }
                    }
                    __syncwarp();
                    b_cnt = 0u;
                };

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                if constexpr (!SMALL_L2) {
                    (void)d_l5in0_p8;
                    const uint32_t *xa_p = d_l5in0_p4 + (size_t)a  * 192u;
                    const uint32_t *xb_p = d_l5in0_p4 + (size_t)bb * 192u;
                    const uint32_t *xc_p = d_l5in0_p4 + (size_t)c  * 192u;
                    auto scan_p4_g = [&](int g, uint32_t pa, uint32_t pb, uint32_t pc) {
                        const int qbase = g * 128 + (int)lane;
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const int32_t xa = (int32_t)(int8_t)(pa >> (t * 8));
                            const int32_t xb = (int32_t)(int8_t)(pb >> (t * 8));
                            const int32_t xc = (int32_t)(int8_t)(pc >> (t * 8));
                            const bool act = (xa != 0) && (xb != 0) && (xc != 0);
                            const uint32_t amask = __ballot_sync(0xFFFFFFFFu, act);
                            if (amask) {
                                const uint32_t bm    = amask & bkt_mask;
                                const uint32_t n_add = (uint32_t)__popc(bm);
                                if (__any_sync(0xFFFFFFFFu, b_cnt + n_add > QCAP)) {
                                    flush_buckets();
                                }
                                if (act) {
                                    const uint32_t rank = (uint32_t)__popc(bm & below_bkt);
                                    const uint32_t q_hi = (uint32_t)(qbase + t * 32) >> 3;
                                    const uint32_t na   = (uint32_t)(xa + 8) & 0xFu;
                                    const uint32_t nb   = (uint32_t)(xb + 8) & 0xFu;
                                    const uint32_t nc   = (uint32_t)(xc + 8) & 0xFu;
                                    s_work[warp].qbuf[b_cnt + rank][l8] = na | (nb << 4) | (nc << 8) | (q_hi << 12);
                                }
                                b_cnt += n_add;
                            }
                        }
                    };
                    const uint4 va4 = __ldg(reinterpret_cast<const uint4*>(xa_p) + lane);
                    const uint4 vb4 = __ldg(reinterpret_cast<const uint4*>(xb_p) + lane);
                    const uint4 vc4 = __ldg(reinterpret_cast<const uint4*>(xc_p) + lane);
                    scan_p4_g(0, va4.x, vb4.x, vc4.x);
                    scan_p4_g(1, va4.y, vb4.y, vc4.y);
                    scan_p4_g(2, va4.z, vb4.z, vc4.z);
                    scan_p4_g(3, va4.w, vb4.w, vc4.w);
                    const uint2 va2 = __ldg(reinterpret_cast<const uint2*>(xa_p + 128u) + lane);
                    const uint2 vb2 = __ldg(reinterpret_cast<const uint2*>(xb_p + 128u) + lane);
                    const uint2 vc2 = __ldg(reinterpret_cast<const uint2*>(xc_p + 128u) + lane);
                    scan_p4_g(4, va2.x, vb2.x, vc2.x);
                    scan_p4_g(5, va2.y, vb2.y, vc2.y);
                } else
#endif
                {
                    (void)d_l5in0_p4;
                    const uint32_t *xa_p = d_l5in0_p8 + (size_t)a  * 96u;
                    const uint32_t *xb_p = d_l5in0_p8 + (size_t)bb * 96u;
                    const uint32_t *xc_p = d_l5in0_p8 + (size_t)c  * 96u;
                    #pragma unroll 1
                    for (int g = 0; g < 3; ++g) {
                        const uint32_t off = c_l5in_p8_off((uint32_t)g, lane);
                        const uint32_t pa = __ldg(&xa_p[off]);
                        const uint32_t pb = __ldg(&xb_p[off]);
                        const uint32_t pc = __ldg(&xc_p[off]);
                        #pragma unroll 1
                        for (int h = 0; h < 2; ++h) {
                            const uint32_t qbase = (uint32_t)(g * 256 + h * 128) + lane;
                            const uint32_t s_off = (uint32_t)(h * 4);
                            #pragma unroll 1
                            for (int t = 0; t < 4; ++t) {
                                const uint32_t sh = (uint32_t)(t * 8) + s_off;
                                const uint32_t na = (pa >> sh) & 0xFu;
                                const uint32_t nb = (pb >> sh) & 0xFu;
                                const uint32_t nc = (pc >> sh) & 0xFu;
                                const bool act = (na != 8u) && (nb != 8u) && (nc != 8u);
                                const uint32_t amask = __ballot_sync(0xFFFFFFFFu, act);
                                if (amask) {
                                    const uint32_t bm    = amask & bkt_mask;
                                    const uint32_t n_add = (uint32_t)__popc(bm);
                                    if (__any_sync(0xFFFFFFFFu, b_cnt + n_add > QCAP)) {
                                        flush_buckets();
                                    }
                                    if (act) {
                                        const uint32_t rank = (uint32_t)__popc(bm & below_bkt);
                                        const uint32_t q_hi = (qbase + (uint32_t)(t * 32)) >> 3;
                                        s_work[warp].qbuf[b_cnt + rank][l8] = na | (nb << 4) | (nc << 8) | (q_hi << 12);
                                    }
                                    b_cnt += n_add;
                                }
                            }
                        }
                    }
                }
                if (__any_sync(0xFFFFFFFFu, b_cnt > 0u)) flush_buckets();
                // Hoisted -K subtraction ONCE per lane for the entire candidate!
                acc -= q_cnt_lane * (o_sum_768 + nv * 39595u) + nv * q_sum_lane;
            }

            // 3) Conv+L6 triple-overlap correction via Mod-8 Bucket Compaction (ZERO extra SMEM!)
            const uint32_t *ma = d_cl6m0 + (size_t)a  * 45u;
            const uint32_t *mb = d_cl6m0 + (size_t)bb * 45u;
            const uint32_t *mc = d_cl6m0 + (size_t)c  * 45u;
            const uint32_t m3_lo = __ldg(&ma[lane]) & __ldg(&mb[lane]) & __ldg(&mc[lane]);
            const uint32_t m3_hi = (lane < 13u)
                ? (__ldg(&ma[32u + lane]) & __ldg(&mb[32u + lane]) & __ldg(&mc[32u + lane]))
                : 0u;
            uint32_t act_lo = __ballot_sync(0xFFFFFFFFu, m3_lo != 0u);
            uint32_t act_hi = __ballot_sync(0xFFFFFFFFu, m3_hi != 0u);
            const size_t off_a = (size_t)a  * CL6_STRIDE;
            const size_t off_b = (size_t)bb * CL6_STRIDE;
            const size_t off_c = (size_t)c  * CL6_STRIDE;
            uint32_t cl_cnt = 0u;
            auto flush_cl6 = [&]() {
                __syncwarp();
                for (uint32_t idx = s4; idx < cl_cnt; idx += 4u) {
                    const uint32_t ci = (uint32_t)s_work[warp].ci[idx][l8];
                    const int32_t ga = c_ld_cl6g_split(d_cl6g0_i8, d_cl6g0_fb, off_a + (size_t)ci);
                    const int32_t gb = c_ld_cl6g_split(d_cl6g0_i8, d_cl6g0_fb, off_b + (size_t)ci);
                    const int32_t gc = c_ld_cl6g_split(d_cl6g0_i8, d_cl6g0_fb, off_c + (size_t)ci);
                    acc += c_corr3_clip(ga, gb, gc, neb_conv_l6_kconst((int)ci));
                }
                __syncwarp();
                cl_cnt = 0u;
            };
            auto push_cl6_word = [&](uint32_t w, uint32_t m3) {
                const uint32_t bm = m3 & bkt_mask;
                const uint32_t n_add = (uint32_t)__popc(bm);
                if (__any_sync(0xFFFFFFFFu, cl_cnt + n_add > 32u)) flush_cl6();
                if ((m3 >> lane) & 1u) {
                    const uint32_t rank = (uint32_t)__popc(bm & below_bkt);
                    s_work[warp].ci[cl_cnt + rank][l8] = (uint16_t)(w * 32u + lane);
                }
                cl_cnt += n_add;
            };
            while (act_lo) {
                const uint32_t w = (uint32_t)(__ffs((int)act_lo) - 1); act_lo &= act_lo - 1u;
                push_cl6_word(w, __shfl_sync(0xFFFFFFFFu, m3_lo, (int)w));
            }
            while (act_hi) {
                const uint32_t wl = (uint32_t)(__ffs((int)act_hi) - 1); act_hi &= act_hi - 1u;
                push_cl6_word(32u + wl, __shfl_sync(0xFFFFFFFFu, m3_hi, (int)wl));
            }
            if (__any_sync(0xFFFFFFFFu, cl_cnt > 0u)) flush_cl6();

            acc += base_term;
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
            if (lane < 8u) s_d0[warp][lane][b ^ lane] = acc;
            if (lane == 0u) {
                s_nonce[warp][b] = job.nonce;
                s_a1k[warp][b]   = job.a1_k;
            }
        }
        __syncwarp();

        // 32x SIMT parallel tail: ALL 32 lanes execute Slot-1 LUT + Header BLAKE3 + Combined BLAKE3!
        if (lane < n_in) {
            uint32_t d0[8], d1[8], key[8];
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) d0[w] = s_d0[warp][w][lane ^ w];
            const uint32_t nonce = s_nonce[warp][lane];
            const uint32_t a1_k  = s_a1k[warp][lane];
            const uint32_t k1    = (a1_k >> 29) & 7u;
            if (k1 == 0u) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) d1[j] = c_D0[j];
            } else if (k1 == 1u) {
                const uint32_t s1 = a1_k & 0x1FFFu;
                const uint4 *sp = reinterpret_cast<const uint4*>(&d_single1[(size_t)s1 * 8u]);
                const uint4 v0 = __ldg(&sp[0]), v1 = __ldg(&sp[1]);
                d1[0]=v0.x; d1[1]=v0.y; d1[2]=v0.z; d1[3]=v0.w;
                d1[4]=v1.x; d1[5]=v1.y; d1[6]=v1.z; d1[7]=v1.w;
            } else {
                uint32_t x = a1_k & 0x1FFFu, y = (a1_k >> 13) & 0x1FFFu;
                if (x > y) { uint32_t t = x; x = y; y = t; }
                const uint64_t pi = neb_pair_idx(x, y, M1) * 8ull;
                const uint4 *pp = reinterpret_cast<const uint4*>(&d_pair1[pi]);
                const uint4 v0 = c_ld_pair1_v4<SMALL_L2>(&pp[0]), v1 = c_ld_pair1_v4<SMALL_L2>(&pp[1]);
                d1[0]=v0.x; d1[1]=v0.y; d1[2]=v0.z; d1[3]=v0.w;
                d1[4]=v1.x; d1[5]=v1.y; d1[6]=v1.z; d1[7]=v1.w;
            }
            c_b3_header_key_s1(c_pre, nonce, key, k_one);
            if (c_b3_combined_le_fast_s1(d0, d1, key, k_one)) {
                c_record_hit(nonce, d_hits, max_hits);
            }
        }
        __syncwarp();
    }
}

// ============================================================================
// HONEST OPTIMIZED KERNEL (100% of nonces evaluated, ZERO skipping!)
// ============================================================================
template <bool SMALL_L2 = false>
__global__ void __launch_bounds__(256) k_mine_combined_honest_warp(
    uint32_t N0, uint32_t N1,
    uint32_t M0, uint32_t M1,
    uint32_t start_nonce, uint32_t count,
    const uint16_t *__restrict__ d_aid0,
    const uint32_t *__restrict__ d_single0,
    const uint32_t *__restrict__ d_pair0, // may be nullptr
    const int8_t   *__restrict__ d_l5d0,
    const uint32_t *__restrict__ d_l5in0_p4,
    const uint32_t *__restrict__ d_l5in0_p8,
    const uint32_t *__restrict__ d_cl6_meta0,
    const int8_t   *__restrict__ d_cl6g0_i8,
    const int16_t  *__restrict__ d_cl6g0_fb,
    const uint16_t *__restrict__ d_aid1,
    const uint32_t *__restrict__ d_single1,
    const uint32_t *__restrict__ d_pair1, // may be nullptr
    const int8_t   *__restrict__ d_l5d1,
    const uint32_t *__restrict__ d_l5in1_p4,
    const uint32_t *__restrict__ d_l5in1_p8,
    const uint32_t *__restrict__ d_cl6_meta1,
    const int8_t   *__restrict__ d_cl6g1_i8,
    const int16_t  *__restrict__ d_cl6g1_fb,
    uint32_t       *__restrict__ d_hits,
    uint32_t max_hits,
    const volatile uint32_t *d_abort)
{
    __shared__ uint16_t s_a0[8][16];
    __shared__ uint16_t s_a1[8][16];
    __shared__ uint32_t s_u0[8][16];
    __shared__ uint32_t s_u1[8][16];
    __shared__ uint32_t s_key[8][8];

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t total_warps = (uint64_t)gridDim.x * 8ull;
    const uint64_t warp_gid = (uint64_t)blockIdx.x * 8ull + (uint64_t)warp;

    for (uint64_t off = warp_gid; off < (uint64_t)count; off += total_warps) {
        if (off >= total_warps && ((off & 511ull) == 0ull) && d_abort) {
            uint32_t ab = (lane == 0u) ? *d_abort : 0u;
            if (__shfl_sync(0xFFFFFFFFu, ab, 0)) break;
        }
        const uint32_t nonce = start_nonce + (uint32_t)off;

        if (lane == 0u) {
            uint32_t k[8];
            c_b3_header_key(c_pre, nonce, k);
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_key[warp][j] = k[j];
        }
        __syncwarp();
        if (lane == 0u) {
            uint32_t k[8], u0[16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) k[j] = s_key[warp][j];
            c_chacha8_block<0u>(k, u0);
            #pragma unroll
            for (int j = 0; j < 16; ++j) s_u0[warp][j] = u0[j];
        } else if (lane == 1u) {
            uint32_t k[8], u1[16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) k[j] = s_key[warp][j];
            c_chacha8_block<1u>(k, u1);
            #pragma unroll
            for (int j = 0; j < 16; ++j) s_u1[warp][j] = u1[j];
        }
        __syncwarp();

        uint16_t aid = 0xFFFFu;
        if (lane < 16u) {
            const uint32_t idx = __umulhi(s_u0[warp][lane], N0);
            aid = __ldg(&d_aid0[idx]);
        } else {
            const uint32_t idx = __umulhi(s_u1[warp][lane - 16u], N1);
            aid = __ldg(&d_aid1[idx]);
        }
        const uint32_t amask = __ballot_sync(0xFFFFFFFFu, aid != 0xFFFFu);
        const uint32_t m0 = amask & 0xFFFFu;
        const uint32_t m1 = amask >> 16;
        const uint32_t k0 = (uint32_t)__popc(m0);
        const uint32_t k1 = (uint32_t)__popc(m1);
        if (lane < 16u && aid != 0xFFFFu) {
            const uint32_t r = (uint32_t)__popc(m0 & ((1u << lane) - 1u));
            s_a0[warp][r] = aid;
        } else if (lane >= 16u && aid != 0xFFFFu) {
            const uint32_t r = (uint32_t)__popc(m1 & ((1u << (lane - 16u)) - 1u));
            s_a1[warp][r] = aid;
        }
        __syncwarp();

        const uint32_t d0_lane = d_eval_kep1_warp_any<SMALL_L2>(
            lane, k0, s_a0[warp], M0, d_single0, d_pair0, d_l5d0, d_l5in0_p4, d_l5in0_p8, d_cl6_meta0, d_cl6g0_i8, d_cl6g0_fb);
        const uint32_t d1_lane = d_eval_kep1_warp_any<SMALL_L2>(
            lane, k1, s_a1[warp], M1, d_single1, d_pair1, d_l5d1, d_l5in1_p4, d_l5in1_p8, d_cl6_meta1, d_cl6g1_i8, d_cl6g1_fb);

        uint32_t d0[8], d1[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            d0[j] = __shfl_sync(0xFFFFFFFFu, d0_lane, j);
            d1[j] = __shfl_sync(0xFFFFFFFFu, d1_lane, j);
        }
        if (lane == 0u) {
            uint32_t k[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) k[j] = s_key[warp][j];
            if (c_b3_combined_le_fast(d0, d1, k, 1u)) {
                c_record_hit(nonce, d_hits, max_hits);
            }
        }
    }
}

// ============================================================================
// PRE-30420 SINGLE-SLOT FALLBACK (Slot 1 k<=2 fused LUT using ChaCha8 ctr=0!)
// ============================================================================
template <bool ALLOW_PAIR1>
__global__ void __launch_bounds__(256) k_mine_single_slot1_k2(
    uint32_t N1, uint32_t M1,
    uint32_t start_nonce, uint32_t count,
    const uint32_t *__restrict__ d_bits1,
    const uint16_t *__restrict__ d_aid1,
    const uint32_t *__restrict__ d_single1,
    const uint32_t *__restrict__ d_pair1,
    uint32_t       *__restrict__ d_eval_cnt,
    uint32_t       *__restrict__ d_hits,
    uint32_t max_hits,
    const volatile uint32_t *d_abort)
{
    __shared__ uint32_t s_bits1[512];
    const uint32_t w1 = (N1 + 31u) >> 5;
    for (uint32_t i = threadIdx.x; i < w1; i += 256u) s_bits1[i] = d_bits1[i];
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t tid_global = blockIdx.x * 256u + threadIdx.x;
    const uint64_t grid_stride64 = (uint64_t)gridDim.x * 256ull;
    constexpr uint32_t KMAX = ALLOW_PAIR1 ? 2u : 1u;
    uint32_t eval_acc = 0u;

    const uint64_t n_iters = ((uint64_t)count + grid_stride64 - 1ull) / grid_stride64;
    for (uint64_t it = 0ull; it < n_iters; ++it) {
        if (it > 0ull && ((it + (uint64_t)(blockIdx.x * 8u + (threadIdx.x >> 5))) & 63ull) == 0ull && d_abort) {
            uint32_t ab = (lane == 0u) ? *d_abort : 0u;
            if (__shfl_sync(0xFFFFFFFFu, ab, 0)) break;
        }
        const uint64_t off = (uint64_t)tid_global + it * grid_stride64;
        bool keep = false;
        uint32_t nonce = start_nonce + (uint32_t)off;
        uint32_t key[8];
        uint32_t k = 0u, r0 = 0u, r1 = 0u;

        if (off < (uint64_t)count) {
            c_b3_header_key(c_pre, nonce, key);
            uint32_t u[16];
            c_chacha8_block<0u>(key, u); // Pre-30420 single-slot uses ChaCha8 block 0!
            uint32_t cnt = 0u;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t idx = __umulhi(u[j], N1);
                if ((s_bits1[idx >> 5] >> (idx & 31u)) & 1u) {
                    if (cnt == 0u) r0 = idx;
                    else if (cnt == 1u) r1 = idx;
                    cnt++;
                    if (cnt > KMAX) break;
                }
            }
            if (cnt <= KMAX) { k = cnt; keep = true; }
        }
        const uint32_t kmask = __ballot_sync(0xFFFFFFFFu, keep);
        if (kmask) {
            eval_acc += (uint32_t)__popc(kmask);
            if (keep) {
                uint32_t d[8];
                if (k == 0u) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) d[j] = c_D0[j];
                } else if (k == 1u) {
                    const uint32_t a = (uint32_t)__ldg(&d_aid1[r0]);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) d[j] = __ldg(&d_single1[(size_t)a * 8u + j]);
                } else if constexpr (ALLOW_PAIR1) {
                    uint32_t a = (uint32_t)__ldg(&d_aid1[r0]);
                    uint32_t b = (uint32_t)__ldg(&d_aid1[r1]);
                    if (a > b) { uint32_t t = a; a = b; b = t; }
                    const uint64_t pi = neb_pair_idx(a, b, M1) * 8ull;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) d[j] = __ldg(&d_pair1[pi + j]);
                }
                if (c_b3_single_le_fast(d, key)) {
                    c_record_hit(nonce, d_hits, max_hits);
                }
            }
        }
    }
    if (lane == 0u && eval_acc) atomicAdd(d_eval_cnt, eval_acc);
}

// ============================================================================
// Host Engine State & Management
// ============================================================================
struct SlotGpu {
    uint32_t N = 0;
    uint32_t act_words = 0;
    std::vector<uint8_t> vals; // N * 784
    std::vector<uint8_t> labs; // N

    bool valid = false;
    bool has_pair = false;
    uint8_t weights_hash[32] = {0};
    neb2_model model{};
    uint32_t M = 0;

    struct ModelHistEntry {
        std::array<uint8_t, 32> wh{};
        neb2_model model{};
    };
    std::deque<ModelHistEntry> model_hist; // keeps recent models for race-free async CPU verification

    uint8_t  *d_vals = nullptr;
    uint8_t  *d_labs = nullptr;
    int8_t   *d_model_w = nullptr;
    uint32_t *d_active_cnt = nullptr;
    uint32_t *d_act_bits = nullptr;
    uint8_t  *d_act_bytes = nullptr; // 1-byte active table for Stage-1 SMEM fast count
    uint16_t *d_aid = nullptr;

    // Single contiguous L2-pinnable hot arena (256B-aligned sub-tables, tightly M-packed):
    // Order: d_single -> d_d5m -> d_cl6_meta -> d_l5d -> d_cl6m -> d_l5in_p4 -> d_cl6g_i8 (LAST!)
    // On sm_80+, active pinned span is ~12.57 MiB at M=5352 (leaves 35+ MiB L2 for d_pair1 & s1!)
    uint8_t  *d_hot_arena = nullptr;
    uint8_t  *d_build_arena = nullptr; // Fixed MAX_M_COMB staging buffer written by k_sample_grad_kep1_slot
    size_t    hot_total_bytes = 0;
    size_t    hot_pin_bytes = 0;       // Smart L2 pin span (excludes d_cl6m & excludes d_cl6g_i8 on small_l2!)
    uint32_t *d_single = nullptr;
    uint32_t *d_d5m = nullptr;
    uint32_t *d_cl6_meta = nullptr;  // low 12b: ovf12; bits 16..23: min(max_abs, 255)
    int8_t   *d_l5d = nullptr;
    uint32_t *d_l4_row_off = nullptr;// (M+1) u32s prefix offsets for precomputed active L4 singleton rows
    uint32_t *d_l4_row = nullptr;    // total_l4_rows * 8 u32s precomputed singleton L4 deltas
    uint4    *d_meta4 = nullptr;     // M x uint4 {d_d5m, d_cl6_meta, d_l4_row_off, 0} for 128b Burst-1!
    uint32_t *d_cl6m = nullptr;
    uint32_t *d_l5in_p4 = nullptr;   // 192 u32s/sample (uint4+uint2 int8x4 for large-L2 sm_80+)
    int8_t   *d_cl6g_i8 = nullptr;   // Split-int8 (sentinel -128 -> cold d_cl6g fallback)
    uint32_t *d_l5in_p8 = nullptr;   // 96 u32s/sample (uint2+uint32 biased 4-bit for sm_75/small-L2)
    uint32_t *d_extra_l5in = nullptr;// Backing alloc outside arena (d_l5in_p8 when !small_l2, d_l5in_p4 when small_l2)
    int16_t  *d_cl6g = nullptr;      // Cold exact int16 fallback (~0.02% sentinel access, outside arena)
    uint32_t *d_slot_stats = nullptr;// [0]=sum_popc_d5m, [1]=sum_ovf12_nz
    double    avg_d5m = 8.5;
    double    ovf_frac = 0.25;
    double    mov3_pmf[33] = {0};
    double    mov4_pmf[33] = {0};
    double    avg_sing3 = 8.5;
    double    avg_sing4 = 7.75;
    bool      has_mov_pmf = false;
    uint32_t *d_b_single = nullptr;
    uint32_t *d_b_d5m = nullptr;
    uint32_t *d_b_cl6_meta = nullptr;
    uint32_t *d_b_cl6_wmeta = nullptr;
    int8_t   *d_b_l5d = nullptr;
    uint32_t *d_b_cl6m = nullptr;
    uint32_t *d_b_l5in_p4 = nullptr;
    uint32_t *d_b_l5in_p8 = nullptr;
    int8_t   *d_b_cl6g_i8 = nullptr;
    uint32_t *d_pair = nullptr;      // Lazily allocated up to MAX_M_PAIR
    uint32_t  d_pair_cap_M = 0;
    uint32_t *d_triple = nullptr;    // Lazily allocated D_TRIPLE1 (0 <= a < b < c < R1)
    size_t    d_triple_cap_entries = 0;
    uint32_t  R1_triple = 0;
    bool      has_triple = false;
};

struct QueueSlot {
    CandJob  *d_lut_q = nullptr;
    CandJob  *d_eval0_q3 = nullptr;
    CandJob  *d_eval0_q4 = nullptr;
    CandJob  *d_eval1_q3 = nullptr;
    CandJob  *d_eval1_q4 = nullptr;
    uint32_t *d_q_cnts = nullptr;    // [0..4]=q_cnts, [5]=fused, [6..9]=work_ctr for q3,q4,q1_3,q1_4
    CombS1Queues *d_s1_qs = nullptr;
    uint32_t *h_cnt_pinned = nullptr;
    uint32_t *d_hits = nullptr;      // Per-slot disjoint hits buffer for overlap safety
};

struct CombinedEngine {
    int gpu_id = 0;
    int sm_count = 0;
    int sm_major = 0;
    int sm_minor = 0;
    size_t l2_bytes = 0;
    size_t total_vram_bytes = 0;
    size_t l2_pin_cap = 0;
    size_t l2_max_win = 0;
    bool small_l2 = false;
    bool l2_pinned = false;
    int user_m3_max = -1; // -1 = auto-tuned, 0..32 = explicit override for Order-2 IE k0==3
    int user_m3_ov_max = -1; // -1 = auto knapsack, 0..32 = explicit popc(m_ov) limit for HYBRID k0==3
    int user_m4_ov_max = -1; // -1 = auto knapsack, 0..32 = explicit popc(m_ov) limit for HYBRID k0==4
    CombB3HeaderPre h_pre{};
    struct OccCacheEntry { const void *fn; size_t smem; uint32_t blocks; };
    std::vector<OccCacheEntry> occ_cache;

    bool has_dataset_hash = false;
    uint8_t dataset_hash[32] = {0};

    SlotGpu s[2];
    uint32_t h_D0[8] = {0};
    uint32_t h_D0_L4[8] = {0};

    mutable std::mutex snap_mu;

    QueueSlot qslot[2];
    uint32_t *d_hits = nullptr;
    uint32_t *h_build_pinned = nullptr;
    uint32_t *h_hits_pinned = nullptr;
    uint32_t *h_abort_pinned = nullptr;
    volatile uint32_t *d_abort = nullptr;
    cudaStream_t stream = nullptr;     // Stage-1 / build stream
    cudaStream_t stream_s2 = nullptr;  // High-priority Stage-2 stream
    cudaStream_t stream_lut = nullptr; // Concurrent LUT stream
    cudaEvent_t ev_s1_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_hits_zero = nullptr;
    cudaEvent_t ev_lut_done = nullptr;
    cudaStream_t l2_pinned_stream = nullptr;
    void  *l2_pinned_ptr = nullptr;
    size_t l2_pinned_bytes = 0;
};

static uint32_t get_le32_h(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1]<<8) | ((uint32_t)p[2]<<16) | ((uint32_t)p[3]<<24);
}
static inline uint32_t comb_popc32(uint32_t x) {
#if defined(_MSC_VER)
    return (uint32_t)__popcnt(x);
#else
    return (uint32_t)__builtin_popcount(x);
#endif
}

struct CombDsCtx { const uint8_t *vals, *labs; };
static int comb_ds_get(void *ctx, uint32_t idx, uint8_t *x) {
    CombDsCtx *c = (CombDsCtx*)ctx;
    memcpy(x, c->vals + (size_t)idx * 784, 784);
    return (int)c->labs[idx];
}

const char *comb_strategy_name(CombinedStrategy s) {
    switch (s) {
        case COMB_AUTO:         return "auto";
        case COMB_HYBRID_K4_K2: return "hybrid42";
        case COMB_HYBRID_K3_K2: return "ie2_k3";
        case COMB_HYBRID_K4_K1: return "hybrid41";
        case COMB_LUT_K2_K2:    return "lut22";
        case COMB_LUT_K1_K1:    return "lut11";
        case COMB_HONEST:       return "honest";
        case COMB_SINGLE_SLOT1: return "single1";
        case COMB_CROSS_L:      return "cross_l";
        case COMB_HYBRID_K2_K4: return "hybrid24";
        case COMB_LUT_K2_K3:    return "lut23";
        case COMB_HYBRID_K3_K3: return "hybrid33";
        case COMB_IE3_M0_LUT3:  return "ie3_lut3";
        case COMB_HYBRID_K4_K3: return "hybrid43";
        case COMB_CROSS_43:     return "cross43";
        default:                return "unknown";
    }
}

CombinedStrategy comb_parse_strategy(const char *s) {
    if (!s) return COMB_AUTO;
    std::string m(s);
    if (m == "auto") return COMB_AUTO;
    if (m == "hybrid42" || m == "hybrid" || m == "k4k2") return COMB_HYBRID_K4_K2;
    if (m == "ie2_k3" || m == "hybrid32_ie2" || m == "hybrid32" || m == "ie2" || m == "k3k2") return COMB_HYBRID_K3_K2;
    if (m == "hybrid41" || m == "k4k1") return COMB_HYBRID_K4_K1;
    if (m == "lut22" || m == "k2k2") return COMB_LUT_K2_K2;
    if (m == "lut11" || m == "k1k1" || m == "lut") return COMB_LUT_K1_K1;
    if (m == "honest" || m == "full") return COMB_HONEST;
    if (m == "single1") return COMB_SINGLE_SLOT1;
    if (m == "cross_l" || m == "cross" || m == "cross42") return COMB_CROSS_L;
    if (m == "hybrid24" || m == "k2k4") return COMB_HYBRID_K2_K4;
    if (m == "lut23" || m == "k2k3") return COMB_LUT_K2_K3;
    if (m == "hybrid33" || m == "k3k3") return COMB_HYBRID_K3_K3;
    if (m == "ie3_lut3" || m == "ie3" || m == "m0_lut3") return COMB_IE3_M0_LUT3;
    if (m == "hybrid43" || m == "h43" || m == "k4k3") return COMB_HYBRID_K4_K3;
    if (m == "cross43" || m == "c43") return COMB_CROSS_43;
    return COMB_AUTO;
}

static bool init_slot_gpu(SlotGpu &sg, uint32_t N, const uint8_t *vals, const uint8_t *labs, bool small_l2) {
    if (N == 0 || N > MAX_N_COMB) {
        fprintf(stderr, "[COMB] Invalid slot dataset N=%u (max %u)\n", N, MAX_N_COMB);
        return false;
    }
    sg.N = N;
    sg.act_words = (N + 31u) >> 5;
    sg.vals.assign(vals, vals + (size_t)N * 784u);
    sg.labs.assign(labs, labs + N);
    CK(cudaMalloc(&sg.d_vals,       (size_t)N * 784u));
    CK(cudaMalloc(&sg.d_labs,       (size_t)N));
    CK(cudaMalloc(&sg.d_model_w,    26000));
    CK(cudaMalloc(&sg.d_active_cnt, sizeof(uint32_t)));
    CK(cudaMalloc(&sg.d_slot_stats, 2u * sizeof(uint32_t)));
    CK(cudaMalloc(&sg.d_act_bits,   (MAX_N_COMB / 32u) * sizeof(uint32_t)));
    CK(cudaMalloc(&sg.d_act_bytes,  (size_t)MAX_N_COMB));
    CK(cudaMalloc(&sg.d_aid,        MAX_N_COMB * sizeof(uint16_t)));

    // Allocate fixed MAX_M_COMB staging buffer (d_build_arena) + M-packable hot arena (d_hot_arena):
    // Order (!small_l2): d_single -> d_d5m -> d_cl6_meta -> d_l5d -> d_l5in_p4 -> d_cl6g_i8 -> d_cl6m (LAST!)
    // Order ( small_l2): d_single -> d_d5m -> d_cl6_meta -> d_l5d -> d_l5in_p8 -> d_cl6g_i8 -> d_cl6m (LAST!)
    auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
    size_t off = 0;
    const size_t off_single  = off; off += align256((size_t)MAX_M_COMB * 8u * sizeof(uint32_t));
    const size_t off_d5m     = off; off += align256((size_t)MAX_M_COMB * sizeof(uint32_t));
    const size_t off_cl6meta = off; off += align256((size_t)MAX_M_COMB * sizeof(uint32_t));
    const size_t off_l5d     = off; off += align256((size_t)MAX_M_COMB * 32u * sizeof(int8_t));
    const size_t off_l5in    = off; off += align256((size_t)MAX_M_COMB * (small_l2 ? 96u : 192u) * sizeof(uint32_t));
    const size_t off_cl6i8   = off; off += align256((size_t)MAX_M_COMB * CL6_STRIDE * sizeof(int8_t));
    const size_t off_cl6m    = off; off += align256((size_t)MAX_M_COMB * 45u * sizeof(uint32_t));
    const size_t off_l4cap   = off + align256((size_t)(MAX_M_COMB + 1u) * sizeof(uint32_t))
                                   + align256((size_t)MAX_M_COMB * 32u * 8u * sizeof(uint32_t))
                                   + align256((size_t)MAX_M_COMB * sizeof(uint4));
    CK(cudaMalloc(&sg.d_hot_arena,   off_l4cap));
    CK(cudaMalloc(&sg.d_build_arena, off + align256((size_t)MAX_M_COMB * sizeof(uint32_t))));
    sg.hot_total_bytes = off_l4cap;
    sg.hot_pin_bytes   = small_l2 ? off_cl6i8 : off_cl6m;
    sg.d_single        = reinterpret_cast<uint32_t*>(sg.d_hot_arena + off_single);
    sg.d_d5m           = reinterpret_cast<uint32_t*>(sg.d_hot_arena + off_d5m);
    sg.d_cl6_meta      = reinterpret_cast<uint32_t*>(sg.d_hot_arena + off_cl6meta);
    sg.d_l5d           = reinterpret_cast<int8_t*>  (sg.d_hot_arena + off_l5d);
    sg.d_l4_row_off    = reinterpret_cast<uint32_t*>(sg.d_hot_arena + off);
    sg.d_l4_row        = reinterpret_cast<uint32_t*>(sg.d_hot_arena + off + align256((size_t)(MAX_M_COMB + 1u) * sizeof(uint32_t)));
    sg.d_meta4         = reinterpret_cast<uint4*>   (sg.d_hot_arena + off + align256((size_t)(MAX_M_COMB + 1u) * sizeof(uint32_t))
                                                                          + align256((size_t)MAX_M_COMB * 32u * 8u * sizeof(uint32_t)));
    sg.d_cl6g_i8       = reinterpret_cast<int8_t*>  (sg.d_hot_arena + off_cl6i8);
    sg.d_cl6m          = reinterpret_cast<uint32_t*>(sg.d_hot_arena + off_cl6m);
    sg.d_b_single      = reinterpret_cast<uint32_t*>(sg.d_build_arena + off_single);
    sg.d_b_d5m         = reinterpret_cast<uint32_t*>(sg.d_build_arena + off_d5m);
    sg.d_b_cl6_meta    = reinterpret_cast<uint32_t*>(sg.d_build_arena + off_cl6meta);
    sg.d_b_cl6_wmeta   = reinterpret_cast<uint32_t*>(sg.d_build_arena + off);
    sg.d_b_l5d         = reinterpret_cast<int8_t*>  (sg.d_build_arena + off_l5d);
    sg.d_b_cl6g_i8     = reinterpret_cast<int8_t*>  (sg.d_build_arena + off_cl6i8);
    sg.d_b_cl6m        = reinterpret_cast<uint32_t*>(sg.d_build_arena + off_cl6m);

    CK(cudaMalloc(&sg.d_extra_l5in, (size_t)MAX_M_COMB * (small_l2 ? 192u : 96u) * sizeof(uint32_t)));
    if (small_l2) {
        sg.d_l5in_p8   = reinterpret_cast<uint32_t*>(sg.d_hot_arena + off_l5in);
        sg.d_b_l5in_p8 = reinterpret_cast<uint32_t*>(sg.d_build_arena + off_l5in);
        sg.d_l5in_p4   = sg.d_extra_l5in;
        sg.d_b_l5in_p4 = sg.d_extra_l5in;
    } else {
        sg.d_l5in_p4   = reinterpret_cast<uint32_t*>(sg.d_hot_arena + off_l5in);
        sg.d_b_l5in_p4 = reinterpret_cast<uint32_t*>(sg.d_build_arena + off_l5in);
        sg.d_l5in_p8   = sg.d_extra_l5in;
        sg.d_b_l5in_p8 = sg.d_extra_l5in;
    }
    CK(cudaMalloc(&sg.d_cl6g,    (size_t)MAX_M_COMB * CL6_STRIDE * sizeof(int16_t)));
    CK(cudaMemcpy(sg.d_vals, sg.vals.data(), (size_t)N * 784u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(sg.d_labs, sg.labs.data(), (size_t)N, cudaMemcpyHostToDevice));
    return true;
}

static void free_slot_gpu(SlotGpu &sg) {
    cudaFree(sg.d_vals); cudaFree(sg.d_labs); cudaFree(sg.d_model_w);
    cudaFree(sg.d_active_cnt); cudaFree(sg.d_slot_stats); cudaFree(sg.d_act_bits); cudaFree(sg.d_act_bytes); cudaFree(sg.d_aid);
    cudaFree(sg.d_hot_arena);
    cudaFree(sg.d_build_arena);
    cudaFree(sg.d_extra_l5in); cudaFree(sg.d_cl6g);
    if (sg.d_pair) cudaFree(sg.d_pair);
    if (sg.d_triple) cudaFree(sg.d_triple);
}

static CombinedEngine *comb_init_common(
    int gpu_id,
    uint32_t n0, const uint8_t *vals0, const uint8_t *labs0,
    uint32_t n1, const uint8_t *vals1, const uint8_t *labs1)
{
    CombinedEngine *e = new CombinedEngine();
    e->gpu_id = gpu_id;

    // Precompute KEP1 constants: D0 (all layers), D0_L4 (layer 4 only), cl6_k[1424]
    const neb2_arch *A = neb2_arch_get(NEB2_KEP1);
    for (int l = 0; l < A->nlayers; ++l) {
        const uint32_t base = 7919u * (uint32_t)(l + 1);
        for (int j = 0; j < A->l[l].nw; ++j) {
            e->h_D0[j & 7] += (uint32_t)j + base;
            if (l == 4) e->h_D0_L4[j & 7] += (uint32_t)j + base;
        }
    }

    CK(cudaSetDevice(gpu_id));
    if (cudaSetDeviceFlags(cudaDeviceMapHost | cudaDeviceScheduleBlockingSync) != cudaSuccess) cudaGetLastError();
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, gpu_id));
    e->sm_count = prop.multiProcessorCount;
    e->sm_major = prop.major;
    e->sm_minor = prop.minor;
    e->l2_bytes = (size_t)prop.l2CacheSize;
    e->total_vram_bytes = (size_t)prop.totalGlobalMem;
    e->small_l2 = (e->sm_major < 8) || (e->l2_bytes <= 8ull * 1024ull * 1024ull);
    if (e->sm_major >= 8 && prop.persistingL2CacheMaxSize > 0) {
        const size_t target_cap = std::max<size_t>(16ull * 1024ull * 1024ull, e->l2_bytes / 2ull);
        size_t cap = std::min<size_t>((size_t)prop.persistingL2CacheMaxSize, target_cap);
        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, cap) == cudaSuccess) {
            e->l2_pin_cap = cap;
            e->l2_max_win = (size_t)prop.accessPolicyMaxWindowSize;
        } else {
            cudaGetLastError();
        }
    }

    int low_p = 0, high_p = 0;
    if (cudaDeviceGetStreamPriorityRange(&low_p, &high_p) == cudaSuccess && high_p != low_p) {
        CK(cudaStreamCreateWithFlags(&e->stream,        cudaStreamNonBlocking));
        CK(cudaStreamCreateWithPriority(&e->stream_s2,  cudaStreamNonBlocking, high_p));
        CK(cudaStreamCreateWithPriority(&e->stream_lut, cudaStreamNonBlocking, high_p));
    } else {
        cudaGetLastError();
        CK(cudaStreamCreateWithFlags(&e->stream,     cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&e->stream_s2,  cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&e->stream_lut, cudaStreamNonBlocking));
    }
    CK(cudaEventCreateWithFlags(&e->ev_s1_done[0], cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&e->ev_s1_done[1], cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&e->ev_hits_zero,  cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&e->ev_lut_done,   cudaEventDisableTiming));

    if (!init_slot_gpu(e->s[0], n0, vals0, labs0, e->small_l2) || !init_slot_gpu(e->s[1], n1, vals1, labs1, e->small_l2)) {
        comb_destroy(e);
        return nullptr;
    }

    for (int qi = 0; qi < 2; ++qi) {
        QueueSlot &qs = e->qslot[qi];
        CK(cudaMalloc(&qs.d_lut_q,    (size_t)LUT_CAP  * sizeof(CandJob)));
        CK(cudaMalloc(&qs.d_eval0_q3, (size_t)Q3_CAP   * sizeof(CandJob)));
        CK(cudaMalloc(&qs.d_eval0_q4, (size_t)Q4_CAP   * sizeof(CandJob)));
        CK(cudaMalloc(&qs.d_eval1_q3, (size_t)Q1_3_CAP * sizeof(CandJob)));
        CK(cudaMalloc(&qs.d_eval1_q4, (size_t)Q1_4_CAP * sizeof(CandJob)));
        CK(cudaMalloc(&qs.d_q_cnts,   10u * sizeof(uint32_t)));
        CK(cudaMalloc(&qs.d_hits,     (MAX_HITS_COMB + 1u) * sizeof(uint32_t)));
        CK(cudaMalloc(&qs.d_s1_qs,    sizeof(CombS1Queues)));
        CombS1Queues h_qs{qs.d_lut_q, qs.d_eval0_q3, qs.d_eval0_q4, qs.d_eval1_q3, qs.d_eval1_q4, qs.d_q_cnts};
        CK(cudaMemcpy(qs.d_s1_qs, &h_qs, sizeof(CombS1Queues), cudaMemcpyHostToDevice));
        CK(cudaMallocHost(&qs.h_cnt_pinned, 6u * sizeof(uint32_t)));
    }
    CK(cudaMalloc(&e->d_hits,            (MAX_HITS_COMB + 1u) * sizeof(uint32_t)));
    CK(cudaMallocHost(&e->h_build_pinned, 4u * sizeof(uint32_t)));
    CK(cudaMallocHost(&e->h_hits_pinned,  (MAX_HITS_COMB + 1u) * sizeof(uint32_t)));
    if (cudaHostAlloc(&e->h_abort_pinned, sizeof(uint32_t), cudaHostAllocMapped) == cudaSuccess) {
        *e->h_abort_pinned = 0u;
        uint32_t *dev_ab = nullptr;
        if (cudaHostGetDevicePointer(&dev_ab, e->h_abort_pinned, 0) == cudaSuccess) {
            e->d_abort = dev_ab;
        } else {
            cudaGetLastError();
            cudaFreeHost(e->h_abort_pinned);
            e->h_abort_pinned = nullptr;
        }
    } else {
        cudaGetLastError();
        e->h_abort_pinned = nullptr;
    }

    CK(cudaMemcpyToSymbol(c_D0,    e->h_D0,    32));
    CK(cudaMemcpyToSymbol(c_D0_L4, e->h_D0_L4, 32));

    // Set preferred SMEM/L1 carveout per kernel so SMEM fits at full occupancy without starving L1 cache:
    // - Turing sm_75 (96 KB L1+SMEM): carve=66 -> 64 KB SMEM / 32 KB L1 (4 blk/SM)
    // - Ampere/Ada/Blackwell sm_80+:
    //     * carve_l1 = 50 -> 64 KB SMEM / 64 KB L1 (+129% L1 cache for <=16KB SMEM Stage-1/Stage-2B kernels!)
    //     * carve_hi = cudaSharedmemCarveoutMaxShared ONLY for >=19.5KB SMEM kernels (grad builder / ie2_k3)
    {
        const int carve_l1 = (e->sm_major == 7 && e->sm_minor == 5) ? 66 : 50;
        const int carve_hi = (e->sm_major == 7 && e->sm_minor == 5) ? 66 : cudaSharedmemCarveoutMaxShared;
        auto set_carve_val = [&](const void *fn, int carve) {
            if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, carve) != cudaSuccess) {
                cudaGetLastError();
            }
        };
        set_carve_val((const void*)k_sample_grad_kep1_slot, carve_hi);
        set_carve_val((const void*)k_build_triple1, carve_l1);
        if (e->sm_major >= 8) {
            set_carve_val((const void*)k_stage2_hybrid_p6_sm120<4, true, false, false>, carve_l1);
            set_carve_val((const void*)k_stage2_hybrid_p6_sm120<3, true, false, false>, carve_l1);
            set_carve_val((const void*)k_stage2_hybrid_p6_sm120<3, true, false, false, true>, carve_l1);
            set_carve_val((const void*)k_stage2_hybrid_p6_sm120<4, true, false, false, true>, carve_l1);
            set_carve_val((const void*)k_stage2_hybrid_p6_sm120<4, true, true,  false>, carve_l1);
            set_carve_val((const void*)k_stage2_hybrid_p6_sm120<3, true, true,  false>, carve_l1);
            set_carve_val((const void*)k_stage2_hybrid_p6_sm120<4, true, false, true>,  carve_l1);
            set_carve_val((const void*)k_stage2_hybrid_p6_sm120<3, true, false, true>,  carve_l1);
            set_carve_val((const void*)k_stage2_hybrid_p6_sm120<3, true, false, true, true>, carve_l1);
            set_carve_val((const void*)k_stage2_hybrid_p6_sm120<4, true, false, true, true>, carve_l1);
            set_carve_val((const void*)k_stage2_hybrid_p6_sm120<4, true, true,  true>,  carve_l1);
            set_carve_val((const void*)k_stage2_hybrid_p6_sm120<3, true, true,  true>,  carve_l1);
            set_carve_val((const void*)k_stage2_pair_single_k3_sm120<true, false>,      carve_l1);
        } else {
            set_carve_val((const void*)k_stage2_hybrid_p6_sm75<4, true, false>, carve_l1);
            set_carve_val((const void*)k_stage2_hybrid_p6_sm75<3, true, false>, carve_l1);
            set_carve_val((const void*)k_stage2_hybrid_p6_sm75<3, true, false, true>, carve_l1);
            set_carve_val((const void*)k_stage2_hybrid_p6_sm75<4, true, false, true>, carve_l1);
            set_carve_val((const void*)k_stage2_hybrid_p6_sm75<4, true, true>,  carve_l1);
            set_carve_val((const void*)k_stage2_hybrid_p6_sm75<3, true, true>,  carve_l1);
        }
        set_carve_val((const void*)k_stage2_hybrid_k4_warp<true, false>,  carve_l1);
        set_carve_val((const void*)k_stage2_hybrid_k4_warp<false, false>, carve_l1);
        set_carve_val((const void*)k_stage2_hybrid_k4_warp<true, true>,   carve_l1);
        set_carve_val((const void*)k_stage2_hybrid_k4_warp<false, true>,  carve_l1);
        set_carve_val((const void*)k_stage2_ie2_k3_warp<false>, carve_hi);
        set_carve_val((const void*)k_stage2_ie2_k3_warp<true>,  carve_hi);
        set_carve_val((const void*)k_stage1_combined_filter<1, 1, S1_FUSED_K11,    true>,  carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<1, 1, S1_FUSED_K11,    false>, carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<2, 2, S1_LUT_K2_K2,    true>,  carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<2, 2, S1_LUT_K2_K2,    false>, carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<3, 2, S1_IE2_K3,       true>,  carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<4, 1, S1_SPLIT_K4,     true>,  carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<4, 1, S1_SPLIT_K4,     false>, carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<4, 1, S1_FALLBACK_K4,  true>,  carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<4, 1, S1_FALLBACK_K4,  false>, carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<4, 2, S1_SPLIT_K4,     true>,  carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<4, 2, S1_SPLIT_K4,     false>, carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<4, 2, S1_FALLBACK_K4,  true>,  carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<4, 2, S1_FALLBACK_K4,  false>, carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<4, 4, S1_CROSS_L,      true>,  carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<2, 4, S1_HYBRID_K2_K4, true>,  carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<2, 3, S1_FUSED_LUT23,  true, false>, carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<2, 3, S1_FUSED_LUT23,  true, true>,  carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<2, 3, S1_LUT_K2_K3,    true>,  carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<3, 3, S1_HYBRID_K3_K3, true>,  carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<4, 3, S1_HYBRID_K4_K3, true>,  carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<4, 3, S1_HYBRID_K4_K3, false>, carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<3, 3, S1_IE3_M0_LUT3,  true>,  carve_l1);
        set_carve_val((const void*)k_stage1_combined_filter<4, 4, S1_CROSS_43,     true>,  carve_l1);
        set_carve_val((const void*)k_stage1_lut23_fused<false>, carve_hi);
        set_carve_val((const void*)k_stage1_lut23_fused<true>,  carve_l1);
        set_carve_val((const void*)k_stage2_ie3_m0_thread<false>, carve_l1);
        set_carve_val((const void*)k_stage2_ie3_m0_thread<true>,  carve_l1);
    }

    printf("[COMB] Engine v1.1.0 ready: N0=%u N1=%u | GPU=%s SMs=%d sm_%d%d L2=%.1f MB (pin=%.1f MB)\n",
           e->s[0].N, e->s[1].N, prop.name, e->sm_count, e->sm_major, e->sm_minor,
           e->l2_bytes / (1024.0 * 1024.0), e->l2_pin_cap / (1024.0 * 1024.0));
    fflush(stdout);
    return e;
}

CombinedEngine *comb_create(const char *dataset_path, int gpu_id) {
    FILE *f = fopen(dataset_path, "rb");
    if (!f) { perror(dataset_path); return nullptr; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return nullptr; }
    long sz = ftell(f);
    if (sz < 8 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return nullptr; }
    std::vector<uint8_t> buf((size_t)sz);
    if ((long)fread(buf.data(), 1, (size_t)sz, f) != sz) { fclose(f); return nullptr; }
    fclose(f);
    if (memcmp(buf.data(), "NMDS", 4) != 0) {
        fprintf(stderr, "[COMB] Invalid NMDS file: %s\n", dataset_path);
        return nullptr;
    }
    uint8_t ds_hash[32];
    blake3_hash(buf.data(), buf.size(), ds_hash);

    uint32_t nds = get_le32_h(buf.data() + 4);
    if (nds < 2) {
        fprintf(stderr, "[COMB] Expected >= 2 datasets in %s (got %u)\n", dataset_path, nds);
        return nullptr;
    }
    uint32_t n[2] = {0, 0};
    std::vector<uint8_t> vals[2], labs[2];
    size_t off = 8;
    for (uint32_t d = 0; d < 2; ++d) {
        if (off + 12u > buf.size()) {
            fprintf(stderr, "[COMB] Truncated NMDS header for slot %u\n", d);
            return nullptr;
        }
        uint32_t arch = get_le32_h(buf.data() + off + 4);
        n[d] = get_le32_h(buf.data() + off + 8);
        off += 12;
        if (arch != NEB2_KEP1) {
            fprintf(stderr, "[COMB] Slot %u arch=%u is not KEP1 (%d)\n", d, arch, NEB2_KEP1);
            return nullptr;
        }
        if (n[d] == 0 || n[d] > MAX_N_COMB || off + (size_t)n[d] * 785u > buf.size()) {
            fprintf(stderr, "[COMB] Invalid/truncated NMDS payload for slot %u (N=%u)\n", d, n[d]);
            return nullptr;
        }
        vals[d].resize((size_t)n[d] * 784u);
        labs[d].resize(n[d]);
        for (uint32_t i = 0; i < n[d]; ++i) {
            memcpy(vals[d].data() + (size_t)i * 784u, buf.data() + off + (size_t)i * 785u, 784u);
            labs[d][i] = buf[off + (size_t)i * 785u + 784u];
        }
        off += (size_t)n[d] * 785u;
    }
    CombinedEngine *eng = comb_init_common(gpu_id, n[0], vals[0].data(), labs[0].data(), n[1], vals[1].data(), labs[1].data());
    if (eng) {
        memcpy(eng->dataset_hash, ds_hash, 32);
        eng->has_dataset_hash = true;
    }
    return eng;
}

CombinedEngine *comb_create_from_memory(
    int gpu_id,
    uint32_t n0, const uint8_t *vals0, const uint8_t *labs0,
    uint32_t n1, const uint8_t *vals1, const uint8_t *labs1)
{
    return comb_init_common(gpu_id, n0, vals0, labs0, n1, vals1, labs1);
}

void comb_destroy(CombinedEngine *e) {
    if (!e) return;
    cudaSetDevice(e->gpu_id);
    if (e->stream)     cudaStreamSynchronize(e->stream);
    if (e->stream_s2)  cudaStreamSynchronize(e->stream_s2);
    if (e->stream_lut) cudaStreamSynchronize(e->stream_lut);
    free_slot_gpu(e->s[0]);
    free_slot_gpu(e->s[1]);
    for (int qi = 0; qi < 2; ++qi) {
        QueueSlot &qs = e->qslot[qi];
        cudaFree(qs.d_lut_q);
        cudaFree(qs.d_eval0_q3); cudaFree(qs.d_eval0_q4);
        cudaFree(qs.d_eval1_q3); cudaFree(qs.d_eval1_q4);
        cudaFree(qs.d_s1_qs); cudaFree(qs.d_q_cnts); cudaFree(qs.d_hits);
        if (qs.h_cnt_pinned) cudaFreeHost(qs.h_cnt_pinned);
    }
    cudaFree(e->d_hits);
    if (e->h_build_pinned) cudaFreeHost(e->h_build_pinned);
    if (e->h_hits_pinned)  cudaFreeHost(e->h_hits_pinned);
    if (e->h_abort_pinned) cudaFreeHost(e->h_abort_pinned);
    if (e->ev_s1_done[0]) cudaEventDestroy(e->ev_s1_done[0]);
    if (e->ev_s1_done[1]) cudaEventDestroy(e->ev_s1_done[1]);
    if (e->ev_hits_zero)  cudaEventDestroy(e->ev_hits_zero);
    if (e->ev_lut_done)   cudaEventDestroy(e->ev_lut_done);
    if (e->stream)     cudaStreamDestroy(e->stream);
    if (e->stream_s2)  cudaStreamDestroy(e->stream_s2);
    if (e->stream_lut) cudaStreamDestroy(e->stream_lut);
    delete e;
}

static void comb_pin_l2(CombinedEngine *e, cudaStream_t strm, void *ptr, size_t bytes) {
    // cudaStreamAttributeAccessPolicyWindow is supported on Ampere+ (sm >= 80); clean no-op on Turing sm_75!
    if (!e || e->sm_major < 8 || e->l2_pin_cap == 0 || e->l2_max_win == 0 || !ptr || bytes == 0 || !strm) return;
    if (e->l2_pinned && e->l2_pinned_stream == strm && e->l2_pinned_ptr == ptr && e->l2_pinned_bytes == bytes) return;
    const size_t cap_l2 = e->small_l2
        ? std::min<size_t>(e->l2_pin_cap, (e->l2_bytes > (size_t(1) << 20)) ? (e->l2_bytes - (size_t(1) << 20)) : e->l2_pin_cap)
        : e->l2_pin_cap;
    size_t pin = std::min(bytes, std::min(cap_l2, e->l2_max_win));
    cudaStreamAttrValue win{};
    win.accessPolicyWindow.base_ptr  = ptr;
    win.accessPolicyWindow.num_bytes = pin;
    win.accessPolicyWindow.hitRatio  = 1.0f;
    win.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    win.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
    if (cudaStreamSetAttribute(strm, cudaStreamAttributeAccessPolicyWindow, &win) == cudaSuccess) {
        e->l2_pinned = true;
        e->l2_pinned_stream = strm;
        e->l2_pinned_ptr = ptr;
        e->l2_pinned_bytes = bytes;
    } else {
        cudaGetLastError();
    }
}

double comb_build_slot_gpu(
    CombinedEngine *e,
    int slot,
    const uint8_t packed_weights[13000],
    const uint8_t weights_hash[32],
    bool need_pair,
    uint32_t *out_M)
{
    if (!e || (slot != 0 && slot != 1)) return -1.0;
    auto t0 = std::chrono::steady_clock::now();
    SlotGpu &sg = e->s[slot];

    // Check if already built on GPU (and d_pair built if requested)
    if (sg.valid && memcmp(sg.weights_hash, weights_hash, 32) == 0) {
        if (!need_pair || sg.has_pair || sg.M == 0 || sg.M > MAX_M_PAIR) {
            if (sg.M == 0) sg.has_pair = true;
            if (out_M) *out_M = sg.M;
            return 0.0;
        }
        // Only build missing d_pair on already-computed gradients!
        CK(cudaSetDevice(e->gpu_id));
        if (sg.d_pair_cap_M < sg.M) {
            if (sg.d_pair) { cudaFree(sg.d_pair); sg.d_pair = nullptr; sg.d_pair_cap_M = 0; }
            const bool vram_8g = (e->total_vram_bytes > 0 && e->total_vram_bytes <= (9ull << 30));
            uint32_t alloc_M = std::min(MAX_M_PAIR, vram_8g ? (sg.M + 128u) : std::max(sg.M + 256u, (slot == 1) ? 2560u : 6144u));
            size_t pairs = (size_t)alloc_M * (size_t)(alloc_M + 1u) / 2ull;
            if (cudaMalloc(&sg.d_pair, pairs * 32ull) != cudaSuccess) {
                cudaGetLastError();
                alloc_M = sg.M;
                pairs = (size_t)alloc_M * (size_t)(alloc_M + 1u) / 2ull;
                if (cudaMalloc(&sg.d_pair, pairs * 32ull) != cudaSuccess) {
                    cudaGetLastError();
                    sg.d_pair = nullptr; sg.d_pair_cap_M = 0;
                    if (out_M) *out_M = sg.M;
                    return 0.0;
                }
            }
            sg.d_pair_cap_M = alloc_M;
        }
        dim3 bgrid((sg.M + 7u) / 8u, sg.M);
        k_build_d_pair_slot<<<bgrid, 256, 0, e->stream>>>(
            sg.M, sg.d_single, sg.d_d5m, sg.d_l5d, sg.d_l5in_p8, sg.d_cl6m, sg.d_cl6g, sg.d_pair);
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(e->stream));
        sg.has_pair = true;
        if (out_M) *out_M = sg.M;
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    neb2_model mod;
    memset(&mod, 0, sizeof(mod));
    mod.arch = NEB2_KEP1;
    for (int j = 0; j < 13000; ++j) {
        uint8_t b = packed_weights[j];
        mod.w[2 * j]     = (int8_t)(((b & 15) ^ 8) - 8);
        mod.w[2 * j + 1] = (int8_t)((((b >> 4) & 15) ^ 8) - 8);
    }
    uint8_t wh[32], rh[32];
    neb2_model_hashes(&mod, wh, rh);
    if (memcmp(wh, weights_hash, 32) != 0) {
        fprintf(stderr, "[COMB] ERROR: Slot %d weights_hash mismatch!\n", slot);
        return -1.0;
    }

    CK(cudaSetDevice(e->gpu_id));
    CK(cudaMemcpyAsync(sg.d_model_w, mod.w, 26000, cudaMemcpyHostToDevice, e->stream));
    CK(cudaMemsetAsync(sg.d_active_cnt, 0, sizeof(uint32_t), e->stream));
    CK(cudaMemsetAsync(sg.d_slot_stats, 0, 2u * sizeof(uint32_t), e->stream));
    CK(cudaMemsetAsync(sg.d_act_bits, 0, (size_t)sg.act_words * 4u, e->stream));
    CK(cudaMemsetAsync(sg.d_act_bytes, 0, (size_t)sg.N, e->stream));
    CK(cudaMemsetAsync(sg.d_aid, 0xFF, (size_t)sg.N * sizeof(uint16_t), e->stream));

    k_sample_grad_kep1_slot<<<sg.N, 256, 0, e->stream>>>(
        sg.N, MAX_M_COMB, sg.d_vals, sg.d_labs, sg.d_model_w,
        sg.d_active_cnt, sg.d_act_bits, sg.d_act_bytes, sg.d_aid, sg.d_b_single,
        sg.d_b_d5m, sg.d_b_cl6_meta, sg.d_b_l5d, sg.d_b_l5in_p4, sg.d_b_l5in_p8,
        sg.d_b_cl6m, sg.d_b_cl6g_i8, sg.d_cl6g, sg.d_slot_stats, sg.d_b_cl6_wmeta);
    CK(cudaGetLastError());

    CK(cudaMemcpyAsync(e->h_build_pinned, sg.d_active_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream));
    CK(cudaMemcpyAsync(e->h_build_pinned + 1, sg.d_slot_stats, 2u * sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream));
    CK(cudaStreamSynchronize(e->stream));
    const uint32_t M = e->h_build_pinned[0];
    if (M > MAX_M_COMB) {
        fprintf(stderr, "[COMB] ERROR: Slot %d M=%u exceeds MAX_M_COMB=%u\n", slot, M, MAX_M_COMB);
        return -2.0;
    }
    const uint32_t total_l4_rows = e->h_build_pinned[1];
    sg.avg_d5m  = (M > 0u) ? ((double)total_l4_rows / (double)M) : 0.0;
    sg.ovf_frac = (M > 0u) ? ((double)e->h_build_pinned[2] / (double)M) : 0.0;

    // Tightly pack ONLY live M rows + singleton L4 delta table into d_hot_arena:
    // - !small_l2: d_single..d_cl6g_i8 (~13.1-14.7 MiB) pinned in L2; d_cl6m LAST!
    // -  small_l2: d_single..d_l5in_p8 (~3.7-4.5 MiB) pinned in L2; d_cl6g_i8 & d_cl6m LAST!
    if (M > 0) {
        auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
        const size_t sz_single  = (size_t)M * 8u * sizeof(uint32_t);
        const size_t sz_d5m     = (size_t)M * sizeof(uint32_t);
        const size_t sz_cl6meta = (size_t)M * sizeof(uint32_t);
        const size_t sz_l5d     = (size_t)M * 32u * sizeof(int8_t);
        const size_t sz_l4off   = (size_t)(M + 1u) * sizeof(uint32_t);
        const size_t sz_l4row   = (size_t)total_l4_rows * 8u * sizeof(uint32_t);
        const size_t sz_meta4   = (size_t)M * sizeof(uint4);
        const size_t sz_l5in    = (size_t)M * (e->small_l2 ? 96u : 192u) * sizeof(uint32_t);
        const size_t sz_cl6i8   = (size_t)M * CL6_STRIDE * sizeof(int8_t);
        const size_t sz_cl6m    = (size_t)M * 45u * sizeof(uint32_t);
        size_t off = 0;
        const size_t off_single  = off; off += align256(sz_single);
        const size_t off_d5m     = off; off += align256(sz_d5m);
        const size_t off_cl6meta = off; off += align256(sz_cl6meta);
        const size_t off_l5d     = off; off += align256(sz_l5d);
        const size_t off_l4off   = off; off += align256(sz_l4off);
        const size_t off_meta4   = off; off += align256(sz_meta4);
        const size_t off_l4row   = off; off += align256(sz_l4row);
        const size_t off_l5in    = off; off += align256(sz_l5in);
        const size_t off_cl6i8   = off; off += align256(sz_cl6i8);
        const size_t off_cl6m    = off; off += align256(sz_cl6m);
        sg.hot_total_bytes = off;
        sg.hot_pin_bytes   = e->small_l2 ? off_cl6i8 : off_cl6m;
        sg.d_single     = reinterpret_cast<uint32_t*>(sg.d_hot_arena + off_single);
        sg.d_d5m        = reinterpret_cast<uint32_t*>(sg.d_hot_arena + off_d5m);
        sg.d_cl6_meta   = reinterpret_cast<uint32_t*>(sg.d_hot_arena + off_cl6meta);
        sg.d_l5d        = reinterpret_cast<int8_t*>  (sg.d_hot_arena + off_l5d);
        sg.d_l4_row_off = reinterpret_cast<uint32_t*>(sg.d_hot_arena + off_l4off);
        sg.d_meta4      = reinterpret_cast<uint4*>   (sg.d_hot_arena + off_meta4);
        sg.d_l4_row     = reinterpret_cast<uint32_t*>(sg.d_hot_arena + off_l4row);
        sg.d_cl6g_i8    = reinterpret_cast<int8_t*>  (sg.d_hot_arena + off_cl6i8);
        sg.d_cl6m       = reinterpret_cast<uint32_t*>(sg.d_hot_arena + off_cl6m);
        CK(cudaMemcpyAsync(sg.d_single,   sg.d_b_single,   sz_single,  cudaMemcpyDeviceToDevice, e->stream));
        CK(cudaMemcpyAsync(sg.d_d5m,      sg.d_b_d5m,      sz_d5m,     cudaMemcpyDeviceToDevice, e->stream));
        CK(cudaMemcpyAsync(sg.d_cl6_meta, sg.d_b_cl6_meta, sz_cl6meta, cudaMemcpyDeviceToDevice, e->stream));
        CK(cudaMemcpyAsync(sg.d_l5d,      sg.d_b_l5d,      sz_l5d,     cudaMemcpyDeviceToDevice, e->stream));
        k_scan_l4_off<<<1, 256, 0, e->stream>>>(M, sg.d_d5m, sg.d_l4_row_off);
        k_pack_meta4<<<(M + 255u) / 256u, 256, 0, e->stream>>>(M, sg.d_d5m, sg.d_cl6_meta, sg.d_l4_row_off, sg.d_b_cl6_wmeta, sg.d_meta4);
        k_build_l4_rows<<<M, 256, 0, e->stream>>>(sg.d_d5m, sg.d_l5d, sg.d_b_l5in_p4, sg.d_l4_row_off, sg.d_l4_row);
        CK(cudaGetLastError());
        if (e->small_l2) {
            sg.d_l5in_p8 = reinterpret_cast<uint32_t*>(sg.d_hot_arena + off_l5in);
            sg.d_l5in_p4 = sg.d_extra_l5in;
            CK(cudaMemcpyAsync(sg.d_l5in_p8, sg.d_b_l5in_p8, sz_l5in, cudaMemcpyDeviceToDevice, e->stream));
        } else {
            sg.d_l5in_p4 = reinterpret_cast<uint32_t*>(sg.d_hot_arena + off_l5in);
            sg.d_l5in_p8 = sg.d_extra_l5in;
            CK(cudaMemcpyAsync(sg.d_l5in_p4, sg.d_b_l5in_p4, sz_l5in, cudaMemcpyDeviceToDevice, e->stream));
        }
        CK(cudaMemcpyAsync(sg.d_cl6g_i8,  sg.d_b_cl6g_i8,  sz_cl6i8,   cudaMemcpyDeviceToDevice, e->stream));
        CK(cudaMemcpyAsync(sg.d_cl6m,     sg.d_b_cl6m,     sz_cl6m,    cudaMemcpyDeviceToDevice, e->stream));
        if (!need_pair || M > MAX_M_PAIR) CK(cudaStreamSynchronize(e->stream));
    } else {
        sg.hot_total_bytes = 0;
        sg.hot_pin_bytes   = 0;
    }
    e->l2_pinned_ptr = nullptr;
    e->l2_pinned_bytes = 0;

    bool built_pair = (M == 0);
    if (need_pair && M > 0 && M <= MAX_M_PAIR) {
        bool alloc_ok = (sg.d_pair_cap_M >= M);
        if (!alloc_ok) {
            if (sg.d_pair) { cudaFree(sg.d_pair); sg.d_pair = nullptr; sg.d_pair_cap_M = 0; }
            const bool vram_8g = (e->total_vram_bytes > 0 && e->total_vram_bytes <= (9ull << 30));
            uint32_t alloc_M = std::min(MAX_M_PAIR, vram_8g ? (M + 128u) : std::max(M + 256u, (slot == 1) ? 2560u : 6144u));
            size_t pairs = (size_t)alloc_M * (size_t)(alloc_M + 1u) / 2ull;
            if (cudaMalloc(&sg.d_pair, pairs * 32ull) == cudaSuccess) {
                sg.d_pair_cap_M = alloc_M;
                alloc_ok = true;
            } else {
                cudaGetLastError();
                alloc_M = M;
                pairs = (size_t)alloc_M * (size_t)(alloc_M + 1u) / 2ull;
                if (cudaMalloc(&sg.d_pair, pairs * 32ull) == cudaSuccess) {
                    sg.d_pair_cap_M = alloc_M;
                    alloc_ok = true;
                } else {
                    cudaGetLastError();
                    sg.d_pair = nullptr; sg.d_pair_cap_M = 0;
                }
            }
        }
        if (alloc_ok) {
            dim3 bgrid((M + 7u) / 8u, M);
            k_build_d_pair_slot<<<bgrid, 256, 0, e->stream>>>(
                M, sg.d_single, sg.d_d5m, sg.d_l5d, sg.d_l5in_p8, sg.d_cl6m, sg.d_cl6g, sg.d_pair);
            CK(cudaGetLastError());
            CK(cudaStreamSynchronize(e->stream));
            built_pair = true;
        }
    }

    // Phase 14B: Empirical Slot-0 m_ov / singleton PMF (8192 xorshift32 tuples over d_d5m)
    memset(sg.mov3_pmf, 0, sizeof(sg.mov3_pmf));
    memset(sg.mov4_pmf, 0, sizeof(sg.mov4_pmf));
    sg.has_mov_pmf = false;
    if (slot == 0 && M > 0u) {
        std::vector<uint32_t> h_d5m(M);
        CK(cudaMemcpy(h_d5m.data(), sg.d_d5m, (size_t)M * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        uint32_t rng = 0x9E3779B9u ^ M ^ (uint32_t)wh[0];
        if (rng == 0u) rng = 0x12345678u;
        auto xs = [&]() -> uint32_t {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            return rng;
        };
        uint64_t sum_s3 = 0, sum_s4 = 0;
        constexpr uint32_t NSAMP = 8192u;
        for (uint32_t s = 0; s < NSAMP; ++s) {
            const uint32_t d0 = h_d5m[xs() % M];
            const uint32_t d1 = h_d5m[xs() % M];
            const uint32_t d2 = h_d5m[xs() % M];
            const uint32_t d3 = h_d5m[xs() % M];
            const uint32_t ov3 = (d0 & d1) | (d0 & d2) | (d1 & d2);
            const uint32_t s3  = (d0 ^ d1 ^ d2) & ~ov3;
            sg.mov3_pmf[comb_popc32(ov3)] += 1.0 / (double)NSAMP;
            sum_s3 += (uint64_t)comb_popc32(s3);

            const uint32_t p0 = d0 ^ d1, a0 = d0 & d1;
            const uint32_t p1 = d2 ^ d3, a1 = d2 & d3;
            const uint32_t ov4 = a0 | a1 | (p0 & p1);
            const uint32_t s4  = (p0 ^ p1) & ~ov4;
            sg.mov4_pmf[comb_popc32(ov4)] += 1.0 / (double)NSAMP;
            sum_s4 += (uint64_t)comb_popc32(s4);
        }
        sg.avg_sing3 = (double)sum_s3 / (double)NSAMP;
        sg.avg_sing4 = (double)sum_s4 / (double)NSAMP;
        sg.has_mov_pmf = true;
    }

    {
        std::lock_guard<std::mutex> lk(e->snap_mu);
        memcpy(sg.weights_hash, weights_hash, 32);
        sg.model = mod;
        sg.M = M;
        sg.has_pair = built_pair;
        sg.has_triple = false;
        sg.R1_triple = 0u;
        sg.valid = true;

        bool found = false;
        for (const auto &ent : sg.model_hist) {
            if (memcmp(ent.wh.data(), weights_hash, 32) == 0) { found = true; break; }
        }
        if (!found) {
            SlotGpu::ModelHistEntry ent;
            memcpy(ent.wh.data(), weights_hash, 32);
            ent.model = mod;
            sg.model_hist.push_front(ent);
            if (sg.model_hist.size() > 8) sg.model_hist.pop_back();
        }
    }

    if (out_M) *out_M = M;
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool comb_has_slot_model(const CombinedEngine *e, int slot, const uint8_t weights_hash[32]) {
    if (!e || (slot != 0 && slot != 1)) return false;
    return e->s[slot].valid && memcmp(e->s[slot].weights_hash, weights_hash, 32) == 0;
}

bool comb_dataset_hash(const CombinedEngine *e, uint8_t out_hash[32]) {
    if (!e || !e->has_dataset_hash || !out_hash) return false;
    memcpy(out_hash, e->dataset_hash, 32);
    return true;
}

uint32_t comb_slot_N(const CombinedEngine *e, int slot) {
    return (e && (slot == 0 || slot == 1)) ? e->s[slot].N : 0u;
}
uint32_t comb_slot_M(const CombinedEngine *e, int slot) {
    return (e && (slot == 0 || slot == 1)) ? e->s[slot].M : 0u;
}

// Binomial CDF P(X <= k) for X ~ Binomial(16, p)
static double binom_cdf16(double p, int k) {
    double q = 1.0 - p;
    static const double C[17] = {1,16,120,560,1820,4368,8008,11440,12870,11440,8008,4368,1820,560,120,16,1};
    double s = 0.0;
    for (int i = 0; i <= k && i <= 16; ++i) s += C[i] * pow(p, i) * pow(q, 16 - i);
    return s;
}

void comb_set_ie2_m3_max(CombinedEngine *e, int m3_max) {
    if (!e) return;
    e->user_m3_max = (m3_max < 0) ? -1 : std::min(32, m3_max);
}

int comb_resolve_ie2_m3_max(const CombinedEngine *e) {
    if (!e) return 5;
    if (e->user_m3_max >= 0) return std::min(32, e->user_m3_max);
    if (!e->s[0].valid || e->s[0].N == 0) return 5;
    const double p0 = (double)e->s[0].M / (double)e->s[0].N;
    const bool small_l2 = (e->sm_major < 8) || (e->l2_bytes < 16ull * 1024ull * 1024ull);
    // Clore 2080 Ti sm_75 silicon (#105) proved m=all (34.82) > m=2 (31.80) by +9.5% on mainnet p0>=0.36
    if (small_l2) {
        return (p0 >= 0.36) ? 32 : ((p0 >= 0.31) ? 5 : 2);
    }
    // On Blackwell/Ada/Ampere (32-48 MB L2), tighten m3_max as p0 drops:
    if (p0 >= 0.43)  return 7;
    if (p0 >= 0.375) return 5;
    if (p0 >= 0.325) return 2;
    return 0;
}

// Empirical fraction of k0==3 triples with popc(m_all3) <= m3_max (mainnet Slot-0 CDF from #52)
static double ie2_m3_keep_frac(int m3_max) {
    if (m3_max <= 0) return 0.115;
    if (m3_max == 1) return 0.379;
    if (m3_max == 2) return 0.652;
    if (m3_max == 3) return 0.832;
    if (m3_max == 4) return 0.927;
    if (m3_max == 5) return 0.972;
    if (m3_max <= 7) return 0.992;
    return 1.0;
}

static uint32_t comb_calc_triple_R1(const CombinedEngine *e, uint32_t M1) {
    if (!e || M1 < 3u || M1 > MAX_M_PAIR) return 0u;
    if (e->s[1].has_triple && e->s[1].M == M1) return e->s[1].R1_triple;
    if (const char *env_r = std::getenv("NEB_TRIPLE_R1")) {
        int vr = std::atoi(env_r);
        if (vr >= 3) return std::min<uint32_t>((uint32_t)vr, M1);
        return 0u;
    }
    CK(cudaSetDevice(e->gpu_id));
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return 0u;
    }
    const size_t cur_triple_b = e->s[1].d_triple_cap_entries * 32ull;
    const size_t eff_free = free_b + cur_triple_b;
    const bool vram_8g = (total_b <= (9ull << 30)) || (e->total_vram_bytes > 0 && e->total_vram_bytes <= (9ull << 30));
    size_t reserve = vram_8g ? (256ull << 20) : std::max<size_t>(768ull << 20, total_b / 10ull);
    if (!e->s[0].has_pair && e->s[0].M > 0u && e->s[0].M <= MAX_M_PAIR) {
        const uint32_t am0 = std::min(MAX_M_PAIR, vram_8g ? (e->s[0].M + 128u) : std::max(e->s[0].M + 256u, 6144u));
        reserve += ((size_t)am0 * (size_t)(am0 + 1u) / 2ull) * 32ull;
    }
    if (!e->s[1].has_pair && e->s[1].M > 0u && e->s[1].M <= MAX_M_PAIR) {
        const uint32_t am1 = std::min(MAX_M_PAIR, vram_8g ? (e->s[1].M + 128u) : std::max(e->s[1].M + 256u, 2560u));
        reserve += ((size_t)am1 * (size_t)(am1 + 1u) / 2ull) * 32ull;
    }
    size_t avail = (eff_free > reserve) ? (eff_free - reserve) : 0ull;
    if (const char *env_mb = std::getenv("NEB_TRIPLE_VRAM_MB")) {
        long mb = std::atol(env_mb);
        if (mb > 0) avail = std::min(avail, (size_t)mb << 20);
    }
    uint32_t lo = 0u, hi = std::min(M1, 2048u), best = 0u;
    while (lo <= hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        const size_t bytes = comb_triple_entries(mid) * 32ull;
        if (bytes <= avail) { best = mid; lo = mid + 1u; }
        else { if (mid == 0u) break; hi = mid - 1u; }
    }
    return (best >= 3u) ? best : 0u;
}

static void comb_fill_fallback_pmf(double p_ov, int k, double pmf_out[33]) {
    const double q = 1.0 - p_ov;
    double c = 1.0;
    for (int u = 0; u <= 32; ++u) {
        pmf_out[u] = c * pow(p_ov, (double)u) * pow(q, (double)(32 - u));
        c = c * (double)(32 - u) / (double)(u + 1);
    }
    (void)k;
}

struct OvKnapsackResult {
    int m3_ov;
    int m4_ov;
    double eff;
};

static OvKnapsackResult comb_knapsack_best(
    const CombinedEngine *e, bool with_k4,
    double base_p, double base_t, double p_q3_raw, double p_q4_raw)
{
    const SlotGpu &s0 = e->s[0];
    const bool small_l2 = e->small_l2;
    const double scale_s2 = small_l2 ? 125000.0 : 450000.0;
    const double w_ov = small_l2 ? 150.0 : 58.0;
    const double ovp = std::min(1.0, std::max(0.0, s0.ovf_frac));
    const double ov3_pen = 180.0 * (1.0 - pow(1.0 - ovp, 3.0));
    const double ov4_pen = 180.0 * (1.0 - pow(1.0 - ovp, 4.0));

    double pmf3[33], pmf4[33];
    double sing3 = 8.5, sing4 = 7.75;
    if (s0.has_mov_pmf) {
        memcpy(pmf3, s0.mov3_pmf, sizeof(pmf3));
        memcpy(pmf4, s0.mov4_pmf, sizeof(pmf4));
        sing3 = s0.avg_sing3;
        sing4 = s0.avg_sing4;
    } else {
        const double d5p = std::min(1.0, std::max(0.0, s0.avg_d5m / 32.0));
        const double p_ov3 = d5p * d5p * (3.0 - 2.0 * d5p);
        const double p_ov4 = 1.0 - pow(1.0 - d5p, 4.0) - 4.0 * d5p * pow(1.0 - d5p, 3.0);
        comb_fill_fallback_pmf(p_ov3, 3, pmf3);
        comb_fill_fallback_pmf(p_ov4, 4, pmf4);
        sing3 = 32.0 * 3.0 * d5p * (1.0 - d5p) * (1.0 - d5p);
        sing4 = 32.0 * 4.0 * d5p * pow(1.0 - d5p, 3.0);
    }

    double pref_f3[33], pref_dt3[33], pref_f4[33], pref_dt4[33];
    double cf3 = 0.0, cdt3 = 0.0, cf4 = 0.0, cdt4 = 0.0;
    for (int u = 0; u <= 32; ++u) {
        const double cyc3 = std::max(360.0, 240.0 + 15.0 * sing3 + w_ov * (double)u + ov3_pen);
        const double cyc4 = std::max(360.0, 260.0 + 15.0 * sing4 + w_ov * (double)u + ov4_pen);
        cf3  += pmf3[u];
        cdt3 += pmf3[u] * cyc3 / scale_s2;
        cf4  += pmf4[u];
        cdt4 += pmf4[u] * cyc4 / scale_s2;
        pref_f3[u] = cf3;   pref_dt3[u] = cdt3;
        pref_f4[u] = cf4;   pref_dt4[u] = cdt4;
    }

    const int t3_lo = (e->user_m3_ov_max >= 0) ? std::min(32, e->user_m3_ov_max) : 0;
    const int t3_hi = (e->user_m3_ov_max >= 0) ? t3_lo : 32;
    const int t4_lo = with_k4 ? ((e->user_m4_ov_max >= 0) ? std::min(32, e->user_m4_ov_max) : 0) : 32;
    const int t4_hi = with_k4 ? ((e->user_m4_ov_max >= 0) ? t4_lo : 32) : 32;

    OvKnapsackResult res{ t3_hi, t4_hi, -1.0 };
    for (int t3 = t3_lo; t3 <= t3_hi; ++t3) {
        const double p3 = p_q3_raw * pref_f3[t3];
        const double dt3 = p_q3_raw * pref_dt3[t3];
        if (!with_k4) {
            const double eff = (base_p + p3) / std::max(1e-12, base_t + dt3);
            if (eff > res.eff) { res.eff = eff; res.m3_ov = t3; res.m4_ov = 32; }
        } else {
            for (int t4 = t4_lo; t4 <= t4_hi; ++t4) {
                const double p4 = p_q4_raw * pref_f4[t4];
                const double dt4 = p_q4_raw * pref_dt4[t4];
                const double eff = (base_p + p3 + p4) / std::max(1e-12, base_t + dt3 + dt4);
                if (eff > res.eff) { res.eff = eff; res.m3_ov = t3; res.m4_ov = t4; }
            }
        }
    }
    const double eff_hi = (base_p + p_q3_raw * pref_f3[t3_hi] + (with_k4 ? p_q4_raw * pref_f4[t4_hi] : 0.0))
                        / std::max(1e-12, base_t + p_q3_raw * pref_dt3[t3_hi] + (with_k4 ? p_q4_raw * pref_dt4[t4_hi] : 0.0));
    if (e->user_m3_ov_max < 0 && e->user_m4_ov_max < 0 && res.eff <= eff_hi * 1.015) {
        res.m3_ov = 32;
        res.m4_ov = 32;
        res.eff = eff_hi;
    } else {
        if (e->user_m3_ov_max < 0 && pref_f3[res.m3_ov] >= 0.96) res.m3_ov = 32;
        if (with_k4 && e->user_m4_ov_max < 0 && pref_f4[res.m4_ov] >= 0.96) res.m4_ov = 32;
    }
    return res;
}

void comb_set_hybrid_ov_limits(CombinedEngine *e, int m3_ov_max, int m4_ov_max) {
    if (!e) return;
    e->user_m3_ov_max = (m3_ov_max < 0) ? -1 : std::min(32, m3_ov_max);
    e->user_m4_ov_max = (m4_ov_max < 0) ? -1 : std::min(32, m4_ov_max);
}

void comb_resolve_hybrid_ov_limits(const CombinedEngine *e, CombinedStrategy st, int *out_m3_ov_max, int *out_m4_ov_max) {
    if (out_m3_ov_max) *out_m3_ov_max = 32;
    if (out_m4_ov_max) *out_m4_ov_max = 32;
    if (!e || (st != COMB_HYBRID_K3_K3 && st != COMB_HYBRID_K4_K3 && st != COMB_CROSS_43)) return;
    if (!e->s[0].valid || !e->s[1].valid || e->s[0].N == 0 || e->s[1].N == 0) {
        if (out_m3_ov_max && e->user_m3_ov_max >= 0) *out_m3_ov_max = std::min(32, e->user_m3_ov_max);
        if (out_m4_ov_max && e->user_m4_ov_max >= 0) *out_m4_ov_max = std::min(32, e->user_m4_ov_max);
        return;
    }
    const bool with_k4 = (st == COMB_HYBRID_K4_K3 || st == COMB_CROSS_43);
    const double p0 = (double)e->s[0].M / (double)e->s[0].N;
    const double p1 = (double)e->s[1].M / (double)e->s[1].N;
    const double pk0_2 = binom_cdf16(p0, 2), pk0_3 = binom_cdf16(p0, 3), pk0_4 = binom_cdf16(p0, 4);
    const double pk1_2 = binom_cdf16(p1, 2), pk1_3 = binom_cdf16(p1, 3), pk1_4 = binom_cdf16(p1, 4);
    const uint32_t r1_t = (e->s[0].M <= MAX_M_PAIR && e->s[1].M <= MAX_M_PAIR)
        ? comb_calc_triple_R1(e, e->s[1].M) : 0u;
    const double cov1_t3 = (r1_t >= 3u)
        ? (pk1_2 + (pk1_3 - pk1_2) * pow((double)r1_t / (double)e->s[1].M, 3.0))
        : pk1_2;

    const bool small_l2 = e->small_l2;
    const double s1_base = small_l2 ? 7300.0 : 15100.0;
    const double lut2_mhs = small_l2 ? 1600.0 : 4200.0;
    const double lut3_mhs = small_l2 ? 1200.0 : 3200.0;
    const double drain_rate = small_l2 ? 1200.0 : 3600.0;
    const double p22 = pk0_2 * pk1_2;
    const double p_lut3 = std::max(0.0, pk0_2 * (cov1_t3 - pk1_2));
    double base_p = pk0_2 * cov1_t3;
    const double p_drain = with_k4 ? pk0_4 : pk0_3;
    double base_t = (1.0 / (s1_base * ((st == COMB_CROSS_43) ? 0.97 : (with_k4 ? 0.98 : 0.99))))
                  + (p22 / lut2_mhs) + (p_lut3 / lut3_mhs) + (p_drain / drain_rate);
    if (st == COMB_CROSS_43) {
        auto eval_slot1_mhs = [&](int k) -> double {
            const SlotGpu &sg = e->s[1];
            const double d5p = std::min(1.0, std::max(0.0, sg.avg_d5m / 32.0));
            const double ovp = std::min(1.0, std::max(0.0, sg.ovf_frac));
            const double s_k = 32.0 * (double)k * d5p * pow(1.0 - d5p, (double)(k - 1));
            const double u_k = 32.0 * (1.0 - pow(1.0 - d5p, (double)k)) - s_k;
            const double ovk = 1.0 - pow(1.0 - ovp, (double)k);
            const double scale = small_l2 ? 162000.0 : 450000.0;
            const double base_cl6 = (k == 3) ? 240.0 : 260.0;
            return scale / std::max(360.0, base_cl6 + 15.0 * s_k + 71.5 * u_k + 180.0 * ovk);
        };
        const double p_q1_3_unc = std::max(0.0, pk0_2 * std::max(0.0, pk1_3 - cov1_t3));
        const double p_q1_4     = std::max(0.0, pk0_2 * std::max(0.0, pk1_4 - pk1_3));
        base_p += p_q1_3_unc + p_q1_4;
        base_t += (p_q1_3_unc / eval_slot1_mhs(3)) + (p_q1_4 / eval_slot1_mhs(4));
    }
    const double p_q3_raw = std::max(0.0, (pk0_3 - pk0_2) * cov1_t3);
    const double p_q4_raw = std::max(0.0, (pk0_4 - pk0_3) * cov1_t3);
    const OvKnapsackResult kr = comb_knapsack_best(e, with_k4, base_p, base_t, p_q3_raw, p_q4_raw);
    if (out_m3_ov_max) *out_m3_ov_max = kr.m3_ov;
    if (out_m4_ov_max) *out_m4_ov_max = with_k4 ? kr.m4_ov : 32;
}

CombinedStrategy comb_resolve_strategy(CombinedEngine *e, CombinedStrategy requested) {
    if (requested != COMB_AUTO || !e || !e->s[0].valid || !e->s[1].valid) return requested;
    const double p0 = (double)e->s[0].M / (double)e->s[0].N;
    const double p1 = (double)e->s[1].M / (double)e->s[1].N;
    const double pk0_1 = binom_cdf16(p0, 1), pk1_1 = binom_cdf16(p1, 1);
    const double pk0_2 = binom_cdf16(p0, 2), pk1_2 = binom_cdf16(p1, 2);
    const double pk0_3 = binom_cdf16(p0, 3), pk1_3 = binom_cdf16(p1, 3);
    const double pk0_4 = binom_cdf16(p0, 4), pk1_4 = binom_cdf16(p1, 4);

    // If M1 > 8191 (exceeds 13-bit packing in CandJob), safely use Honest Optimized
    if (e->s[1].M > 8191u) return COMB_HONEST;

    const bool can_p0 = (e->s[0].M <= MAX_M_PAIR);
    const bool can_p1 = (e->s[1].M <= MAX_M_PAIR);
    const bool small_l2 = e->small_l2;

    // P14 Marginal Value Theorem calibrated to real-silicon + per-slot avg_d5m & ovf_frac:
    const double s1_base    = small_l2 ? 7300.0 : 15100.0;
    const double lut2_mhs   = small_l2 ? 1600.0 : 4200.0;
    const double lut3_mhs   = small_l2 ? 1200.0 : 3200.0;
    const double drain_rate = small_l2 ? 1200.0 : 3600.0;

    auto eval_slot_mhs = [&](int slot, int k) -> double {
        const SlotGpu &sg = e->s[slot];
        const double d5p = std::min(1.0, std::max(0.0, sg.avg_d5m / 32.0));
        const double ovp = std::min(1.0, std::max(0.0, sg.ovf_frac));
        // Exact singleton vs >=2-overlap L4 row counts under independent uniform active masks
        const double s_k = 32.0 * (double)k * d5p * pow(1.0 - d5p, (double)(k - 1));
        const double u_k = 32.0 * (1.0 - pow(1.0 - d5p, (double)k)) - s_k;
        const double ovk = 1.0 - pow(1.0 - ovp, (double)k);
        const double scale = small_l2 ? 162000.0 : 450000.0;
        const double base_cl6 = (k == 3) ? 240.0 : 260.0;
        const double cyc = base_cl6 + 15.0 * s_k + 71.5 * u_k + 180.0 * ovk;
        return scale / std::max(360.0, cyc);
    };
    const double r_q3   = eval_slot_mhs(0, 3);
    const double r_q4   = eval_slot_mhs(0, 4);
    const double r_q1_3 = eval_slot_mhs(1, 3);
    const double r_q1_4 = eval_slot_mhs(1, 4);

    const double p11 = pk0_1 * pk1_1;
    const double p22 = pk0_2 * pk1_2;

    double best_eff = (small_l2 ? 4.61 : 17.84) * std::min(3.0, 0.59 / std::max(0.15, p0 + p1));
    CombinedStrategy best = COMB_HONEST;

    // 1) Pure L2 Single LUT (k0<=1, k1<=1): zero D_PAIR build, fused BLAKE3
    double eff_lut11 = p11 / ((1.0 / (s1_base * 1.03)) + (p11 / (lut2_mhs * 1.6)));
    if (eff_lut11 > best_eff) { best_eff = eff_lut11; best = COMB_LUT_K1_K1; }

    // 2) Pure Dual-Pair LUT (k0<=2, k1<=2)
    if (can_p0 && can_p1) {
        double eff_lut22 = p22 / ((1.0 / s1_base) + (p22 / lut2_mhs));
        if (eff_lut22 > best_eff) { best_eff = eff_lut22; best = COMB_LUT_K2_K2; }
    }

    // 3) Hybrid K4_K1 (zero D_PAIR1 build)
    {
        double eff_h41 = 0.0;
        if (can_p0) {
            double p_lut = pk0_2 * pk1_1;
            double p_q3  = std::max(0.0, (pk0_3 - pk0_2) * pk1_1);
            double p_q4  = std::max(0.0, (pk0_4 - pk0_3) * pk1_1);
            double p_tot = pk0_4 * pk1_1;
            eff_h41 = p_tot / ((1.0 / (s1_base * 0.96)) + (p_lut / lut2_mhs) + (p_q3 / r_q3) + (p_q4 / r_q4) + (pk0_4 / drain_rate));
        } else {
            double p_lut = p11;
            double p_ev  = std::max(0.0, pk0_4 * pk1_1 - p_lut);
            eff_h41 = (pk0_4 * pk1_1) / ((1.0 / (s1_base * 0.92)) + (p_lut / lut2_mhs) + (p_ev / (r_q4 * 0.65)) + (pk0_4 / drain_rate));
        }
        if (eff_h41 > best_eff) { best_eff = eff_h41; best = COMB_HYBRID_K4_K1; }
    }

    // 4) Order-2 IE K3_K2 (D_PAIR0 + D_PAIR1 + Compacted-CL6 IE2 + m3_max)
    if (can_p0 && can_p1) {
        const int m3_max = comb_resolve_ie2_m3_max(e);
        const double keep_k3 = ie2_m3_keep_frac(m3_max);
        const double p_ev = std::max(0.0, (pk0_3 - pk0_2) * keep_k3 * pk1_2);
        const double ie2_mhs = small_l2
            ? ((m3_max == 0) ? 115.0 : (m3_max <= 2 ? 100.0 : 92.0))
            : ((m3_max == 0) ? 340.0 : (m3_max <= 2 ? 250.0 : 230.0));
        double eff_ie2 = (p22 + p_ev) / ((1.0 / (s1_base * 0.98)) + (p22 / lut2_mhs) + (p_ev / ie2_mhs));
        if (eff_ie2 > best_eff) { best_eff = eff_ie2; best = COMB_HYBRID_K3_K2; }
    }

    // 5) Hybrid K4_K2 (q3 + q4)
    if (can_p1) {
        double eff_h42 = 0.0;
        if (can_p0) {
            double p_q3 = std::max(0.0, (pk0_3 - pk0_2) * pk1_2);
            double p_q4 = std::max(0.0, (pk0_4 - pk0_3) * pk1_2);
            double p_tot = pk0_4 * pk1_2;
            eff_h42 = p_tot / ((1.0 / (s1_base * 0.96)) + (p22 / lut2_mhs) + (p_q3 / r_q3) + (p_q4 / r_q4) + (pk0_4 / drain_rate));
        } else {
            double p_lut = pk0_1 * pk1_2;
            double p_ev  = std::max(0.0, pk0_4 * pk1_2 - p_lut);
            eff_h42 = (pk0_4 * pk1_2) / ((1.0 / (s1_base * 0.92)) + (p_lut / lut2_mhs) + (p_ev / (r_q4 * 0.65)) + (pk0_4 / drain_rate));
        }
        if (eff_h42 > best_eff) { best_eff = eff_h42; best = COMB_HYBRID_K4_K2; }
    }

    // 6) Cross-L Hybrid: (k0<=4 && k1<=2) || (k0<=2 && k1<=4), zero double-eval!
    if (can_p0 && can_p1) {
        const double p_q3   = std::max(0.0, (pk0_3 - pk0_2) * pk1_2);
        const double p_q4   = std::max(0.0, (pk0_4 - pk0_3) * pk1_2);
        const double p_q1_3 = std::max(0.0, pk0_2 * (pk1_3 - pk1_2));
        const double p_q1_4 = std::max(0.0, pk0_2 * (pk1_4 - pk1_3));
        const double p_tot  = p22 + p_q3 + p_q4 + p_q1_3 + p_q1_4;
        const double t = (1.0 / (s1_base * 0.95)) + (p22 / lut2_mhs)
                       + (p_q3 / r_q3) + (p_q4 / r_q4) + (p_q1_3 / r_q1_3) + (p_q1_4 / r_q1_4) + (pk0_4 / drain_rate);
        double eff_cross = p_tot / t;
        if (eff_cross > best_eff) { best_eff = eff_cross; best = COMB_CROSS_L; }
    }

    // 7) Hybrid K2_K4: k0<=2 LUT + k1<=4 L2-resident Slot-1 eval
    if (can_p0 && can_p1) {
        const double p_q1_3 = std::max(0.0, pk0_2 * (pk1_3 - pk1_2));
        const double p_q1_4 = std::max(0.0, pk0_2 * (pk1_4 - pk1_3));
        const double p_tot  = p22 + p_q1_3 + p_q1_4;
        const double t = (1.0 / s1_base) + (p22 / lut2_mhs) + (p_q1_3 / r_q1_3) + (p_q1_4 / r_q1_4);
        double eff_k24 = p_tot / t;
        if (eff_k24 > best_eff) { best_eff = eff_k24; best = COMB_HYBRID_K2_K4; }
    }

    // 8-9) P11 D_TRIPLE1 Strategies: LUT_K2_K3 ("lut23") & HYBRID_K3_K3 ("hybrid33")
    const uint32_t r1_t = (can_p0 && can_p1) ? comb_calc_triple_R1(e, e->s[1].M) : 0u;
    const bool can_t1 = (can_p0 && can_p1 && r1_t >= std::min(e->s[1].M, 256u) && r1_t >= 3u);
    const double cov1_t3 = can_t1
        ? (pk1_2 + (pk1_3 - pk1_2) * pow((double)r1_t / (double)e->s[1].M, 3.0))
        : pk1_2;
    if (can_t1 && (cov1_t3 - pk1_2) > 0.002) {
        const double p_lut3  = std::max(0.0, pk0_2 * (cov1_t3 - pk1_2));
        const double p_tot23 = pk0_2 * cov1_t3;
        const double s1_l23  = s1_base * (small_l2 ? 0.99 : 1.01);
        const double eff_lut23 = p_tot23 / ((1.0 / s1_l23) + (p22 / lut2_mhs) + (p_lut3 / lut3_mhs));
        if (eff_lut23 > best_eff) { best_eff = eff_lut23; best = COMB_LUT_K2_K3; }

        const double base_p = pk0_2 * cov1_t3;
        const double p_q3_raw = std::max(0.0, (pk0_3 - pk0_2) * cov1_t3);
        const double p_q4_raw = std::max(0.0, (pk0_4 - pk0_3) * cov1_t3);

        const double base_t33 = (1.0 / (s1_base * 0.99)) + (p22 / lut2_mhs) + (p_lut3 / lut3_mhs) + (pk0_3 / drain_rate);
        const OvKnapsackResult k33 = comb_knapsack_best(e, false, base_p, base_t33, p_q3_raw, 0.0);
        if (k33.eff > best_eff) { best_eff = k33.eff; best = COMB_HYBRID_K3_K3; }

        const double base_t43 = (1.0 / (s1_base * 0.98)) + (p22 / lut2_mhs) + (p_lut3 / lut3_mhs) + (pk0_4 / drain_rate);
        const OvKnapsackResult k43 = comb_knapsack_best(e, true, base_p, base_t43, p_q3_raw, p_q4_raw);
        if (k43.eff > best_eff) { best_eff = k43.eff; best = COMB_HYBRID_K4_K3; }

        const double p_q1_3_unc = std::max(0.0, pk0_2 * std::max(0.0, pk1_3 - cov1_t3));
        const double p_q1_4     = std::max(0.0, pk0_2 * std::max(0.0, pk1_4 - pk1_3));
        const double base_p_c43 = base_p + p_q1_3_unc + p_q1_4;
        const double base_t_c43 = (1.0 / (s1_base * 0.97)) + (p22 / lut2_mhs) + (p_lut3 / lut3_mhs)
                                + (p_q1_3_unc / r_q1_3) + (p_q1_4 / r_q1_4) + (pk0_4 / drain_rate);
        const OvKnapsackResult c43 = comb_knapsack_best(e, true, base_p_c43, base_t_c43, p_q3_raw, p_q4_raw);
        if (c43.eff > best_eff) { best_eff = c43.eff; best = COMB_CROSS_43; }
    }

    return best;
}

void comb_set_job(CombinedEngine *e, const uint8_t header80[80], const uint8_t target_le[32]) {
    uint32_t h0[20];
    for (int i = 0; i < 20; ++i) h0[i] = get_le32_h(header80 + 4 * i);
    uint32_t cv[8];
    neb_b3_compress_iv(h0, 64u, 1u, cv);
    CombB3HeaderPre pre{};
    pre.m0 = h0[16]; pre.m1 = h0[17]; pre.m2 = h0[18];
    uint32_t v0=cv[0], v4=cv[4], v8=0x6A09E667u, v12=0u;
    neb_g3(v0, v4, v8, v12, pre.m0, pre.m1);
    pre.v0_r0=v0; pre.v4_r0=v4; pre.v8_r0=v8; pre.v12_r0=v12;
    // Header Col-1 half-precomp: first half of G(v1,v5,v9,v13,m2,nonce) + (v1+v5)
    uint32_t v1=cv[1], v5=cv[5], v9=0xBB67AE85u, v13=0u;
    v1  = v1 + v5 + pre.m2;
    v13 = neb_rotr32(v13 ^ v1, 16);
    v9  = v9 + v13;
    v5  = neb_rotr32(v5 ^ v9, 12);
    pre.v1_half_sum = v1 + v5;
    pre.v5_half     = v5;
    pre.v9_half     = v9;
    pre.v13_half    = v13;
    uint32_t v2=cv[2], v6=cv[6], v10=0x3C6EF372u, v14=16u;
    neb_g3_z0(v2, v6, v10, v14);
    pre.v6_r0=v6; pre.v10_r0=v10;
    uint32_t v3=cv[3], v7=cv[7], v11=0xA54FF53Au, v15=10u;
    neb_g3_z0(v3, v7, v11, v15);
    pre.v7_r0=v7; pre.v11_r0=v11; pre.v15_r0=v15;
    // Round-0 Diagonal Fold: fold v2+v7, v3+v4, and rotr16(v14 ^ (v3+v4)) on CPU!
    pre.v2_7_sum = v2 + v7;
    pre.v3_4_sum = v3 + pre.v4_r0;
    pre.v14_d3   = neb_rotr32(v14 ^ pre.v3_4_sum, 16);

    uint32_t bound[8];
    for (int i = 0; i < 8; ++i) bound[i] = get_le32_h(target_le + 4 * i);
    e->h_pre = pre;
    CK(cudaSetDevice(e->gpu_id));
    CK(cudaMemcpyToSymbolAsync(c_pre, &pre, sizeof(CombB3HeaderPre), 0, cudaMemcpyHostToDevice, e->stream));
    CK(cudaMemcpyToSymbolAsync(c_bound, bound, 32, 0, cudaMemcpyHostToDevice, e->stream));
}

static uint32_t comb_get_s1_blocks_cached(CombinedEngine *e, const void *fn, size_t smem, int fallback_occ) {
    for (const auto &ent : e->occ_cache) {
        if (ent.fn == fn && ent.smem == smem) return ent.blocks;
    }
    int occ = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 256, smem) != cudaSuccess || occ <= 0) {
        cudaGetLastError();
        occ = fallback_occ;
    }
    const uint32_t blk = (uint32_t)e->sm_count * (uint32_t)occ;
    e->occ_cache.push_back({fn, smem, blk});
    return blk;
}

void comb_set_abort(CombinedEngine *e, uint32_t v) {
    if (!e || !e->h_abort_pinned) return;
    *(volatile uint32_t *)e->h_abort_pinned = v;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void comb_gpu_sync(CombinedEngine *e) {
    if (!e) return;
    CK(cudaSetDevice(e->gpu_id));
    if (e->stream)     CK(cudaStreamSynchronize(e->stream));
    if (e->stream_s2)  CK(cudaStreamSynchronize(e->stream_s2));
    if (e->stream_lut) CK(cudaStreamSynchronize(e->stream_lut));
    if (e->l2_pinned && e->sm_major >= 8 && e->l2_pinned_stream) {
        cudaStreamAttrValue win{};
        win.accessPolicyWindow.num_bytes = 0;
        if (cudaStreamSetAttribute(e->l2_pinned_stream, cudaStreamAttributeAccessPolicyWindow, &win) != cudaSuccess) {
            cudaGetLastError();
        }
        cudaCtxResetPersistingL2Cache();
        e->l2_pinned = false;
        e->l2_pinned_stream = nullptr;
        e->l2_pinned_ptr = nullptr;
        e->l2_pinned_bytes = 0;
    }
}

uint64_t comb_mine_batch(
    CombinedEngine *e,
    CombinedStrategy strategy,
    uint32_t start_nonce,
    uint32_t count,
    std::vector<uint32_t> &hits_out,
    uint64_t *out_evaluated)
{
    hits_out.clear();
    if (out_evaluated) *out_evaluated = 0;
    if (!e || count == 0) return 0;

    CK(cudaSetDevice(e->gpu_id));
    CombinedStrategy st = comb_resolve_strategy(e, strategy);

    if (st == COMB_SINGLE_SLOT1) {
        if (!e->s[1].valid) return 0;
        SlotGpu &s1 = e->s[1];
        if (s1.M == 0) {
            s1.has_pair = true;
        } else if (!s1.has_pair && s1.M <= MAX_M_PAIR) {
            // Lazy build d_pair1 if missing
            if (s1.d_pair_cap_M < s1.M) {
                if (s1.d_pair) cudaFree(s1.d_pair);
                uint32_t alloc_M = std::min(MAX_M_PAIR, std::max(s1.M + 256u, 2560u));
                CK(cudaMalloc(&s1.d_pair, ((size_t)alloc_M * (alloc_M + 1u) / 2ull) * 32ull));
                s1.d_pair_cap_M = alloc_M;
            }
            dim3 bgrid((s1.M + 7u) / 8u, s1.M);
            k_build_d_pair_slot<<<bgrid, 256, 0, e->stream>>>(
                s1.M, s1.d_single, s1.d_d5m, s1.d_l5d, s1.d_l5in_p8, s1.d_cl6m, s1.d_cl6g, s1.d_pair);
            CK(cudaGetLastError());
            s1.has_pair = true;
        }
        CK(cudaMemsetAsync(e->d_hits, 0, sizeof(uint32_t), e->stream));
        CK(cudaMemsetAsync(&e->qslot[0].d_q_cnts[5], 0, sizeof(uint32_t), e->stream));
        uint32_t blocks = (uint32_t)e->sm_count * ((e->sm_major == 7 && e->sm_minor == 5) ? 4u : 6u);
        const bool can_pair1 = (s1.M == 0) || (s1.has_pair && s1.d_pair != nullptr);
        if (can_pair1) {
            k_mine_single_slot1_k2<true><<<blocks, 256, 0, e->stream>>>(
                s1.N, s1.M, start_nonce, count,
                s1.d_act_bits, s1.d_aid, s1.d_single, s1.d_pair,
                &e->qslot[0].d_q_cnts[5], e->d_hits, MAX_HITS_COMB, e->d_abort);
        } else {
            // Safe k<=1 fallback when M1 > MAX_M_PAIR (no d_pair allocated -> zero NULL deref!)
            k_mine_single_slot1_k2<false><<<blocks, 256, 0, e->stream>>>(
                s1.N, s1.M, start_nonce, count,
                s1.d_act_bits, s1.d_aid, s1.d_single, nullptr,
                &e->qslot[0].d_q_cnts[5], e->d_hits, MAX_HITS_COMB, e->d_abort);
        }
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(e->qslot[0].h_cnt_pinned, &e->qslot[0].d_q_cnts[5], sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream));
        CK(cudaMemcpyAsync(e->h_hits_pinned, e->d_hits, sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream));
        CK(cudaStreamSynchronize(e->stream));
        if (out_evaluated) *out_evaluated = e->qslot[0].h_cnt_pinned[0];
        uint32_t nh = std::min(e->h_hits_pinned[0], MAX_HITS_COMB);
        if (nh > 0) {
            CK(cudaMemcpyAsync(e->h_hits_pinned + 1, e->d_hits + 1, nh * sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream));
            CK(cudaStreamSynchronize(e->stream));
            hits_out.assign(e->h_hits_pinned + 1, e->h_hits_pinned + 1 + nh);
        }
        return count;
    }

    if (!e->s[0].valid || !e->s[1].valid) return 0;
    SlotGpu &s0 = e->s[0];
    SlotGpu &s1 = e->s[1];

    // Guard 13-bit Slot 1 index packing in CandJob
    if (st != COMB_HONEST && s1.M > 8191u) st = COMB_HONEST;

    // Ensure required d_pair tables exist
    auto ensure_pair = [&](SlotGpu &sg, int idx) -> bool {
        if (sg.has_pair) return true;
        if (sg.M > MAX_M_PAIR) return false;
        if (sg.M == 0) { sg.has_pair = true; return true; }
        if (sg.d_pair_cap_M < sg.M) {
            if (sg.d_pair) { cudaFree(sg.d_pair); sg.d_pair = nullptr; sg.d_pair_cap_M = 0; }
            const bool vram_8g = (e->total_vram_bytes > 0 && e->total_vram_bytes <= (9ull << 30));
            uint32_t alloc_M = std::min(MAX_M_PAIR, vram_8g ? (sg.M + 128u) : std::max(sg.M + 256u, (idx == 1) ? 2560u : 6144u));
            if (cudaMalloc(&sg.d_pair, ((size_t)alloc_M * (alloc_M + 1u) / 2ull) * 32ull) != cudaSuccess) {
                cudaGetLastError();
                alloc_M = sg.M;
                if (cudaMalloc(&sg.d_pair, ((size_t)alloc_M * (alloc_M + 1u) / 2ull) * 32ull) != cudaSuccess) {
                    cudaGetLastError();
                    sg.d_pair = nullptr; sg.d_pair_cap_M = 0;
                    return false;
                }
            }
            sg.d_pair_cap_M = alloc_M;
        }
        dim3 bgrid((sg.M + 7u) / 8u, sg.M);
        k_build_d_pair_slot<<<bgrid, 256, 0, e->stream>>>(
            sg.M, sg.d_single, sg.d_d5m, sg.d_l5d, sg.d_l5in_p8, sg.d_cl6m, sg.d_cl6g, sg.d_pair);
        CK(cudaGetLastError());
        sg.has_pair = true;
        return true;
    };

    if (st == COMB_CROSS_L && (!ensure_pair(s0, 0) || !ensure_pair(s1, 1))) {
        st = ensure_pair(s1, 1) ? COMB_HYBRID_K4_K2 : COMB_HYBRID_K4_K1;
    }
    if (st == COMB_HYBRID_K2_K4 && (!ensure_pair(s0, 0) || !ensure_pair(s1, 1))) {
        st = ensure_pair(s1, 1) ? COMB_HYBRID_K4_K2 : COMB_LUT_K1_K1;
    }
    if (st == COMB_HYBRID_K4_K2) {
        if (!ensure_pair(s1, 1)) st = COMB_HYBRID_K4_K1;
        else if (s0.M <= MAX_M_PAIR) ensure_pair(s0, 0);
    }
    if (st == COMB_HYBRID_K4_K1 && s0.M <= MAX_M_PAIR) {
        ensure_pair(s0, 0);
    }
    if (st == COMB_HYBRID_K3_K2 && (!ensure_pair(s0, 0) || !ensure_pair(s1, 1))) {
        st = ensure_pair(s1, 1) ? COMB_HYBRID_K4_K2 : COMB_HYBRID_K4_K1;
    }
    if (st == COMB_LUT_K2_K2) {
        if (!ensure_pair(s0, 0) || !ensure_pair(s1, 1)) st = COMB_LUT_K1_K1;
    }

    auto ensure_triple1 = [&](SlotGpu &sg) -> uint32_t {
        if (sg.has_triple) return sg.R1_triple;
        if (sg.M < 3u || sg.M > MAX_M_PAIR || !sg.has_pair) return 0u;
        uint32_t r1 = comb_calc_triple_R1(e, sg.M);
        while (r1 >= 3u) {
            const size_t need_ent = comb_triple_entries(r1);
            if (sg.d_triple_cap_entries < need_ent) {
                if (sg.d_triple) { cudaFree(sg.d_triple); sg.d_triple = nullptr; sg.d_triple_cap_entries = 0; }
                if (cudaMalloc(&sg.d_triple, need_ent * 32ull) != cudaSuccess) {
                    cudaGetLastError();
                    r1 = (r1 * 7u) >> 3;
                    continue;
                }
                sg.d_triple_cap_entries = need_ent;
            }
            const uint32_t num_bc = (uint32_t)(((size_t)(r1 - 1u) * (size_t)(r1 - 2u)) / 2ull);
            if (num_bc > 0u) {
                k_build_triple1<<<num_bc, 256, 0, e->stream>>>(
                    sg.M, r1, sg.d_single, sg.d_pair, sg.d_d5m, sg.d_l5d, sg.d_l5in_p8,
                    sg.d_cl6m, sg.d_cl6g_i8, sg.d_cl6g, sg.d_triple);
                CK(cudaGetLastError());
            }
            sg.R1_triple = r1;
            sg.has_triple = true;
            return r1;
        }
        return 0u;
    };

    uint32_t r1_triple = 0u;
    if (st == COMB_LUT_K2_K3 || st == COMB_HYBRID_K3_K3 || st == COMB_IE3_M0_LUT3 || st == COMB_HYBRID_K4_K3 || st == COMB_CROSS_43) {
        if (!ensure_pair(s0, 0) || !ensure_pair(s1, 1)) {
            st = ensure_pair(s1, 1) ? COMB_HYBRID_K4_K2 : COMB_HYBRID_K4_K1;
        } else {
            r1_triple = ensure_triple1(s1);
            if (r1_triple < 3u) {
                st = (st == COMB_LUT_K2_K3 || st == COMB_IE3_M0_LUT3) ? COMB_LUT_K2_K2 : COMB_CROSS_L;
            }
        }
    }

    if (st == COMB_HONEST) {
        CK(cudaMemsetAsync(e->d_hits, 0, sizeof(uint32_t), e->stream));
        // Optional pair1 helps speed up 39% of Slot 1 nonces!
        ensure_pair(s1, 1);
        comb_pin_l2(e, e->stream, s0.d_hot_arena, s0.hot_pin_bytes);
        uint32_t blocks = (uint32_t)e->sm_count * 4u;
        if (e->small_l2) {
            k_mine_combined_honest_warp<true><<<blocks, 256, 0, e->stream>>>(
                s0.N, s1.N, s0.M, s1.M, start_nonce, count,
                s0.d_aid, s0.d_single, (s0.has_pair && s0.M > 0) ? s0.d_pair : nullptr, s0.d_l5d,
                s0.d_l5in_p4, s0.d_l5in_p8, s0.d_cl6_meta, s0.d_cl6g_i8, s0.d_cl6g,
                s1.d_aid, s1.d_single, (s1.has_pair && s1.M > 0) ? s1.d_pair : nullptr, s1.d_l5d,
                s1.d_l5in_p4, s1.d_l5in_p8, s1.d_cl6_meta, s1.d_cl6g_i8, s1.d_cl6g,
                e->d_hits, MAX_HITS_COMB, e->d_abort);
        } else {
            k_mine_combined_honest_warp<false><<<blocks, 256, 0, e->stream>>>(
                s0.N, s1.N, s0.M, s1.M, start_nonce, count,
                s0.d_aid, s0.d_single, (s0.has_pair && s0.M > 0) ? s0.d_pair : nullptr, s0.d_l5d,
                s0.d_l5in_p4, s0.d_l5in_p8, s0.d_cl6_meta, s0.d_cl6g_i8, s0.d_cl6g,
                s1.d_aid, s1.d_single, (s1.has_pair && s1.M > 0) ? s1.d_pair : nullptr, s1.d_l5d,
                s1.d_l5in_p4, s1.d_l5in_p8, s1.d_cl6_meta, s1.d_cl6g_i8, s1.d_cl6g,
                e->d_hits, MAX_HITS_COMB, e->d_abort);
        }
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(e->h_hits_pinned, e->d_hits, sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream));
        CK(cudaStreamSynchronize(e->stream));
        if (out_evaluated) *out_evaluated = count;
        uint32_t nh = std::min(e->h_hits_pinned[0], MAX_HITS_COMB);
        if (nh > 0) {
            CK(cudaMemcpyAsync(e->h_hits_pinned + 1, e->d_hits + 1, nh * sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream));
            CK(cudaStreamSynchronize(e->stream));
            hits_out.assign(e->h_hits_pinned + 1, e->h_hits_pinned + 1 + nh);
        }
        return count;
    }

    const double p0 = (double)s0.M / (double)s0.N;
    const double p1 = (double)s1.M / (double)s1.N;
    const uint32_t k_one = 1u; // Runtime constant for P2 FMA-pipe mad.lo.u32 (prevents ptxas fold to IADD3)

    if (st == COMB_LUT_K1_K1) {
        CK(cudaMemsetAsync(e->d_hits, 0, sizeof(uint32_t), e->stream));
        CK(cudaMemsetAsync(&e->qslot[0].d_q_cnts[5], 0, sizeof(uint32_t), e->stream));
        const bool s0_first = (p0 >= p1);
        const uint8_t *d_bytes_first = s0_first ? s0.d_act_bytes : s1.d_act_bytes;
        const size_t s1_smem = 2048u + ((((size_t)(s0_first ? s0.N : s1.N)) + 15u) & ~size_t(15u));
        const void *fn = s0_first
            ? (const void*)k_stage1_combined_filter<1, 1, S1_FUSED_K11, true>
            : (const void*)k_stage1_combined_filter<1, 1, S1_FUSED_K11, false>;
        uint32_t blocks = comb_get_s1_blocks_cached(e, fn, s1_smem, 4);
        CombS1Params h_s1{
            s0.d_act_bits, s1.d_act_bits,
            s0.d_aid, s1.d_aid,
            s0.d_d5m,
            s0.d_single, s1.d_single,
            nullptr, nullptr, nullptr,
            {e->qslot[0].d_s1_qs, e->qslot[1].d_s1_qs},
            {e->d_hits, e->d_hits},
            s0.N, s1.N, 0u, 0u, 0u, 32u, 32u, 32u, MAX_HITS_COMB
        };
        CK(cudaMemcpyToSymbolAsync(c_s1, &h_s1, sizeof(CombS1Params), 0, cudaMemcpyHostToDevice, e->stream));
        if (s0_first) {
            k_stage1_combined_filter<1, 1, S1_FUSED_K11, true><<<blocks, 256, s1_smem, e->stream>>>(
                start_nonce, count, 0u, d_bytes_first, k_one, e->d_abort, e->h_pre);
        } else {
            k_stage1_combined_filter<1, 1, S1_FUSED_K11, false><<<blocks, 256, s1_smem, e->stream>>>(
                start_nonce, count, 0u, d_bytes_first, k_one, e->d_abort, e->h_pre);
        }
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(e->qslot[0].h_cnt_pinned, &e->qslot[0].d_q_cnts[5], sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream));
        CK(cudaMemcpyAsync(e->h_hits_pinned, e->d_hits, sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream));
        CK(cudaStreamSynchronize(e->stream));
        if (out_evaluated) *out_evaluated = e->qslot[0].h_cnt_pinned[0];
        uint32_t nh = std::min(e->h_hits_pinned[0], MAX_HITS_COMB);
        if (nh > 0) {
            CK(cudaMemcpyAsync(e->h_hits_pinned + 1, e->d_hits + 1, nh * sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream));
            CK(cudaStreamSynchronize(e->stream));
            hits_out.assign(e->h_hits_pinned + 1, e->h_hits_pinned + 1 + nh);
        }
        return count;
    }

    if (st == COMB_LUT_K2_K3) {
        const double pk0_2 = binom_cdf16(p0, 2), pk1_3 = binom_cdf16(p1, 3);
        const bool s0_first = (pk0_2 <= pk1_3);
        if (s0_first && s0.M < 16384u) {
            CombLut23Params h_l23{
                s0.d_act_bits, s1.d_act_bits, s0.d_aid, s1.d_aid,
                s0.d_single, s1.d_single,
                s0.d_pair, s1.d_pair, s1.d_triple,
                e->d_hits, &e->qslot[0].d_q_cnts[5],
                s0.N, s1.N, s0.M, s1.M, r1_triple, MAX_HITS_COMB
            };
            CK(cudaMemcpyToSymbolAsync(c_lut23, &h_l23, sizeof(CombLut23Params), 0, cudaMemcpyHostToDevice, e->stream));
            CK(cudaMemsetAsync(e->d_hits, 0, sizeof(uint32_t), e->stream));
            CK(cudaMemsetAsync(&e->qslot[0].d_q_cnts[5], 0, sizeof(uint32_t), e->stream));
            const size_t n0_al = (((size_t)s0.N) + 15u) & ~size_t(15u);
            const size_t s1_smem = n0_al + 2048u + (e->small_l2 ? 0u : 8192u);
            const void *fn = e->small_l2
                ? (const void*)k_stage1_lut23_fused<true>
                : (const void*)k_stage1_lut23_fused<false>;
            uint32_t blocks = comb_get_s1_blocks_cached(e, fn, s1_smem, 4);
            if (e->small_l2) {
                k_stage1_lut23_fused<true><<<blocks, 256, s1_smem, e->stream>>>(
                    start_nonce, count, s0.d_act_bytes, k_one, e->d_abort, e->h_pre);
            } else {
                k_stage1_lut23_fused<false><<<blocks, 256, s1_smem, e->stream>>>(
                    start_nonce, count, s0.d_act_bytes, k_one, e->d_abort, e->h_pre);
            }
            CK(cudaGetLastError());
            CK(cudaMemcpyAsync(e->qslot[0].h_cnt_pinned, &e->qslot[0].d_q_cnts[5], sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream));
            CK(cudaMemcpyAsync(e->h_hits_pinned, e->d_hits, sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream));
            CK(cudaStreamSynchronize(e->stream));
            if (out_evaluated) *out_evaluated = e->qslot[0].h_cnt_pinned[0];
            uint32_t nh = std::min(e->h_hits_pinned[0], MAX_HITS_COMB);
            if (nh > 0) {
                CK(cudaMemcpyAsync(e->h_hits_pinned + 1, e->d_hits + 1, nh * sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream));
                CK(cudaStreamSynchronize(e->stream));
                hits_out.assign(e->h_hits_pinned + 1, e->h_hits_pinned + 1 + nh);
            }
            return count;
        }
    }

    // Two-stage sparse pipeline (LUT_K2_K2, LUT_K2_K3 fallback, HYBRID_K3_K3, HYBRID_K4_K3, CROSS_43, IE3_M0_LUT3, HYBRID_K3_K2, HYBRID_K4_K1, HYBRID_K4_K2, CROSS_L, HYBRID_K2_K4)
    const bool use_p0 = (st == COMB_LUT_K2_K2 || st == COMB_LUT_K2_K3 || st == COMB_HYBRID_K3_K3 || st == COMB_HYBRID_K4_K3 ||
                         st == COMB_CROSS_43  || st == COMB_IE3_M0_LUT3 || st == COMB_HYBRID_K3_K2 || st == COMB_CROSS_L || st == COMB_HYBRID_K2_K4 ||
                         ((st == COMB_HYBRID_K4_K2 || st == COMB_HYBRID_K4_K1) && s0.has_pair));
    const bool use_p1 = (st != COMB_HYBRID_K4_K1);
    const bool use_t1 = (st == COMB_LUT_K2_K3 || st == COMB_HYBRID_K3_K3 || st == COMB_IE3_M0_LUT3 || st == COMB_HYBRID_K4_K3 || st == COMB_CROSS_43);
    const CombS1Mode s1_mode =
        (st == COMB_LUT_K2_K2)    ? S1_LUT_K2_K2 :
        (st == COMB_LUT_K2_K3)    ? S1_LUT_K2_K3 :
        (st == COMB_HYBRID_K3_K3) ? S1_HYBRID_K3_K3 :
        (st == COMB_HYBRID_K4_K3) ? S1_HYBRID_K4_K3 :
        (st == COMB_CROSS_43)     ? S1_CROSS_43 :
        (st == COMB_IE3_M0_LUT3)  ? S1_IE3_M0_LUT3 :
        (st == COMB_HYBRID_K3_K2) ? S1_IE2_K3 :
        (st == COMB_CROSS_L)      ? S1_CROSS_L :
        (st == COMB_HYBRID_K2_K4) ? S1_HYBRID_K2_K4 :
        (use_p0 ? S1_SPLIT_K4 : S1_FALLBACK_K4);
    const int k0_lim = (st == COMB_LUT_K2_K2 || st == COMB_LUT_K2_K3 || st == COMB_HYBRID_K2_K4) ? 2 : ((st == COMB_HYBRID_K3_K2 || st == COMB_HYBRID_K3_K3 || st == COMB_IE3_M0_LUT3) ? 3 : 4);
    const int k1_lim = (st == COMB_HYBRID_K4_K1) ? 1 : ((st == COMB_CROSS_L || st == COMB_CROSS_43 || st == COMB_HYBRID_K2_K4) ? 4 : (use_t1 ? 3 : 2));
    const uint32_t m3_max = (st == COMB_HYBRID_K3_K2) ? (uint32_t)comb_resolve_ie2_m3_max(e) : 32u;
    int ov_k3 = 32, ov_k4 = 32;
    comb_resolve_hybrid_ov_limits(e, st, &ov_k3, &ov_k4);
    const double pk0_lim = binom_cdf16(p0, k0_lim);
    const double pk1_lim = binom_cdf16(p1, k1_lim);
    const bool slot0_first = (st == COMB_HYBRID_K3_K2 || st == COMB_CROSS_L || st == COMB_CROSS_43 || st == COMB_HYBRID_K2_K4 || st == COMB_IE3_M0_LUT3)
        ? true : (pk0_lim <= pk1_lim);
    const uint8_t *d_bytes_first = slot0_first ? s0.d_act_bytes : s1.d_act_bytes;
    const size_t s1_smem = 2048u + ((s1_mode == S1_CROSS_L || s1_mode == S1_CROSS_43) ? 512u : 0u)
                         + ((((size_t)(slot0_first ? s0.N : s1.N)) + 15u) & ~size_t(15u));

    const double pk0_2 = binom_cdf16(p0, 2), pk0_3 = binom_cdf16(p0, 3), pk0_4 = binom_cdf16(p0, 4);
    const double pk1_2 = binom_cdf16(p1, 2), pk1_3 = binom_cdf16(p1, 3), pk1_4 = binom_cdf16(p1, 4);
    const double pk1_u3 = use_t1 ? (pk1_2 + (pk1_3 - pk1_2) * pow((double)r1_triple / (double)std::max(1u, s1.M), 3.0))
                                 : (use_p1 ? pk1_2 : binom_cdf16(p1, 1));
    const double p_lut_est = (use_p0 ? pk0_2 : binom_cdf16(p0, 1)) * pk1_u3;
    auto pmf_keep = [&](const double pmf[33], int cap) -> double {
        if (cap >= 32 || !s0.has_mov_pmf) return 1.0;
        double f = 0.0;
        for (int u = 0; u <= cap && u <= 32; ++u) f += pmf[u];
        return std::max(0.01, f);
    };
    double p_q3_est = 0.0, p_q4_est = 0.0, p_q1_3_est = 0.0, p_q1_4_est = 0.0;
    if (s1_mode == S1_IE2_K3) {
        p_q3_est = std::max(0.0, (pk0_3 - pk0_2) * pk1_u3);
    } else if (s1_mode == S1_HYBRID_K3_K3) {
        p_q3_est = std::max(0.0, (pk0_3 - pk0_2) * pmf_keep(s0.mov3_pmf, ov_k3) * pk1_u3);
    } else if (s1_mode == S1_HYBRID_K4_K3) {
        p_q3_est = std::max(0.0, (pk0_3 - pk0_2) * pmf_keep(s0.mov3_pmf, ov_k3) * pk1_u3);
        p_q4_est = std::max(0.0, (pk0_4 - pk0_3) * pmf_keep(s0.mov4_pmf, ov_k4) * pk1_u3);
    } else if (s1_mode == S1_CROSS_43) {
        p_q3_est   = std::max(0.0, (pk0_3 - pk0_2) * pmf_keep(s0.mov3_pmf, ov_k3) * pk1_u3);
        p_q4_est   = std::max(0.0, (pk0_4 - pk0_3) * pmf_keep(s0.mov4_pmf, ov_k4) * pk1_u3);
        p_q1_3_est = std::max(0.0, pk0_2 * std::max(0.0, pk1_3 - pk1_u3));
        p_q1_4_est = std::max(0.0, pk0_2 * (pk1_4 - pk1_3));
    } else if (s1_mode == S1_IE3_M0_LUT3) {
        p_q3_est = std::max(0.0, (pk0_3 - pk0_2) * ie2_m3_keep_frac(0) * pk1_u3);
    } else if (s1_mode == S1_SPLIT_K4) {
        const double pk1_u = use_p1 ? pk1_2 : binom_cdf16(p1, 1);
        p_q3_est = std::max(0.0, (pk0_3 - pk0_2) * pk1_u);
        p_q4_est = std::max(0.0, (pk0_4 - pk0_3) * pk1_u);
    } else if (s1_mode == S1_FALLBACK_K4) {
        p_q4_est = std::max(0.0, pk0_4 * pk1_lim - p_lut_est);
    } else if (s1_mode == S1_CROSS_L) {
        p_q3_est   = std::max(0.0, (pk0_3 - pk0_2) * pk1_2);
        p_q4_est   = std::max(0.0, (pk0_4 - pk0_3) * pk1_2);
        p_q1_3_est = std::max(0.0, pk0_2 * (pk1_3 - pk1_2));
        p_q1_4_est = std::max(0.0, pk0_2 * (pk1_4 - pk1_3));
    } else if (s1_mode == S1_HYBRID_K2_K4) {
        p_q1_3_est = std::max(0.0, pk0_2 * (pk1_3 - pk1_2));
        p_q1_4_est = std::max(0.0, pk0_2 * (pk1_4 - pk1_3));
    }

    // Cap per-chunk size at 32M so 64M batches naturally run 2-slot full-chunk ping-pong overlap!
    uint32_t safe_chunk = std::min(count, 33554432u);
    auto clamp_cap = [&](double p_est, uint32_t cap) {
        if (p_est > 1e-6) {
            double lim = (0.75 * (double)cap) / p_est;
            if (lim < (double)safe_chunk) safe_chunk = std::max<uint32_t>(262144u, (uint32_t)lim);
        }
    };
    clamp_cap(p_lut_est, LUT_CAP);
    clamp_cap(p_q3_est, Q3_CAP);
    clamp_cap(p_q4_est, Q4_CAP);
    clamp_cap(p_q1_3_est, Q1_3_CAP);
    clamp_cap(p_q1_4_est, Q1_4_CAP);

    const void *s1_fn = nullptr;
    if (s1_mode == S1_LUT_K2_K2) {
        s1_fn = slot0_first ? (const void*)k_stage1_combined_filter<2, 2, S1_LUT_K2_K2, true>
                            : (const void*)k_stage1_combined_filter<2, 2, S1_LUT_K2_K2, false>;
    } else if (s1_mode == S1_LUT_K2_K3) {
        s1_fn = slot0_first ? (const void*)k_stage1_combined_filter<2, 3, S1_LUT_K2_K3, true>
                            : (const void*)k_stage1_combined_filter<2, 3, S1_LUT_K2_K3, false>;
    } else if (s1_mode == S1_HYBRID_K3_K3) {
        s1_fn = slot0_first ? (const void*)k_stage1_combined_filter<3, 3, S1_HYBRID_K3_K3, true>
                            : (const void*)k_stage1_combined_filter<3, 3, S1_HYBRID_K3_K3, false>;
    } else if (s1_mode == S1_HYBRID_K4_K3) {
        s1_fn = slot0_first ? (const void*)k_stage1_combined_filter<4, 3, S1_HYBRID_K4_K3, true>
                            : (const void*)k_stage1_combined_filter<4, 3, S1_HYBRID_K4_K3, false>;
    } else if (s1_mode == S1_IE3_M0_LUT3) {
        s1_fn = (const void*)k_stage1_combined_filter<3, 3, S1_IE3_M0_LUT3, true>;
    } else if (s1_mode == S1_IE2_K3) {
        s1_fn = (const void*)k_stage1_combined_filter<3, 2, S1_IE2_K3, true>;
    } else if (s1_mode == S1_CROSS_L) {
        s1_fn = (const void*)k_stage1_combined_filter<4, 4, S1_CROSS_L, true>;
    } else if (s1_mode == S1_CROSS_43) {
        s1_fn = (const void*)k_stage1_combined_filter<4, 4, S1_CROSS_43, true>;
    } else if (s1_mode == S1_HYBRID_K2_K4) {
        s1_fn = (const void*)k_stage1_combined_filter<2, 4, S1_HYBRID_K2_K4, true>;
    } else if (s1_mode == S1_SPLIT_K4) {
        s1_fn = use_p1
            ? (slot0_first ? (const void*)k_stage1_combined_filter<4, 2, S1_SPLIT_K4, true>
                           : (const void*)k_stage1_combined_filter<4, 2, S1_SPLIT_K4, false>)
            : (slot0_first ? (const void*)k_stage1_combined_filter<4, 1, S1_SPLIT_K4, true>
                           : (const void*)k_stage1_combined_filter<4, 1, S1_SPLIT_K4, false>);
    } else {
        s1_fn = use_p1
            ? (slot0_first ? (const void*)k_stage1_combined_filter<4, 2, S1_FALLBACK_K4, true>
                           : (const void*)k_stage1_combined_filter<4, 2, S1_FALLBACK_K4, false>)
            : (slot0_first ? (const void*)k_stage1_combined_filter<4, 1, S1_FALLBACK_K4, true>
                           : (const void*)k_stage1_combined_filter<4, 1, S1_FALLBACK_K4, false>);
    }

    uint32_t s1_blocks = comb_get_s1_blocks_cached(e, s1_fn, s1_smem, 4);

    // Pin persisting L2 window on stream_s2 ONCE per comb_mine_batch call (zero per-chunk overhead!)
    if (st == COMB_HYBRID_K2_K4) {
        comb_pin_l2(e, e->stream_s2, s1.d_hot_arena, s1.hot_pin_bytes);
    } else if (st != COMB_LUT_K2_K2 && st != COMB_LUT_K2_K3) {
        comb_pin_l2(e, e->stream_s2, s0.d_hot_arena, s0.hot_pin_bytes);
    }

    CombS1Params h_s1{
        s0.d_act_bits, s1.d_act_bits,
        s0.d_aid, s1.d_aid,
        s0.d_d5m,
        s0.d_single, s1.d_single,
        nullptr, nullptr, nullptr,
        {e->qslot[0].d_s1_qs, e->qslot[1].d_s1_qs},
        {e->qslot[0].d_hits,  e->qslot[1].d_hits},
        s0.N, s1.N, s0.M, s1.M, r1_triple,
        (s1_mode == S1_IE3_M0_LUT3) ? 0u : ((s1_mode == S1_IE2_K3) ? m3_max : 32u),
        (uint32_t)ov_k3, (uint32_t)ov_k4,
        MAX_HITS_COMB
    };
    CK(cudaMemcpyToSymbolAsync(c_s1, &h_s1, sizeof(CombS1Params), 0, cudaMemcpyHostToDevice, e->stream));

    auto launch_s1_async = [&](int qidx, uint32_t cur_start, uint32_t cur_cnt) {
        QueueSlot &qs = e->qslot[qidx];
        // Clear queue counts [0..4], P6 work counters [6..9], and per-slot hits[0] before Stage 1!
        CK(cudaMemsetAsync(qs.d_q_cnts, 0, 10u * sizeof(uint32_t), e->stream));
        CK(cudaMemsetAsync(qs.d_hits, 0, sizeof(uint32_t), e->stream));
        const uint32_t uq = (uint32_t)qidx;
        if (s1_mode == S1_LUT_K2_K2) {
            if (slot0_first) {
                k_stage1_combined_filter<2, 2, S1_LUT_K2_K2, true><<<s1_blocks, 256, s1_smem, e->stream>>>(
                    cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
            } else {
                k_stage1_combined_filter<2, 2, S1_LUT_K2_K2, false><<<s1_blocks, 256, s1_smem, e->stream>>>(
                    cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
            }
        } else if (s1_mode == S1_LUT_K2_K3) {
            if (slot0_first) {
                k_stage1_combined_filter<2, 3, S1_LUT_K2_K3, true><<<s1_blocks, 256, s1_smem, e->stream>>>(
                    cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
            } else {
                k_stage1_combined_filter<2, 3, S1_LUT_K2_K3, false><<<s1_blocks, 256, s1_smem, e->stream>>>(
                    cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
            }
        } else if (s1_mode == S1_HYBRID_K3_K3) {
            if (slot0_first) {
                k_stage1_combined_filter<3, 3, S1_HYBRID_K3_K3, true><<<s1_blocks, 256, s1_smem, e->stream>>>(
                    cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
            } else {
                k_stage1_combined_filter<3, 3, S1_HYBRID_K3_K3, false><<<s1_blocks, 256, s1_smem, e->stream>>>(
                    cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
            }
        } else if (s1_mode == S1_HYBRID_K4_K3) {
            if (slot0_first) {
                k_stage1_combined_filter<4, 3, S1_HYBRID_K4_K3, true><<<s1_blocks, 256, s1_smem, e->stream>>>(
                    cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
            } else {
                k_stage1_combined_filter<4, 3, S1_HYBRID_K4_K3, false><<<s1_blocks, 256, s1_smem, e->stream>>>(
                    cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
            }
        } else if (s1_mode == S1_IE3_M0_LUT3) {
            k_stage1_combined_filter<3, 3, S1_IE3_M0_LUT3, true><<<s1_blocks, 256, s1_smem, e->stream>>>(
                cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
        } else if (s1_mode == S1_IE2_K3) {
            k_stage1_combined_filter<3, 2, S1_IE2_K3, true><<<s1_blocks, 256, s1_smem, e->stream>>>(
                cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
        } else if (s1_mode == S1_CROSS_L) {
            k_stage1_combined_filter<4, 4, S1_CROSS_L, true><<<s1_blocks, 256, s1_smem, e->stream>>>(
                cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
        } else if (s1_mode == S1_CROSS_43) {
            k_stage1_combined_filter<4, 4, S1_CROSS_43, true><<<s1_blocks, 256, s1_smem, e->stream>>>(
                cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
        } else if (s1_mode == S1_HYBRID_K2_K4) {
            k_stage1_combined_filter<2, 4, S1_HYBRID_K2_K4, true><<<s1_blocks, 256, s1_smem, e->stream>>>(
                cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
        } else if (s1_mode == S1_SPLIT_K4) {
            if (use_p1) {
                if (slot0_first) {
                    k_stage1_combined_filter<4, 2, S1_SPLIT_K4, true><<<s1_blocks, 256, s1_smem, e->stream>>>(
                        cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
                } else {
                    k_stage1_combined_filter<4, 2, S1_SPLIT_K4, false><<<s1_blocks, 256, s1_smem, e->stream>>>(
                        cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
                }
            } else {
                if (slot0_first) {
                    k_stage1_combined_filter<4, 1, S1_SPLIT_K4, true><<<s1_blocks, 256, s1_smem, e->stream>>>(
                        cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
                } else {
                    k_stage1_combined_filter<4, 1, S1_SPLIT_K4, false><<<s1_blocks, 256, s1_smem, e->stream>>>(
                        cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
                }
            }
        } else {
            if (use_p1) {
                if (slot0_first) {
                    k_stage1_combined_filter<4, 2, S1_FALLBACK_K4, true><<<s1_blocks, 256, s1_smem, e->stream>>>(
                        cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
                } else {
                    k_stage1_combined_filter<4, 2, S1_FALLBACK_K4, false><<<s1_blocks, 256, s1_smem, e->stream>>>(
                        cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
                }
            } else {
                if (slot0_first) {
                    k_stage1_combined_filter<4, 1, S1_FALLBACK_K4, true><<<s1_blocks, 256, s1_smem, e->stream>>>(
                        cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
                } else {
                    k_stage1_combined_filter<4, 1, S1_FALLBACK_K4, false><<<s1_blocks, 256, s1_smem, e->stream>>>(
                        cur_start, cur_cnt, uq, d_bytes_first, k_one, e->d_abort, e->h_pre);
                }
            }
        }
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(qs.h_cnt_pinned, qs.d_q_cnts, 5u * sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream));
        CK(cudaEventRecord(e->ev_s1_done[qidx], e->stream));
    };

    auto sync_and_fix_s1 = [&](int qidx, uint32_t cur_start, uint32_t &cur_cnt) {
        QueueSlot &qs = e->qslot[qidx];
        while (true) {
            CK(cudaEventSynchronize(e->ev_s1_done[qidx]));
            const uint32_t raw_lut  = qs.h_cnt_pinned[0];
            const uint32_t raw_q3   = qs.h_cnt_pinned[1];
            const uint32_t raw_q4   = qs.h_cnt_pinned[2];
            const uint32_t raw_q1_3 = qs.h_cnt_pinned[3];
            const uint32_t raw_q1_4 = qs.h_cnt_pinned[4];
            if ((raw_lut > LUT_CAP || raw_q3 > Q3_CAP || raw_q4 > Q4_CAP ||
                 raw_q1_3 > Q1_3_CAP || raw_q1_4 > Q1_4_CAP) && cur_cnt > 1u) {
                cur_cnt = std::max(1u, cur_cnt / 2u);
                safe_chunk = std::min(safe_chunk, cur_cnt);
                launch_s1_async(qidx, cur_start, cur_cnt);
                continue;
            }
            break;
        }
    };

    static const bool env_ps_q3 = (std::getenv("NEB_USE_PS_Q3") && std::atoi(std::getenv("NEB_USE_PS_Q3")) > 0);
    const bool use_ps_q3 = (env_ps_q3 && !e->small_l2 && e->sm_major >= 8 && s0.has_pair && s0.d_pair != nullptr && s0.avg_d5m < 13.0);
    auto is_aborted = [&]() -> bool {
        return e->h_abort_pinned && *(volatile uint32_t *)e->h_abort_pinned;
    };

    uint64_t total_eval = 0;
    uint32_t done = 0u;
    if (is_aborted()) return 0;

    // Prime chunk 0
    int cur_slot = 0;
    uint32_t cur_cnt = std::min(safe_chunk, count);
    launch_s1_async(cur_slot, start_nonce, cur_cnt);
    sync_and_fix_s1(cur_slot, start_nonce, cur_cnt);

    while (cur_cnt > 0u) {
        const QueueSlot &qs = e->qslot[cur_slot];
        const uint32_t n_lut  = std::min(qs.h_cnt_pinned[0], LUT_CAP);
        const uint32_t n_q3   = std::min(qs.h_cnt_pinned[1], Q3_CAP);
        const uint32_t n_q4   = std::min(qs.h_cnt_pinned[2], Q4_CAP);
        const uint32_t n_q1_3 = std::min(qs.h_cnt_pinned[3], Q1_3_CAP);
        const uint32_t n_q1_4 = std::min(qs.h_cnt_pinned[4], Q1_4_CAP);
        total_eval += (uint64_t)n_lut + (uint64_t)n_q3 + (uint64_t)n_q4 + (uint64_t)n_q1_3 + (uint64_t)n_q1_4;

        // Queue Stage 2 on stream_s2 FIRST (LUT sequentially on stream_s2 -> zero cross-stream events/L2 thrashing),
        // then queue S1(next_slot) on normal-priority stream AFTER S2(cur) so S1 backfills tails cleanly!
        const bool has_s2_work = (n_q3 > 0u || n_q4 > 0u || n_q1_3 > 0u || n_q1_4 > 0u);
        if (n_lut > 0u || has_s2_work) {
            if (n_lut > 0u) {
                const uint32_t lblk = (n_lut + 255u) / 256u;
                if (use_t1) {
                    if (e->small_l2) {
                        k_stage2_lut_eval<true, true, true, true><<<lblk, 256, 0, e->stream_s2>>>(
                            n_lut, s0.M, s1.M, qs.d_lut_q, s0.d_single, s0.d_pair, s1.d_single, s1.d_pair, s1.d_triple, qs.d_hits, MAX_HITS_COMB, k_one);
                    } else {
                        k_stage2_lut_eval<true, true, false, true><<<lblk, 256, 0, e->stream_s2>>>(
                            n_lut, s0.M, s1.M, qs.d_lut_q, s0.d_single, s0.d_pair, s1.d_single, s1.d_pair, s1.d_triple, qs.d_hits, MAX_HITS_COMB, k_one);
                    }
                } else if (use_p0 && use_p1) {
                    if (e->small_l2) {
                        k_stage2_lut_eval<true, true, true><<<lblk, 256, 0, e->stream_s2>>>(
                            n_lut, s0.M, s1.M, qs.d_lut_q, s0.d_single, s0.d_pair, s1.d_single, s1.d_pair, nullptr, qs.d_hits, MAX_HITS_COMB, k_one);
                    } else {
                        k_stage2_lut_eval<true, true, false><<<lblk, 256, 0, e->stream_s2>>>(
                            n_lut, s0.M, s1.M, qs.d_lut_q, s0.d_single, s0.d_pair, s1.d_single, s1.d_pair, nullptr, qs.d_hits, MAX_HITS_COMB, k_one);
                    }
                } else if (use_p1) {
                    if (e->small_l2) {
                        k_stage2_lut_eval<false, true, true><<<lblk, 256, 0, e->stream_s2>>>(
                            n_lut, s0.M, s1.M, qs.d_lut_q, s0.d_single, nullptr, s1.d_single, s1.d_pair, nullptr, qs.d_hits, MAX_HITS_COMB, k_one);
                    } else {
                        k_stage2_lut_eval<false, true, false><<<lblk, 256, 0, e->stream_s2>>>(
                            n_lut, s0.M, s1.M, qs.d_lut_q, s0.d_single, nullptr, s1.d_single, s1.d_pair, nullptr, qs.d_hits, MAX_HITS_COMB, k_one);
                    }
                } else if (use_p0) {
                    k_stage2_lut_eval<true, false, false><<<lblk, 256, 0, e->stream_s2>>>(
                        n_lut, s0.M, s1.M, qs.d_lut_q, s0.d_single, s0.d_pair, s1.d_single, nullptr, nullptr, qs.d_hits, MAX_HITS_COMB, k_one);
                } else {
                    k_stage2_lut_eval<false, false, false><<<lblk, 256, 0, e->stream_s2>>>(
                        n_lut, s0.M, s1.M, qs.d_lut_q, s0.d_single, nullptr, s1.d_single, nullptr, nullptr, qs.d_hits, MAX_HITS_COMB, k_one);
                }
                CK(cudaGetLastError());
            }
            auto calc_eblk_p6 = [&](uint32_t nq) -> uint32_t {
                const uint32_t total_batches = (nq + 31u) >> 5;
                return std::max(1u, std::min((total_batches + 7u) >> 3, (uint32_t)e->sm_count * 8u));
            };
            auto calc_eblk_leg = [&](uint32_t nq) -> uint32_t {
                const uint32_t total_batches = (nq + 31u) >> 5;
                return std::max(1u, std::min((total_batches + 7u) >> 3, (uint32_t)e->sm_count * 8u));
            };
            auto launch_p6 = [&](int k_spec, bool swap_slots, uint32_t nq, const CandJob *d_q,
                                 const SlotGpu &ev, const SlotGpu &lu, uint32_t *d_wctr) {
                const uint32_t eblk = calc_eblk_p6(nq);
                const uint32_t *d_lu_pair = (swap_slots || use_p1) ? lu.d_pair : nullptr;
                if (e->sm_major >= 8) {
                    if (k_spec == 3 && !swap_slots) {
                        if (use_t1) {
                            if (e->small_l2) {
                                k_stage2_hybrid_p6_sm120<3, true, false, true, true><<<eblk, 256, 0, e->stream_s2>>>(
                                    nq, lu.M, d_wctr, d_q, ev.d_l5d, ev.d_meta4, ev.d_l4_row, ev.d_l5in_p4, ev.d_l5in_p8,
                                    ev.d_cl6g_i8, ev.d_cl6g, lu.d_single, d_lu_pair, lu.d_triple,
                                    qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                            } else {
                                k_stage2_hybrid_p6_sm120<3, true, false, false, true><<<eblk, 256, 0, e->stream_s2>>>(
                                    nq, lu.M, d_wctr, d_q, ev.d_l5d, ev.d_meta4, ev.d_l4_row, ev.d_l5in_p4, ev.d_l5in_p8,
                                    ev.d_cl6g_i8, ev.d_cl6g, lu.d_single, d_lu_pair, lu.d_triple,
                                    qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                            }
                        } else if (use_ps_q3) {
                            k_stage2_pair_single_k3_sm120<true, false><<<eblk, 256, 0, e->stream_s2>>>(
                                nq, ev.M, lu.M, d_wctr, d_q, ev.d_pair, ev.d_d5m, ev.d_l5d,
                                ev.d_l5in_p4, ev.d_cl6_meta, ev.d_cl6g_i8, ev.d_cl6g,
                                lu.d_single, d_lu_pair, qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                        } else if (e->small_l2) {
                            k_stage2_hybrid_p6_sm120<3, true, false, true><<<eblk, 256, 0, e->stream_s2>>>(
                                nq, lu.M, d_wctr, d_q, ev.d_l5d, ev.d_meta4, ev.d_l4_row, ev.d_l5in_p4, ev.d_l5in_p8,
                                ev.d_cl6g_i8, ev.d_cl6g, lu.d_single, d_lu_pair, nullptr,
                                qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                        } else {
                            k_stage2_hybrid_p6_sm120<3, true, false, false><<<eblk, 256, 0, e->stream_s2>>>(
                                nq, lu.M, d_wctr, d_q, ev.d_l5d, ev.d_meta4, ev.d_l4_row, ev.d_l5in_p4, ev.d_l5in_p8,
                                ev.d_cl6g_i8, ev.d_cl6g, lu.d_single, d_lu_pair, nullptr,
                                qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                        }
                    } else if (k_spec == 4 && !swap_slots) {
                        if (use_t1) {
                            if (e->small_l2) {
                                k_stage2_hybrid_p6_sm120<4, true, false, true, true><<<eblk, 256, 0, e->stream_s2>>>(
                                    nq, lu.M, d_wctr, d_q, ev.d_l5d, ev.d_meta4, ev.d_l4_row, ev.d_l5in_p4, ev.d_l5in_p8,
                                    ev.d_cl6g_i8, ev.d_cl6g, lu.d_single, d_lu_pair, lu.d_triple,
                                    qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                            } else {
                                k_stage2_hybrid_p6_sm120<4, true, false, false, true><<<eblk, 256, 0, e->stream_s2>>>(
                                    nq, lu.M, d_wctr, d_q, ev.d_l5d, ev.d_meta4, ev.d_l4_row, ev.d_l5in_p4, ev.d_l5in_p8,
                                    ev.d_cl6g_i8, ev.d_cl6g, lu.d_single, d_lu_pair, lu.d_triple,
                                    qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                            }
                        } else if (e->small_l2) {
                            k_stage2_hybrid_p6_sm120<4, true, false, true><<<eblk, 256, 0, e->stream_s2>>>(
                                nq, lu.M, d_wctr, d_q, ev.d_l5d, ev.d_meta4, ev.d_l4_row, ev.d_l5in_p4, ev.d_l5in_p8,
                                ev.d_cl6g_i8, ev.d_cl6g, lu.d_single, d_lu_pair, nullptr,
                                qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                        } else {
                            k_stage2_hybrid_p6_sm120<4, true, false, false><<<eblk, 256, 0, e->stream_s2>>>(
                                nq, lu.M, d_wctr, d_q, ev.d_l5d, ev.d_meta4, ev.d_l4_row, ev.d_l5in_p4, ev.d_l5in_p8,
                                ev.d_cl6g_i8, ev.d_cl6g, lu.d_single, d_lu_pair, nullptr,
                                qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                        }
                    } else if (k_spec == 3 && swap_slots) {
                        if (e->small_l2) {
                            k_stage2_hybrid_p6_sm120<3, true, true, true><<<eblk, 256, 0, e->stream_s2>>>(
                                nq, lu.M, d_wctr, d_q, ev.d_l5d, ev.d_meta4, ev.d_l4_row, ev.d_l5in_p4, ev.d_l5in_p8,
                                ev.d_cl6g_i8, ev.d_cl6g, lu.d_single, d_lu_pair, nullptr,
                                qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                        } else {
                            k_stage2_hybrid_p6_sm120<3, true, true, false><<<eblk, 256, 0, e->stream_s2>>>(
                                nq, lu.M, d_wctr, d_q, ev.d_l5d, ev.d_meta4, ev.d_l4_row, ev.d_l5in_p4, ev.d_l5in_p8,
                                ev.d_cl6g_i8, ev.d_cl6g, lu.d_single, d_lu_pair, nullptr,
                                qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                        }
                    } else {
                        if (e->small_l2) {
                            k_stage2_hybrid_p6_sm120<4, true, true, true><<<eblk, 256, 0, e->stream_s2>>>(
                                nq, lu.M, d_wctr, d_q, ev.d_l5d, ev.d_meta4, ev.d_l4_row, ev.d_l5in_p4, ev.d_l5in_p8,
                                ev.d_cl6g_i8, ev.d_cl6g, lu.d_single, d_lu_pair, nullptr,
                                qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                        } else {
                            k_stage2_hybrid_p6_sm120<4, true, true, false><<<eblk, 256, 0, e->stream_s2>>>(
                                nq, lu.M, d_wctr, d_q, ev.d_l5d, ev.d_meta4, ev.d_l4_row, ev.d_l5in_p4, ev.d_l5in_p8,
                                ev.d_cl6g_i8, ev.d_cl6g, lu.d_single, d_lu_pair, nullptr,
                                qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                        }
                    }
                } else {
                    if (k_spec == 3 && !swap_slots) {
                        if (use_t1) {
                            k_stage2_hybrid_p6_sm75<3, true, false, true><<<eblk, 256, 0, e->stream_s2>>>(
                                nq, lu.M, d_wctr, d_q, ev.d_l5d, ev.d_meta4, ev.d_l4_row, ev.d_l5in_p8,
                                ev.d_cl6g_i8, ev.d_cl6g, lu.d_single, d_lu_pair, lu.d_triple,
                                qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                        } else {
                            k_stage2_hybrid_p6_sm75<3, true, false><<<eblk, 256, 0, e->stream_s2>>>(
                                nq, lu.M, d_wctr, d_q, ev.d_l5d, ev.d_meta4, ev.d_l4_row, ev.d_l5in_p8,
                                ev.d_cl6g_i8, ev.d_cl6g, lu.d_single, d_lu_pair, nullptr,
                                qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                        }
                    } else if (k_spec == 4 && !swap_slots) {
                        if (use_t1) {
                            k_stage2_hybrid_p6_sm75<4, true, false, true><<<eblk, 256, 0, e->stream_s2>>>(
                                nq, lu.M, d_wctr, d_q, ev.d_l5d, ev.d_meta4, ev.d_l4_row, ev.d_l5in_p8,
                                ev.d_cl6g_i8, ev.d_cl6g, lu.d_single, d_lu_pair, lu.d_triple,
                                qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                        } else {
                            k_stage2_hybrid_p6_sm75<4, true, false><<<eblk, 256, 0, e->stream_s2>>>(
                                nq, lu.M, d_wctr, d_q, ev.d_l5d, ev.d_meta4, ev.d_l4_row, ev.d_l5in_p8,
                                ev.d_cl6g_i8, ev.d_cl6g, lu.d_single, d_lu_pair, nullptr,
                                qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                        }
                    } else if (k_spec == 3 && swap_slots) {
                        k_stage2_hybrid_p6_sm75<3, true, true><<<eblk, 256, 0, e->stream_s2>>>(
                            nq, lu.M, d_wctr, d_q, ev.d_l5d, ev.d_meta4, ev.d_l4_row, ev.d_l5in_p8,
                            ev.d_cl6g_i8, ev.d_cl6g, lu.d_single, d_lu_pair, nullptr,
                            qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                    } else {
                        k_stage2_hybrid_p6_sm75<4, true, true><<<eblk, 256, 0, e->stream_s2>>>(
                            nq, lu.M, d_wctr, d_q, ev.d_l5d, ev.d_meta4, ev.d_l4_row, ev.d_l5in_p8,
                            ev.d_cl6g_i8, ev.d_cl6g, lu.d_single, d_lu_pair, nullptr,
                            qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                    }
                }
            };

            if (n_q3 > 0u) {
                if (st == COMB_IE3_M0_LUT3) {
                    const uint32_t eblk = (n_q3 + 255u) / 256u;
                    if (e->small_l2) {
                        k_stage2_ie3_m0_thread<true><<<eblk, 256, 0, e->stream_s2>>>(
                            n_q3, s0.M, s1.M, qs.d_eval0_q3, s0.d_single, s0.d_pair,
                            s0.d_cl6m, s0.d_cl6g_i8, s0.d_cl6g,
                            s1.d_single, s1.d_pair, s1.d_triple,
                            qs.d_hits, MAX_HITS_COMB, k_one);
                    } else {
                        k_stage2_ie3_m0_thread<false><<<eblk, 256, 0, e->stream_s2>>>(
                            n_q3, s0.M, s1.M, qs.d_eval0_q3, s0.d_single, s0.d_pair,
                            s0.d_cl6m, s0.d_cl6g_i8, s0.d_cl6g,
                            s1.d_single, s1.d_pair, s1.d_triple,
                            qs.d_hits, MAX_HITS_COMB, k_one);
                    }
                } else if (st == COMB_HYBRID_K3_K2) {
                    const uint32_t eblk = calc_eblk_leg(n_q3);
                    if (e->small_l2) {
                        k_stage2_ie2_k3_warp<true><<<eblk, 256, 0, e->stream_s2>>>(
                            n_q3, s0.M, s1.M, qs.d_eval0_q3,
                            s0.d_single, s0.d_pair, s0.d_d5m, s0.d_l5d, s0.d_l5in_p4, s0.d_l5in_p8, s0.d_cl6m, s0.d_cl6g_i8, s0.d_cl6g,
                            s1.d_single, s1.d_pair, qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                    } else {
                        k_stage2_ie2_k3_warp<false><<<eblk, 256, 0, e->stream_s2>>>(
                            n_q3, s0.M, s1.M, qs.d_eval0_q3,
                            s0.d_single, s0.d_pair, s0.d_d5m, s0.d_l5d, s0.d_l5in_p4, s0.d_l5in_p8, s0.d_cl6m, s0.d_cl6g_i8, s0.d_cl6g,
                            s1.d_single, s1.d_pair, qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                    }
                } else {
                    launch_p6(3, false, n_q3, qs.d_eval0_q3, s0, s1, &qs.d_q_cnts[6]);
                }
                CK(cudaGetLastError());
            }
            if (n_q4 > 0u) {
                if (s1_mode == S1_FALLBACK_K4) {
                    const uint32_t eblk = calc_eblk_leg(n_q4);
                    if (use_p1) {
                        if (e->small_l2) {
                            k_stage2_hybrid_k4_warp<true, true><<<eblk, 256, 0, e->stream_s2>>>(
                                n_q4, s1.M, qs.d_eval0_q4, s0.d_l5d, s0.d_l5in_p4, s0.d_l5in_p8, s0.d_cl6_meta, s0.d_cl6g_i8, s0.d_cl6g,
                                s1.d_single, s1.d_pair, qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                        } else {
                            k_stage2_hybrid_k4_warp<true, false><<<eblk, 256, 0, e->stream_s2>>>(
                                n_q4, s1.M, qs.d_eval0_q4, s0.d_l5d, s0.d_l5in_p4, s0.d_l5in_p8, s0.d_cl6_meta, s0.d_cl6g_i8, s0.d_cl6g,
                                s1.d_single, s1.d_pair, qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                        }
                    } else {
                        if (e->small_l2) {
                            k_stage2_hybrid_k4_warp<false, true><<<eblk, 256, 0, e->stream_s2>>>(
                                n_q4, s1.M, qs.d_eval0_q4, s0.d_l5d, s0.d_l5in_p4, s0.d_l5in_p8, s0.d_cl6_meta, s0.d_cl6g_i8, s0.d_cl6g,
                                s1.d_single, nullptr, qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                        } else {
                            k_stage2_hybrid_k4_warp<false, false><<<eblk, 256, 0, e->stream_s2>>>(
                                n_q4, s1.M, qs.d_eval0_q4, s0.d_l5d, s0.d_l5in_p4, s0.d_l5in_p8, s0.d_cl6_meta, s0.d_cl6g_i8, s0.d_cl6g,
                                s1.d_single, nullptr, qs.d_hits, MAX_HITS_COMB, k_one, e->d_abort);
                        }
                    }
                } else {
                    launch_p6(4, false, n_q4, qs.d_eval0_q4, s0, s1, &qs.d_q_cnts[7]);
                }
                CK(cudaGetLastError());
            }
            if (n_q1_3 > 0u) {
                launch_p6(3, true, n_q1_3, qs.d_eval1_q3, s1, s0, &qs.d_q_cnts[8]);
                CK(cudaGetLastError());
            }
            if (n_q1_4 > 0u) {
                launch_p6(4, true, n_q1_4, qs.d_eval1_q4, s1, s0, &qs.d_q_cnts[9]);
                CK(cudaGetLastError());
            }
        }

        const uint32_t next_start_off = done + cur_cnt;
        const bool has_next = (next_start_off < count) && !is_aborted();
        const int next_slot = cur_slot ^ 1;
        uint32_t next_cnt = 0u;
        if (has_next) {
            next_cnt = std::min(safe_chunk, count - next_start_off);
            launch_s1_async(next_slot, start_nonce + next_start_off, next_cnt);
        }

        // Check Stage-1 (k0+k1==0) OR Stage-2 hits in qs.d_hits (even if n_lut==0 && !has_s2_work!)
        CK(cudaMemcpyAsync(e->h_hits_pinned, qs.d_hits, sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream_s2));
        CK(cudaStreamSynchronize(e->stream_s2));
        uint32_t nh = std::min(e->h_hits_pinned[0], MAX_HITS_COMB);
        if (nh > 0u) {
            CK(cudaMemcpyAsync(e->h_hits_pinned + 1, qs.d_hits + 1, nh * sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream_s2));
            CK(cudaStreamSynchronize(e->stream_s2));
            for (uint32_t hi = 0; hi < nh; ++hi) hits_out.push_back(e->h_hits_pinned[1u + hi]);
        }
        done += cur_cnt;
        if (!has_next) break;
        sync_and_fix_s1(next_slot, start_nonce + done, next_cnt);
        cur_slot = next_slot;
        cur_cnt  = next_cnt;
    }

    if (out_evaluated) *out_evaluated = total_eval;
    return done;
}

// ============================================================================
// 100% Bit-Exact CPU Reference Verification (SilasEigen/neb v1.1.0 pow/ref)
// ============================================================================
static bool le256_admits(const uint8_t ticket[32], const uint8_t target_le[32]) {
    for (int i = 31; i >= 0; --i) {
        if (ticket[i] != target_le[i]) return ticket[i] < target_le[i];
    }
    return true;
}

static bool lookup_slot_model_locked(const SlotGpu &sg, const uint8_t wh[32], neb2_model &out) {
    if (sg.valid && memcmp(sg.weights_hash, wh, 32) == 0) {
        out = sg.model;
        return true;
    }
    for (const auto &ent : sg.model_hist) {
        if (memcmp(ent.wh.data(), wh, 32) == 0) {
            out = ent.model;
            return true;
        }
    }
    return false;
}

bool comb_verify_cpu_combined(
    CombinedEngine *e,
    const uint8_t wh0[32],
    const uint8_t wh1[32],
    const uint8_t header80[80],
    uint32_t nonce,
    const uint8_t target_le[32],
    uint8_t ticket_out[32])
{
    if (!e) return false;
    neb2_model m0, m1;
    {
        std::lock_guard<std::mutex> lk(e->snap_mu);
        if (!lookup_slot_model_locked(e->s[0], wh0, m0)) return false;
        if (!lookup_slot_model_locked(e->s[1], wh1, m1)) return false;
    }
    uint8_t h[80];
    memcpy(h, header80, 80);
    h[76] = (uint8_t)(nonce & 0xFFu);
    h[77] = (uint8_t)((nonce >> 8) & 0xFFu);
    h[78] = (uint8_t)((nonce >> 16) & 0xFFu);
    h[79] = (uint8_t)((nonce >> 24) & 0xFFu);
    uint8_t key[32];
    blake3_hash(h, 80, key);

    CombDsCtx c0{e->s[0].vals.data(), e->s[0].labs.data()};
    CombDsCtx c1{e->s[1].vals.data(), e->s[1].labs.data()};
    neb2_dataset ds0{e->s[0].N, comb_ds_get, &c0};
    neb2_dataset ds1{e->s[1].N, comb_ds_get, &c1};

    int32_t g[NEB2_MAX_WEIGHTS];
    uint8_t digests[64];
    if (neb2_share_eval_slot(&m0, &ds0, key, 0, g, digests + 0,  nullptr, nullptr) != 0) return false;
    if (neb2_share_eval_slot(&m1, &ds1, key, 1, g, digests + 32, nullptr, nullptr) != 0) return false;
    neb_combined_ticket(digests, 2, key, ticket_out);
    return le256_admits(ticket_out, target_le);
}

bool comb_verify_cpu_single(
    CombinedEngine *e,
    int slot,
    const uint8_t wh[32],
    const uint8_t header80[80],
    uint32_t nonce,
    const uint8_t target_le[32],
    uint8_t ticket_out[32])
{
    if (!e || (slot != 0 && slot != 1)) return false;
    neb2_model m;
    {
        std::lock_guard<std::mutex> lk(e->snap_mu);
        if (!lookup_slot_model_locked(e->s[slot], wh, m)) return false;
    }
    uint8_t h[80];
    memcpy(h, header80, 80);
    h[76] = (uint8_t)(nonce & 0xFFu);
    h[77] = (uint8_t)((nonce >> 8) & 0xFFu);
    h[78] = (uint8_t)((nonce >> 16) & 0xFFu);
    h[79] = (uint8_t)((nonce >> 24) & 0xFFu);
    uint8_t key[32];
    blake3_hash(h, 80, key);

    CombDsCtx ctx{e->s[slot].vals.data(), e->s[slot].labs.data()};
    neb2_dataset ds{e->s[slot].N, comb_ds_get, &ctx};
    int32_t g[NEB2_MAX_WEIGHTS];
    uint8_t dig[32];
    if (neb2_share_eval(&m, &ds, key, g, dig, ticket_out, nullptr, nullptr) != 0) return false;
    return le256_admits(ticket_out, target_le);
}

// ============================================================================
// Built-in Bit-Exact Parity Self-Tests
// ============================================================================
static inline uint32_t host_popc32(uint32_t x) {
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    return (((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24;
}

bool comb_verify_slot_grad_parity(CombinedEngine *e, int slot, const uint8_t packed_weights[13000]) {
    if (!e || (slot != 0 && slot != 1) || !e->s[slot].valid) return false;
    const SlotGpu &sg = e->s[slot];
    const uint32_t N = sg.N, M = sg.M;

    std::vector<uint32_t> g_bits(sg.act_words);
    std::vector<uint8_t>  g_bytes(N);
    std::vector<uint16_t> g_aid(N);
    std::vector<uint32_t> g_single((size_t)M * 8u);
    std::vector<uint32_t> g_d5m((size_t)M);
    std::vector<uint32_t> g_cl6_meta((size_t)M);
    std::vector<int8_t>   g_l5d((size_t)M * 32u);
    std::vector<uint32_t> g_l5in4((size_t)M * 192u);
    std::vector<uint32_t> g_l5in8((size_t)M * 96u);
    std::vector<uint32_t> g_cl6m((size_t)M * 45u);
    std::vector<int8_t>   g_cl6i8((size_t)M * CL6_STRIDE);
    std::vector<int16_t>  g_cl6g((size_t)M * CL6_STRIDE);

    CK(cudaSetDevice(e->gpu_id));
    CK(cudaMemcpy(g_bits.data(),   sg.d_act_bits,  (size_t)sg.act_words * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_bytes.data(),  sg.d_act_bytes, (size_t)N,                 cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_aid.data(),    sg.d_aid,       (size_t)N * 2u,            cudaMemcpyDeviceToHost));
    if (M > 0) {
        CK(cudaMemcpy(g_single.data(),   sg.d_single,   (size_t)M * 8u * 4u,         cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_d5m.data(),      sg.d_d5m,      (size_t)M * 4u,              cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_cl6_meta.data(), sg.d_cl6_meta, (size_t)M * 4u,              cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_l5d.data(),      sg.d_l5d,      (size_t)M * 32u,             cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_l5in4.data(),    sg.d_l5in_p4,  (size_t)M * 192u * 4u,       cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_l5in8.data(),    sg.d_l5in_p8,  (size_t)M * 96u * 4u,        cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_cl6m.data(),     sg.d_cl6m,     (size_t)M * 45u * 4u,        cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_cl6i8.data(),    sg.d_cl6g_i8,  (size_t)M * CL6_STRIDE,      cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_cl6g.data(),     sg.d_cl6g,     (size_t)M * CL6_STRIDE * 2u, cudaMemcpyDeviceToHost));
    }

    neb2_model mod;
    memset(&mod, 0, sizeof(mod));
    mod.arch = NEB2_KEP1;
    for (int j = 0; j < 13000; ++j) {
        uint8_t b = packed_weights[j];
        mod.w[2 * j]     = (int8_t)(((b & 15) ^ 8) - 8);
        mod.w[2 * j + 1] = (int8_t)((((b >> 4) & 15) ^ 8) - 8);
    }
    const neb2_arch *A = neb2_arch_get(NEB2_KEP1);
    int32_t g[NEB2_MAX_WEIGHTS];
    int8_t fac[2 * NEB2_MAX_WEIGHTS];

    uint32_t cpu_M = 0, mismatches = 0;
    for (uint32_t sid = 0; sid < N; ++sid) {
        neb2_sample_grad(&mod, sg.vals.data() + (size_t)sid * 784u, sg.labs[sid], g, fac);
        bool nz = false;
        for (int k = 0; k < 26000; ++k) if (g[k] != 0) { nz = true; break; }
        bool gpu_nz = ((g_bits[sid >> 5] >> (sid & 31u)) & 1u) != 0u;
        if (nz) cpu_M++;
        if (nz != gpu_nz || (uint8_t)(nz ? 1u : 0u) != g_bytes[sid]) { mismatches++; continue; }
        if (!nz) {
            if (g_aid[sid] != 0xFFFFu) mismatches++;
            continue;
        }
        uint16_t aid = g_aid[sid];
        if (aid >= M) { mismatches++; continue; }

        uint32_t Ds[8] = {0};
        for (int l = 0; l < A->nlayers; ++l) {
            uint32_t base = 7919u * (uint32_t)(l + 1);
            int off = A->l[l].w_off;
            for (int j = 0; j < A->l[l].nw; ++j)
                Ds[j & 7] += (uint32_t)neb_clip256(g[off + j]) ^ ((uint32_t)j + base);
        }
        if (memcmp(Ds, &g_single[(size_t)aid * 8u], 32) != 0) mismatches++;
        if (memcmp(fac, &g_l5d[(size_t)aid * 32u], 32) != 0) mismatches++;
        uint32_t d5m_ref = 0u;
        for (int o = 0; o < 32; ++o) if (fac[o] != 0) d5m_ref |= (1u << o);
        if (d5m_ref != g_d5m[aid]) mismatches++;
        for (int grp = 0; grp < 6; ++grp) {
            for (int ln = 0; ln < 32; ++ln) {
                int qb = 32 + grp * 128 + ln;
                uint32_t p4 = ((uint32_t)(uint8_t)fac[qb])
                            | ((uint32_t)(uint8_t)fac[qb + 32] << 8)
                            | ((uint32_t)(uint8_t)fac[qb + 64] << 16)
                            | ((uint32_t)(uint8_t)fac[qb + 96] << 24);
                if (p4 != g_l5in4[(size_t)aid * 192u + c_l5in_p4_off((uint32_t)grp, (uint32_t)ln)]) mismatches++;
            }
        }
        for (int grp = 0; grp < 3; ++grp) {
            for (int ln = 0; ln < 32; ++ln) {
                int qb = 32 + grp * 256 + ln;
                uint32_t p8 =  ((uint32_t)((int32_t)fac[qb +   0] + 8) & 0xFu)
                            | (((uint32_t)((int32_t)fac[qb + 128] + 8) & 0xFu) << 4)
                            | (((uint32_t)((int32_t)fac[qb +  32] + 8) & 0xFu) << 8)
                            | (((uint32_t)((int32_t)fac[qb + 160] + 8) & 0xFu) << 12)
                            | (((uint32_t)((int32_t)fac[qb +  64] + 8) & 0xFu) << 16)
                            | (((uint32_t)((int32_t)fac[qb + 192] + 8) & 0xFu) << 20)
                            | (((uint32_t)((int32_t)fac[qb +  96] + 8) & 0xFu) << 24)
                            | (((uint32_t)((int32_t)fac[qb + 224] + 8) & 0xFu) << 28);
                if (p8 != g_l5in8[(size_t)aid * 96u + c_l5in_p8_off((uint32_t)grp, (uint32_t)ln)]) mismatches++;
            }
        }
        uint32_t ovf_ref = 0u, max_abs_ref = 0u;
        for (int w = 0; w < 45; ++w) {
            uint32_t bm_ref = 0u;
            for (int bit = 0; bit < 32; ++bit) {
                int c = w * 32 + bit;
                if (c >= 1424) break;
                int gi = (c < 1360) ? c : (25936 + (c - 1360));
                int16_t v = (int16_t)g[gi];
                bool fit8 = (v >= -127 && v <= 127);
                int8_t  v8 = fit8 ? (int8_t)v : (int8_t)(-128);
                if (!fit8) ovf_ref |= (1u << (c >> 7));
                uint32_t av = (uint32_t)(v < 0 ? -(int32_t)v : (int32_t)v);
                if (av > max_abs_ref) max_abs_ref = av;
                if (v != g_cl6g[(size_t)aid * CL6_STRIDE + c]) mismatches++;
                if (v8 != g_cl6i8[(size_t)aid * CL6_STRIDE + c]) mismatches++;
                if (g[gi] != 0) bm_ref |= (1u << bit);
            }
            if (bm_ref != g_cl6m[(size_t)aid * 45u + w]) mismatches++;
        }
        const uint32_t meta_ref = ovf_ref | ((max_abs_ref < 255u ? max_abs_ref : 255u) << 16);
        if (meta_ref != g_cl6_meta[aid]) mismatches++;
        for (uint32_t c = 1424u; c < CL6_STRIDE; ++c) {
            if (g_cl6g[(size_t)aid * CL6_STRIDE + c] != 0 || g_cl6i8[(size_t)aid * CL6_STRIDE + c] != 0) mismatches++;
        }
    }
    if (cpu_M != M) mismatches++;
    printf("[PARITY-GRAD] Slot %d (N=%u, M_cpu=%u, M_gpu=%u): mismatches=%u\n",
           slot, N, cpu_M, M, mismatches);
    fflush(stdout);
    return mismatches == 0;
}

bool comb_verify_strategy_parity(
    CombinedEngine *e,
    CombinedStrategy strategy,
    const uint8_t header80[80],
    uint32_t start_nonce,
    uint32_t count,
    uint32_t *out_checked_eval,
    uint32_t *out_hits)
{
    if (!e || !e->s[0].valid || !e->s[1].valid) return false;
    // Set target so ~50% of evaluated nonces hit (top byte 0x7F -> catches both false positives AND false negatives!)
    uint8_t target_le[32];
    memset(target_le, 0xFF, 32);
    target_le[31] = 0x7Fu;

    comb_set_abort(e, 0u);
    comb_set_job(e, header80, target_le);
    std::vector<uint32_t> gpu_hits;
    uint64_t gpu_eval = 0;
    comb_mine_batch(e, strategy, start_nonce, count, gpu_hits, &gpu_eval);
    std::sort(gpu_hits.begin(), gpu_hits.end());

    // Mirror exact strategy fallback from comb_mine_batch
    CombinedStrategy eff_st = comb_resolve_strategy(e, strategy);
    if (eff_st != COMB_HONEST && e->s[1].M > 8191u) eff_st = COMB_HONEST;
    const bool has_p0 = (e->s[0].M <= MAX_M_PAIR);
    const bool has_p1 = (e->s[1].M <= MAX_M_PAIR);
    if (eff_st == COMB_CROSS_L      && (!has_p0 || !has_p1)) eff_st = has_p1 ? COMB_HYBRID_K4_K2 : COMB_HYBRID_K4_K1;
    if (eff_st == COMB_HYBRID_K2_K4 && (!has_p0 || !has_p1)) eff_st = has_p1 ? COMB_HYBRID_K4_K2 : COMB_LUT_K1_K1;
    if (eff_st == COMB_HYBRID_K4_K2 && !has_p1) eff_st = COMB_HYBRID_K4_K1;
    if (eff_st == COMB_HYBRID_K3_K2 && (!has_p0 || !has_p1)) eff_st = has_p1 ? COMB_HYBRID_K4_K2 : COMB_HYBRID_K4_K1;
    if (eff_st == COMB_LUT_K2_K2    && (!has_p0 || !has_p1)) eff_st = COMB_LUT_K1_K1;
    const uint32_t r1_lim = e->s[1].has_triple ? e->s[1].R1_triple : comb_calc_triple_R1(e, e->s[1].M);
    if (eff_st == COMB_LUT_K2_K3 && (!has_p0 || !has_p1)) {
        eff_st = has_p1 ? COMB_HYBRID_K4_K2 : COMB_HYBRID_K4_K1;
    } else if (eff_st == COMB_LUT_K2_K3 && r1_lim < 3u) {
        eff_st = COMB_LUT_K2_K2;
    }
    if (eff_st == COMB_IE3_M0_LUT3 && (!has_p0 || !has_p1)) {
        eff_st = has_p1 ? COMB_HYBRID_K4_K2 : COMB_HYBRID_K4_K1;
    } else if (eff_st == COMB_IE3_M0_LUT3 && r1_lim < 3u) {
        eff_st = COMB_LUT_K2_K2;
    }
    if ((eff_st == COMB_HYBRID_K3_K3 || eff_st == COMB_HYBRID_K4_K3 || eff_st == COMB_CROSS_43) && (!has_p0 || !has_p1 || r1_lim < 3u)) {
        eff_st = (has_p0 && has_p1) ? COMB_CROSS_L : (has_p1 ? COMB_HYBRID_K4_K2 : COMB_HYBRID_K4_K1);
    }

    // Compute exact CPU reference hits (for sparse modes, filter by exact same (k0, k1, m_all3, c<R1) predicate!)
    int K0_max = 16, K1_max = 16;
    bool use_m3_filter = false;
    bool use_ov_filter = false;
    bool use_t1_filter = false;
    uint32_t m3_max = 32u, m3_ov_max = 32u, m4_ov_max = 32u;
    if (eff_st == COMB_HYBRID_K4_K2)      { K0_max = 4; K1_max = 2; }
    else if (eff_st == COMB_HYBRID_K3_K2) { K0_max = 3; K1_max = 2; use_m3_filter = true; m3_max = (uint32_t)comb_resolve_ie2_m3_max(e); }
    else if (eff_st == COMB_HYBRID_K4_K1) { K0_max = 4; K1_max = 1; }
    else if (eff_st == COMB_LUT_K2_K2)    { K0_max = 2; K1_max = 2; }
    else if (eff_st == COMB_LUT_K2_K3)    { K0_max = 2; K1_max = 3; use_t1_filter = true; }
    else if (eff_st == COMB_HYBRID_K3_K3) {
        K0_max = 3; K1_max = 3; use_t1_filter = true; use_ov_filter = true;
        int o3 = 32, o4 = 32; comb_resolve_hybrid_ov_limits(e, eff_st, &o3, &o4);
        m3_ov_max = (uint32_t)o3;
    }
    else if (eff_st == COMB_HYBRID_K4_K3 || eff_st == COMB_CROSS_43) {
        K0_max = 4; K1_max = (eff_st == COMB_CROSS_43) ? 4 : 3; use_t1_filter = true; use_ov_filter = true;
        int o3 = 32, o4 = 32; comb_resolve_hybrid_ov_limits(e, eff_st, &o3, &o4);
        m3_ov_max = (uint32_t)o3; m4_ov_max = (uint32_t)o4;
    }
    else if (eff_st == COMB_IE3_M0_LUT3)  { K0_max = 3; K1_max = 3; use_m3_filter = true; m3_max = 0u; use_t1_filter = true; }
    else if (eff_st == COMB_LUT_K1_K1)    { K0_max = 1; K1_max = 1; }
    else if (eff_st == COMB_HYBRID_K2_K4) { K0_max = 2; K1_max = 4; }

    // Fetch GPU active bitmaps + aid0 + aid1 + d_d5m (already verified 100% parity against CPU)
    std::vector<uint32_t> bits0(e->s[0].act_words), bits1(e->s[1].act_words);
    std::vector<uint16_t> aid0(e->s[0].N), aid1(e->s[1].N);
    std::vector<uint32_t> d5m0(e->s[0].M);
    CK(cudaMemcpy(bits0.data(), e->s[0].d_act_bits, bits0.size() * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(bits1.data(), e->s[1].d_act_bits, bits1.size() * 4u, cudaMemcpyDeviceToHost));
    if (use_m3_filter || use_ov_filter) {
        CK(cudaMemcpy(aid0.data(), e->s[0].d_aid, aid0.size() * 2u, cudaMemcpyDeviceToHost));
        if (e->s[0].M > 0) CK(cudaMemcpy(d5m0.data(), e->s[0].d_d5m, d5m0.size() * 4u, cudaMemcpyDeviceToHost));
    }
    if (use_t1_filter) {
        CK(cudaMemcpy(aid1.data(), e->s[1].d_aid, aid1.size() * 2u, cudaMemcpyDeviceToHost));
    }

    std::vector<uint32_t> cpu_hits;
    uint32_t cpu_eval = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t nonce = start_nonce + i;
        uint8_t h[80];
        memcpy(h, header80, 80);
        h[76] = (uint8_t)(nonce & 0xFFu);
        h[77] = (uint8_t)((nonce >> 8) & 0xFFu);
        h[78] = (uint8_t)((nonce >> 16) & 0xFFu);
        h[79] = (uint8_t)((nonce >> 24) & 0xFFu);
        uint8_t key[32];
        blake3_hash(h, 80, key);

        if (eff_st == COMB_CROSS_L || eff_st == COMB_CROSS_43 || K0_max < 16 || K1_max < 16) {
            uint32_t idx0[16], idx1[16];
            neb_slot_indices(key, 0, e->s[0].N, idx0);
            neb_slot_indices(key, 1, e->s[1].N, idx1);
            int k0 = 0, k1 = 0;
            uint32_t r0[4] = {0u, 0u, 0u, 0u}, r1[3] = {0u, 0u, 0u};
            for (int j = 0; j < 16; ++j) {
                if ((bits0[idx0[j] >> 5] >> (idx0[j] & 31u)) & 1u) {
                    if (k0 < 4) r0[k0] = idx0[j];
                    k0++;
                }
                if ((bits1[idx1[j] >> 5] >> (idx1[j] & 31u)) & 1u) {
                    if (k1 < 3) r1[k1] = idx1[j];
                    k1++;
                }
            }
            if (eff_st == COMB_CROSS_L) {
                if (!((k0 <= 4 && k1 <= 2) || (k0 <= 2 && k1 <= 4))) continue;
            } else if (eff_st == COMB_CROSS_43) {
                bool t1_cov = (k1 <= 2);
                if (k1 == 3) {
                    uint32_t c0 = aid1[r1[0]], c1 = aid1[r1[1]], c2 = aid1[r1[2]];
                    if (c0 > c1) std::swap(c0, c1);
                    if (c1 > c2) std::swap(c1, c2);
                    if (c0 > c1) std::swap(c0, c1);
                    t1_cov = (c2 < r1_lim && c0 != c1 && c1 != c2);
                }
                if (!((k0 <= 2 && k1 <= 4) || (k0 <= 4 && t1_cov))) continue;
            } else {
                if (k0 > K0_max || k1 > K1_max) continue;
            }
            if (use_m3_filter && k0 == 3) {
                uint32_t m_all3 = d5m0[aid0[r0[0]]] & d5m0[aid0[r0[1]]] & d5m0[aid0[r0[2]]];
                if (host_popc32(m_all3) > m3_max) continue;
            }
            if (use_ov_filter && k0 == 3 && m3_ov_max < 32u) {
                const uint32_t d0 = d5m0[aid0[r0[0]]], d1 = d5m0[aid0[r0[1]]], d2 = d5m0[aid0[r0[2]]];
                const uint32_t m_ov = (d0 & d1) | (d0 & d2) | (d1 & d2);
                if (host_popc32(m_ov) > m3_ov_max) continue;
            }
            if (use_ov_filter && k0 == 4 && m4_ov_max < 32u) {
                const uint32_t d0 = d5m0[aid0[r0[0]]], d1 = d5m0[aid0[r0[1]]], d2 = d5m0[aid0[r0[2]]], d3 = d5m0[aid0[r0[3]]];
                const uint32_t p0 = d0 ^ d1, a0 = d0 & d1;
                const uint32_t p1 = d2 ^ d3, a1 = d2 & d3;
                const uint32_t m_ov = a0 | a1 | (p0 & p1);
                if (host_popc32(m_ov) > m4_ov_max) continue;
            }
            if (eff_st != COMB_CROSS_43 && use_t1_filter && k1 == 3) {
                uint32_t c0 = aid1[r1[0]], c1 = aid1[r1[1]], c2 = aid1[r1[2]];
                if (c0 > c1) std::swap(c0, c1);
                if (c1 > c2) std::swap(c1, c2);
                if (c0 > c1) std::swap(c0, c1);
                if (c2 >= r1_lim || c0 == c1 || c1 == c2) continue;
            }
        }
        cpu_eval++;
        uint8_t tkt[32];
        if (comb_verify_cpu_combined(e, e->s[0].weights_hash, e->s[1].weights_hash, header80, nonce, target_le, tkt)) {
            cpu_hits.push_back(nonce);
        }
    }

    bool ok = (gpu_eval == cpu_eval) && (gpu_hits == cpu_hits);
    if (out_checked_eval) *out_checked_eval = cpu_eval;
    if (out_hits) *out_hits = (uint32_t)cpu_hits.size();
    printf("[PARITY-%-8s] scanned=%u | eval gpu=%llu cpu=%u | hits gpu=%zu cpu=%zu | %s\n",
           comb_strategy_name(strategy), count,
           (unsigned long long)gpu_eval, cpu_eval, gpu_hits.size(), cpu_hits.size(),
           ok ? "PASS (100% BIT-EXACT)" : "FAIL!");
    fflush(stdout);
    return ok;
}

uint32_t comb_count_active_cpu(const CombinedEngine *e, int slot, const uint8_t packed_weights[13000]) {
    if (!e || (slot != 0 && slot != 1) || !packed_weights) return 0u;
    const SlotGpu &sg = e->s[slot];
    if (sg.N == 0u || sg.vals.size() < (size_t)sg.N * 784u || sg.labs.size() < sg.N) return 0u;
    neb2_model mod;
    memset(&mod, 0, sizeof(mod));
    mod.arch = NEB2_KEP1;
    for (int j = 0; j < 13000; ++j) {
        const uint8_t b = packed_weights[j];
        mod.w[2 * j]     = (int8_t)(((b & 15) ^ 8) - 8);
        mod.w[2 * j + 1] = (int8_t)((((b >> 4) & 15) ^ 8) - 8);
    }
    const uint32_t n_thr = std::min<uint32_t>(4u, sg.N);
    std::vector<uint32_t> counts(n_thr, 0u);
    std::vector<std::thread> thrs;
    thrs.reserve(n_thr);
    for (uint32_t t = 0u; t < n_thr; ++t) {
        const uint32_t i0 = (uint32_t)(((uint64_t)sg.N * t) / n_thr);
        const uint32_t i1 = (uint32_t)(((uint64_t)sg.N * (t + 1u)) / n_thr);
        thrs.emplace_back([&, t, i0, i1]() {
            uint32_t c = 0u;
            for (uint32_t i = i0; i < i1; ++i) {
                if (neb2_sample_is_active(&mod, sg.vals.data() + (size_t)i * 784u, (int)sg.labs[i]) > 0) c++;
            }
            counts[t] = c;
        });
    }
    for (auto &th : thrs) th.join();
    uint32_t tot = 0u;
    for (uint32_t c : counts) tot += c;
    return tot;
}

double comb_estimate_eff_mhs_from_M(const CombinedEngine *e, CombinedStrategy requested, uint32_t M0, uint32_t M1) {
    if (!e || e->s[0].N == 0u || e->s[1].N == 0u) return 0.0;
    const double p0 = std::min(1.0, (double)M0 / (double)e->s[0].N);
    const double p1 = std::min(1.0, (double)M1 / (double)e->s[1].N);
    const double pk0_1 = binom_cdf16(p0, 1), pk1_1 = binom_cdf16(p1, 1);
    const double pk0_2 = binom_cdf16(p0, 2), pk1_2 = binom_cdf16(p1, 2);
    const double pk0_3 = binom_cdf16(p0, 3), pk1_3 = binom_cdf16(p1, 3);
    const double pk0_4 = binom_cdf16(p0, 4), pk1_4 = binom_cdf16(p1, 4);
    const bool small_l2 = e->small_l2;
    const double sm_scale = (e->sm_count > 0) ? (small_l2 ? ((double)e->sm_count / 46.0) : ((double)e->sm_count / 70.0)) : 1.0;

    if (M1 > 8191u) return (small_l2 ? 6.5 : 26.0) * sm_scale;
    const bool can_p0 = (M0 <= MAX_M_PAIR);
    const bool can_p1 = (M1 <= MAX_M_PAIR);
    const double s1_base  = (small_l2 ? 7300.0 : 14354.0) * sm_scale;
    const double lut2_mhs = (small_l2 ? 1600.0 : 4200.0) * sm_scale;
    const double lut3_mhs = (small_l2 ? 1200.0 : 3200.0) * sm_scale;

    const double j23 = pk0_2 * pk1_3;
    const double eff_lut23 = (can_p0 && can_p1)
        ? (j23 / ((1.0 / s1_base) + (pk0_2 * pk1_2 / lut2_mhs) + (pk0_2 * std::max(0.0, pk1_3 - pk1_2) / lut3_mhs)))
        : 0.0;
    const double eff_h42 = can_p1
        ? ((small_l2 ? 69.64 : 234.77) * sm_scale * pow(std::max(1e-6, pk0_4 * pk1_2) / (0.273 * 0.72), 0.55))
        : 0.0;
    const double ref_pk0_4 = binom_cdf16(5352.0 / 13404.0, 4);
    const double ref_pk0_3 = binom_cdf16(5352.0 / 13404.0, 3);
    const double eff_h33 = (can_p0 && can_p1)
        ? ((small_l2 ? 75.05 : 252.75) * sm_scale * pow(std::max(1e-6, pk0_3) / ref_pk0_3, 0.55))
        : 0.0;
    const double eff_h43 = (can_p0 && can_p1)
        ? ((small_l2 ? 72.22 : 268.85) * sm_scale * pow(std::max(1e-6, pk0_4) / ref_pk0_4, 0.55))
        : 0.0;
    const double eff_c43 = (can_p0 && can_p1)
        ? (eff_h43 * (1.0 + 0.35 * std::max(0.0, pk1_4 - pk1_3)))
        : 0.0;
    const double eff_lut11 = (pk0_1 * pk1_1) * s1_base * 1.02;

    if (requested == COMB_LUT_K2_K3) return eff_lut23;
    if (requested == COMB_HYBRID_K4_K2) return eff_h42;
    if (requested == COMB_HYBRID_K3_K3) return eff_h33;
    if (requested == COMB_HYBRID_K4_K3) return eff_h43;
    if (requested == COMB_CROSS_43) return eff_c43;
    if (requested == COMB_LUT_K1_K1) return eff_lut11;
    return std::max({ eff_lut23, eff_c43, eff_h43, eff_h33, eff_h42, eff_lut11, (small_l2 ? 6.5 : 26.0) * sm_scale });
}
