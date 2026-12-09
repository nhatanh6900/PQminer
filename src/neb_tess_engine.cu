// ============================================================================
// Fast Pre-Building NEB TESS (Slot 1, KEP1) CUDA Mining Engine
// - Zero-wait architecture: CPU pre-computes all 7,089 sample grads in ~100ms
//   in the background during Kepler blocks; GPU k_build_d_pair takes ~3-5 ms!
// - Supports BOTH FUSED (zero DRAM queue, L2-resident D_PAIR on RTX 40) and
//   DECOUPLED (100% warp-convergent Stage1 + Stage2) k<=2 scanners.
// - 100% bit-exact verification via official pow/ref/nebhash2.c before submit.
// ============================================================================
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <thread>
#include <mutex>
#include <chrono>
#include <algorithm>
#include <atomic>

#include "neb_tess_engine.h"
#include "neb_ie3_common.h"

extern "C" {
#include "pow/ref/nebhash2.h"
#include "pow/ref/shares.h"
#include "pow/ref/blake3_min.h"
}

#define CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[CUDA ERR] %s:%d: %s\n", "cuda", __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

static constexpr uint32_t MAX_N_TESS = 8192u;
static constexpr uint32_t MAX_M_TESS = 2560u;
static_assert(MAX_M_TESS <= 4095u, "12-bit slot encoding requires MAX_M_TESS <= 4095");
static constexpr uint64_t MAX_PAIRS_TESS = (uint64_t)MAX_M_TESS * (uint64_t)(MAX_M_TESS + 1u) / 2ull;
static constexpr uint32_t Q2_CAP_TESS = 8u * 1024u * 1024u;
static constexpr uint32_t MAX_HITS_TESS = 256u;

struct alignas(16) PairJob {
    uint32_t key[8];
    uint32_t nonce;
    uint16_t a, b;
    uint16_t k;
    uint16_t pad;
}; // 48 bytes

__constant__ B3HeaderPre c_pre;
__constant__ uint32_t    c_D0[8];
__constant__ uint32_t    c_bound[8];

__device__ __forceinline__ uint32_t d_rotr16(uint32_t x) { return __byte_perm(x, 0u, 0x1032u); }
__device__ __forceinline__ uint32_t d_rotr8 (uint32_t x) { return __byte_perm(x, 0u, 0x0321u); }
__device__ __forceinline__ uint32_t d_rotl8 (uint32_t x) { return __byte_perm(x, 0u, 0x2103u); }
__device__ __forceinline__ uint32_t d_rotr12(uint32_t x) { return __funnelshift_r(x, x, 12); }
__device__ __forceinline__ uint32_t d_rotr7 (uint32_t x) { return __funnelshift_r(x, x, 7); }
__device__ __forceinline__ uint32_t d_rotl12(uint32_t x) { return __funnelshift_l(x, x, 12); }
__device__ __forceinline__ uint32_t d_rotl7 (uint32_t x) { return __funnelshift_l(x, x, 7); }

__device__ __forceinline__ void d_g3(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t mx, uint32_t my) {
    a = a + b + mx; d = d_rotr16(d ^ a);
    c = c + d;      b = d_rotr12(b ^ c);
    a = a + b + my; d = d_rotr8(d ^ a);
    c = c + d;      b = d_rotr7(b ^ c);
}
__device__ __forceinline__ void d_g3_z0(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d) {
    a = a + b;      d = d_rotr16(d ^ a);
    c = c + d;      b = d_rotr12(b ^ c);
    a = a + b;      d = d_rotr8(d ^ a);
    c = c + d;      b = d_rotr7(b ^ c);
}
__device__ __forceinline__ void d_g3_zx(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t my) {
    a = a + b;      d = d_rotr16(d ^ a);
    c = c + d;      b = d_rotr12(b ^ c);
    a = a + b + my; d = d_rotr8(d ^ a);
    c = c + d;      b = d_rotr7(b ^ c);
}
__device__ __forceinline__ void d_g3_zy(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t mx) {
    a = a + b + mx; d = d_rotr16(d ^ a);
    c = c + d;      b = d_rotr12(b ^ c);
    a = a + b;      d = d_rotr8(d ^ a);
    c = c + d;      b = d_rotr7(b ^ c);
}

__device__ __forceinline__ void d_b3_header_key_v3(const B3HeaderPre &pre, uint32_t nonce, uint32_t key[8]) {
    uint32_t m0 = pre.m0, m1 = pre.m1, m2 = pre.m2, m3 = nonce;
    uint32_t v0=pre.v0_r0, v4=pre.v4_r0, v8=pre.v8_r0, v12=pre.v12_r0;
    uint32_t v1=pre.v1_init, v5=pre.v5_init, v9=pre.v9_init, v13=pre.v13_init;
    uint32_t v2=pre.v2_r0, v6=pre.v6_r0, v10=pre.v10_r0, v14=pre.v14_r0;
    uint32_t v3=pre.v3_r0, v7=pre.v7_r0, v11=pre.v11_r0, v15=pre.v15_r0;

    d_g3(v1, v5, v9, v13, m2, m3);
    d_g3_z0(v0, v5, v10, v15); d_g3_z0(v1, v6, v11, v12);
    d_g3_z0(v2, v7, v8,  v13); d_g3_z0(v3, v4, v9,  v14);

    d_g3_zy(v0,v4,v8,v12, m2); d_g3_zy(v1,v5,v9,v13, m3);
    d_g3_zx(v2,v6,v10,v14,m0); d_g3_z0(v3,v7,v11,v15);
    d_g3_zy(v0,v5,v10,v15,m1); d_g3_z0(v1,v6,v11,v12);
    d_g3_z0(v2,v7,v8,v13);     d_g3_z0(v3,v4,v9,v14);

    d_g3_zy(v0,v4,v8,v12, m3); d_g3_z0(v1,v5,v9,v13);
    d_g3_zx(v2,v6,v10,v14,m2); d_g3_z0(v3,v7,v11,v15);
    d_g3_z0(v0,v5,v10,v15);    d_g3_zx(v1,v6,v11,v12,m0);
    d_g3_z0(v2,v7,v8,v13);     d_g3_zx(v3,v4,v9,v14, m1);

    d_g3_z0(v0,v4,v8,v12);     d_g3_z0(v1,v5,v9,v13);
    d_g3_zx(v2,v6,v10,v14,m3); d_g3_z0(v3,v7,v11,v15);
    d_g3_zx(v0,v5,v10,v15,m0); d_g3_zx(v1,v6,v11,v12,m2);
    d_g3_z0(v2,v7,v8,v13);     d_g3_zy(v3,v4,v9,v14, m1);

    d_g3_z0(v0,v4,v8,v12);     d_g3_z0(v1,v5,v9,v13);
    d_g3_z0(v2,v6,v10,v14);    d_g3_z0(v3,v7,v11,v15);
    d_g3_zx(v0,v5,v10,v15,m2); d_g3_zx(v1,v6,v11,v12,m3);
    d_g3(v2,v7,v8,v13, m0,m1); d_g3_z0(v3,v4,v9,v14);

    d_g3_z0(v0,v4,v8,v12);     d_g3_z0(v1,v5,v9,v13);
    d_g3_z0(v2,v6,v10,v14);    d_g3_zx(v3,v7,v11,v15,m1);
    d_g3_zx(v0,v5,v10,v15,m3); d_g3_zy(v1,v6,v11,v12,m0);
    d_g3_zy(v2,v7,v8,v13, m2); d_g3_z0(v3,v4,v9,v14);

    d_g3_z0(v0,v4,v8,v12);     d_g3_zx(v1,v5,v9,v13, m0);
    d_g3_zy(v2,v6,v10,v14,m1); d_g3_z0(v3,v7,v11,v15);
    d_g3_z0(v0,v5,v10,v15);    d_g3_zy(v1,v6,v11,v12,m2);
    d_g3_zy(v2,v7,v8,v13, m3); d_g3_z0(v3,v4,v9,v14);

    key[0]=v0^v8; key[1]=v1^v9; key[2]=v2^v10; key[3]=v3^v11;
    key[4]=v4^v12;key[5]=v5^v13;key[6]=v6^v14; key[7]=v7^v15;
}

__device__ __forceinline__ void d_b3_ticket_v3(const uint32_t blk[16], uint32_t out[8]) {
    uint32_t m0=blk[0],  m1=blk[1],  m2=blk[2],  m3=blk[3],
             m4=blk[4],  m5=blk[5],  m6=blk[6],  m7=blk[7],
             m8=blk[8],  m9=blk[9],  m10=blk[10],m11=blk[11],
             m12=blk[12],m13=blk[13],m14=blk[14],m15=blk[15];
    uint32_t v0=0x6A09E667u, v1=0xBB67AE85u, v2=0x3C6EF372u, v3=0xA54FF53Au,
             v4=0x510E527Fu, v5=0x9B05688Cu, v6=0x1F83D9ABu, v7=0x5BE0CD19u,
             v8=0x6A09E667u, v9=0xBB67AE85u, v10=0x3C6EF372u, v11=0xA54FF53Au,
             v12=0u, v13=0u, v14=64u, v15=11u;
    #define B3R(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15) \
        d_g3(v0,v4,v8,v12,  a0, a1);  d_g3(v1,v5,v9,v13,  a2, a3); \
        d_g3(v2,v6,v10,v14, a4, a5);  d_g3(v3,v7,v11,v15, a6, a7); \
        d_g3(v0,v5,v10,v15, a8, a9);  d_g3(v1,v6,v11,v12, a10,a11); \
        d_g3(v2,v7,v8,v13,  a12,a13); d_g3(v3,v4,v9,v14,  a14,a15);
    B3R(m0,m1,m2,m3,m4,m5,m6,m7,m8,m9,m10,m11,m12,m13,m14,m15);
    B3R(m2,m6,m3,m10,m7,m0,m4,m13,m1,m11,m12,m5,m9,m14,m15,m8);
    B3R(m3,m4,m10,m12,m13,m2,m7,m14,m6,m5,m9,m0,m11,m15,m8,m1);
    B3R(m10,m7,m12,m9,m14,m3,m13,m15,m4,m0,m11,m2,m5,m8,m1,m6);
    B3R(m12,m13,m9,m11,m15,m10,m14,m8,m7,m2,m5,m3,m0,m1,m6,m4);
    B3R(m9,m14,m11,m5,m8,m12,m15,m1,m13,m3,m0,m10,m2,m6,m4,m7);
    B3R(m11,m15,m5,m0,m1,m9,m8,m6,m14,m10,m2,m12,m3,m4,m7,m13);
    #undef B3R
    out[0]=v0^v8; out[1]=v1^v9; out[2]=v2^v10; out[3]=v3^v11;
    out[4]=v4^v12;out[5]=v5^v13;out[6]=v6^v14; out[7]=v7^v15;
}


__device__ __forceinline__ bool d_b3_ticket_le_fast(const uint32_t blk[16]) {
    uint32_t m0=blk[0],  m1=blk[1],  m2=blk[2],  m3=blk[3],
             m4=blk[4],  m5=blk[5],  m6=blk[6],  m7=blk[7],
             m8=blk[8],  m9=blk[9],  m10=blk[10],m11=blk[11],
             m12=blk[12],m13=blk[13],m14=blk[14],m15=blk[15];
    uint32_t v0=0x6A09E667u, v1=0xBB67AE85u, v2=0x3C6EF372u, v3=0xA54FF53Au,
             v4=0x510E527Fu, v5=0x9B05688Cu, v6=0x1F83D9ABu, v7=0x5BE0CD19u,
             v8=0x6A09E667u, v9=0xBB67AE85u, v10=0x3C6EF372u, v11=0xA54FF53Au,
             v12=0u, v13=0u, v14=64u, v15=11u;
    #define B3R_F(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15) \
        d_g3(v0,v4,v8,v12,  a0, a1);  d_g3(v1,v5,v9,v13,  a2, a3); \
        d_g3(v2,v6,v10,v14, a4, a5);  d_g3(v3,v7,v11,v15, a6, a7); \
        d_g3(v0,v5,v10,v15, a8, a9);  d_g3(v1,v6,v11,v12, a10,a11); \
        d_g3(v2,v7,v8,v13,  a12,a13); d_g3(v3,v4,v9,v14,  a14,a15);
    B3R_F(m0,m1,m2,m3,m4,m5,m6,m7,m8,m9,m10,m11,m12,m13,m14,m15);
    B3R_F(m2,m6,m3,m10,m7,m0,m4,m13,m1,m11,m12,m5,m9,m14,m15,m8);
    B3R_F(m3,m4,m10,m12,m13,m2,m7,m14,m6,m5,m9,m0,m11,m15,m8,m1);
    B3R_F(m10,m7,m12,m9,m14,m3,m13,m15,m4,m0,m11,m2,m5,m8,m1,m6);
    B3R_F(m12,m13,m9,m11,m15,m10,m14,m8,m7,m2,m5,m3,m0,m1,m6,m4);
    B3R_F(m9,m14,m11,m5,m8,m12,m15,m1,m13,m3,m0,m10,m2,m6,m4,m7);
    #undef B3R_F

    // Round 6 column step
    d_g3(v0,v4,v8,v12,  m11, m15);
    d_g3(v1,v5,v9,v13,  m5,  m0);
    d_g3(v2,v6,v10,v14, m1,  m9);
    d_g3(v3,v7,v11,v15, m8,  m6);
    // Round 6 partial diagonals for v7 and v15 -> early reject on tkt[7] > c_bound[7]
    d_g3(v0,v5,v10,v15, m14, m10);
    d_g3(v2,v7,v8,v13,  m3,  m4);
    const uint32_t t7 = v7 ^ v15;
    if (t7 > c_bound[7]) return false;
    if (t7 < c_bound[7]) return true;

    d_g3(v1,v6,v11,v12, m2,  m12);
    d_g3(v3,v4,v9,v14,  m7,  m13);
    uint32_t tkt[8];
    tkt[0]=v0^v8; tkt[1]=v1^v9; tkt[2]=v2^v10; tkt[3]=v3^v11;
    tkt[4]=v4^v12;tkt[5]=v5^v13;tkt[6]=v6^v14; tkt[7]=t7;
    #pragma unroll
    for (int w = 6; w >= 0; --w) {
        if (tkt[w] != c_bound[w]) return tkt[w] < c_bound[w];
    }
    return true;
}

__device__ __forceinline__ int d_chacha8_filter_k2(
    const uint32_t k[8], uint32_t N,
    const uint32_t *__restrict__ act_bits,
    uint32_t &r0, uint32_t &r1)
{
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=0u, x13=0u, x14=0u, x15=0u;
    #define CQR3(a,b,c,d) \
        a+=b; d=d_rotr16(d^a); c+=d; b=d_rotl12(b^c); \
        a+=b; d=d_rotl8(d^a);  c+=d; b=d_rotl7(b^c);
    #define CQR3_Z(a,b,c,d) \
        a+=b; d=d_rotr16(a);   c+=d; b=d_rotl12(b^c); \
        a+=b; d=d_rotl8(d^a);  c+=d; b=d_rotl7(b^c);
    CQR3_Z(x0,x4,x8,x12); CQR3_Z(x1,x5,x9,x13); CQR3_Z(x2,x6,x10,x14); CQR3_Z(x3,x7,x11,x15);
    CQR3(x0,x5,x10,x15);  CQR3(x1,x6,x11,x12);  CQR3(x2,x7,x8,x13);    CQR3(x3,x4,x9,x14);
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        CQR3(x0,x4,x8,x12);  CQR3(x1,x5,x9,x13);  CQR3(x2,x6,x10,x14); CQR3(x3,x7,x11,x15);
        CQR3(x0,x5,x10,x15); CQR3(x1,x6,x11,x12); CQR3(x2,x7,x8,x13);  CQR3(x3,x4,x9,x14);
    }
    #undef CQR3
    #undef CQR3_Z

    int cnt = 0;
    #define STEP_SAMP(uval) do { \
        const uint32_t _idx = __umulhi((uval), N); \
        const uint32_t _bit = (act_bits[_idx >> 5] >> (_idx & 31u)) & 1u; \
        if (_bit) { \
            if (cnt == 0) r0 = _idx; \
            if (cnt == 1) r1 = _idx; \
        } \
        cnt += (int)_bit; \
    } while (0)

    STEP_SAMP(x0 + 0x61707865u); STEP_SAMP(x1 + 0x3320646eu);
    STEP_SAMP(x2 + 0x79622d32u); STEP_SAMP(x3 + 0x6b206574u);
    STEP_SAMP(x4 + k[0]);        STEP_SAMP(x5 + k[1]);
    STEP_SAMP(x6 + k[2]);        STEP_SAMP(x7 + k[3]);
    if (cnt > 2) return cnt;
    STEP_SAMP(x8 + k[4]);        STEP_SAMP(x9 + k[5]);
    STEP_SAMP(x10 + k[6]);       STEP_SAMP(x11 + k[7]);
    if (cnt > 2) return cnt;
    STEP_SAMP(x12);              STEP_SAMP(x13);
    STEP_SAMP(x14);              STEP_SAMP(x15);
    #undef STEP_SAMP
    return cnt;
}

__device__ __forceinline__ bool neb_ticket_le(const uint32_t t[8]) {
    #pragma unroll
    for (int w = 7; w >= 0; --w) {
        if (t[w] != c_bound[w]) return t[w] < c_bound[w];
    }
    return true;
}

__device__ __forceinline__ void neb_record_hit(uint32_t nonce, uint32_t *hits, uint32_t max_hits) {
    uint32_t p = atomicAdd(hits, 1u);
    if (p < max_hits) hits[1u + p] = nonce;
}

// ============================================================================

// ============================================================================
// GPU Direct KEP1 Sample Gradient & Compact Table Builder (1 block / sample)
// Exact integer parity with pow/ref/nebhash2.c neb2_sample_grad + pack!
// ============================================================================
__device__ __forceinline__ int32_t d_clipi(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}
__device__ __forceinline__ int32_t d_rshift(int32_t x, int n) {
    return (n == 0) ? x : ((x + ((int32_t)1 << (n - 1))) >> n);
}

__global__ void __launch_bounds__(256) k_sample_grad_kep1(
    uint32_t N,
    uint32_t max_M,
    const uint8_t *__restrict__ d_vals, // N * 784
    const uint8_t *__restrict__ d_labs, // N
    const int8_t  *__restrict__ d_w,    // 26000
    uint32_t      *__restrict__ d_active_cnt,
    uint32_t      *__restrict__ d_act_bits,
    uint16_t      *__restrict__ d_aid,
    uint32_t      *__restrict__ d_single,
    uint32_t      *__restrict__ d_d5m,
    int8_t        *__restrict__ d_l5d,
    uint32_t      *__restrict__ d_l5in_p4,
    uint32_t      *__restrict__ d_cl6m,
    int16_t       *__restrict__ d_cl6g)
{
    const uint32_t sid = blockIdx.x;
    if (sid >= N) return;
    const uint32_t tid = threadIdx.x; // 0..255
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ int8_t   s_x[784];
    __shared__ int8_t   s_a0[4664];
    __shared__ uint32_t s_ok0[146];
    __shared__ int8_t   s_out0[1160];
    __shared__ int16_t  s_arg0[1160];

    __shared__ int8_t   s_a1[2320];
    __shared__ uint32_t s_ok1[73];
    __shared__ int8_t   s_in4[768]; // out1[576] || out3[192]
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
    __shared__ int16_t  s_cl6g[1424];
    __shared__ uint32_t s_D[8];
    __shared__ uint32_t s_aid;

    // Load sample x[784]
    const uint8_t *xp = d_vals + (size_t)sid * 784u;
    for (uint32_t i = tid; i < 784u; i += 256u) s_x[i] = (int8_t)xp[i];
    for (uint32_t i = tid; i < 146u; i += 256u) s_ok0[i] = 0u;
    for (uint32_t i = tid; i < 73u;  i += 256u) s_ok1[i] = 0u;
    for (uint32_t i = tid; i < 51u;  i += 256u) s_ok2[i] = 0u;
    for (uint32_t i = tid; i < 25u;  i += 256u) s_ok3[i] = 0u;
    if (tid == 0) { s_ok4 = 0u; }
    __syncthreads();

    // ---- FORWARD L0: cin=1, cout=8, k=5, pad=2, s=2, in_len=583, w_off=0 ----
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
        const int32_t y = d_rshift(z, 2);
        s_a0[g] = (int8_t)d_clipi(y, -8, 7);
        if (y >= -8 && y <= 7) atomicOr(&s_ok0[g >> 5], 1u << (g & 31u));
    }
    // ---- FORWARD L2: cin=1, cout=8, k=5, pad=2, s=3, in_off=583, in_len=201, w_off=680 ----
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
        const int32_t y = d_rshift(z, 3);
        s_a2[g] = (int8_t)d_clipi(y, -8, 7);
        if (y >= -8 && y <= 7) atomicOr(&s_ok2[g >> 5], 1u << (g & 31u));
    }
    __syncthreads();

    // Pool L0 (8 * 145 = 1160, pool=4) and L2 (8 * 50 = 400, pool=4)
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

    // ---- FORWARD L1: cin=8, cout=16, k=5, pad=2, s=4, in_len=145, w_off=40 ----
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
        const int32_t y = d_rshift(z, 4);
        s_a1[g] = (int8_t)d_clipi(y, -8, 7);
        if (y >= -8 && y <= 7) atomicOr(&s_ok1[g >> 5], 1u << (g & 31u));
    }
    // ---- FORWARD L3: cin=8, cout=16, k=5, pad=2, s=4, in_len=50, w_off=720 ----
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
        const int32_t y = d_rshift(z, 4);
        s_a3[g] = (int8_t)d_clipi(y, -8, 7);
        if (y >= -8 && y <= 7) atomicOr(&s_ok3[g >> 5], 1u << (g & 31u));
    }
    __syncthreads();

    // Pool L1 -> s_in4[0..575], Pool L3 -> s_in4[576..767]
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

    // ---- FORWARD L4: LINEAR 768 -> 32, s=5, w_off=1360 ----
    for (int o = (int)warp; o < 32; o += 8) {
        int32_t z = 0;
        const int8_t *w = d_w + 1360 + o * 768;
        for (int j = (int)lane; j < 768; j += 32) {
            z += (int32_t)w[j] * (int32_t)s_in4[j];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) z += __shfl_xor_sync(0xFFFFFFFFu, z, off);
        if (lane == 0u) {
            const int32_t y = d_rshift(z, 5);
            s_out4[o] = (int8_t)d_clipi(y, -8, 7);
            if (y >= -8 && y <= 7) atomicOr(&s_ok4, 1u << o);
        }
    }
    __syncthreads();

    // ---- FORWARD L5: LINEAR 32 -> 2, s=4, w_off=25936 ----
    if (warp < 2u) {
        const int o = (int)warp;
        int32_t z = (int32_t)d_w[25936 + o * 32 + lane] * (int32_t)s_out4[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) z += __shfl_xor_sync(0xFFFFFFFFu, z, off);
        if (lane == 0u) {
            const int32_t y = d_rshift(z, 4);
            s_out5[o] = (int8_t)d_clipi(y, -8, 7);
        }
    }
    __syncthreads();

    // Fast early exit (~81% of samples): if e5[0]==0 && e5[1]==0, gradient is identically zero!
    const int label = (int)d_labs[sid];
    const int32_t e5_0 = d_clipi((int32_t)s_out5[0] - ((label == 0) ? 7 : -8), -8, 7);
    const int32_t e5_1 = d_clipi((int32_t)s_out5[1] - ((label == 1) ? 7 : -8), -8, 7);
    if (e5_0 == 0 && e5_1 == 0) return;

    // ---- BACKWARD L5: g5 -> s_cl6g[1360..1423], mm4 -> s_d4[32] ----
    if (tid < 32u) {
        const int j = (int)tid;
        const int8_t in_j = s_out4[j];
        s_cl6g[1360 + j]      = (int16_t)(e5_0 * (int32_t)in_j);
        s_cl6g[1360 + 32 + j] = (int16_t)(e5_1 * (int32_t)in_j);
        const int32_t mm = e5_0 * (int32_t)d_w[25936 + j] + e5_1 * (int32_t)d_w[25936 + 32 + j];
        const int32_t e4 = d_clipi(d_rshift(mm, 3), -8, 7);
        s_d4[j] = ((s_ok4 >> j) & 1u) ? (int8_t)e4 : (int8_t)0;
    }
    __syncthreads();

    // ---- BACKWARD L4: mm -> s_e1[576], s_e3[192] (L4.sb = 5) ----
    for (uint32_t j = tid; j < 768u; j += 256u) {
        int32_t mm = 0;
        for (int o = 0; o < 32; ++o) {
            const int32_t d = (int32_t)s_d4[o];
            if (d) mm += d * (int32_t)d_w[1360 + o * 768 + j];
        }
        const int8_t e = (int8_t)d_clipi(d_rshift(mm, 5), -8, 7);
        if (j < 576u) s_e1[j] = e;
        else          s_e3[j - 576u] = e;
    }
    __syncthreads();

    // ---- BACKWARD L3: cin=8, cout=16, k=5, pad=2, sb=4, w_off=720, cl6g[720..1359] ----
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
        s_e2[iq] = (int8_t)d_clipi(d_rshift(mm, 4), -8, 7);
    }
    __syncthreads();

    // ---- BACKWARD L2: cin=1, cout=8, k=5, pad=2, w_off=680, cl6g[680..719] ----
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

    // ---- BACKWARD L1: cin=8, cout=16, k=5, pad=2, sb=5, w_off=40, cl6g[40..679] ----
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
        s_e0[iq] = (int8_t)d_clipi(d_rshift(mm, 5), -8, 7);
    }
    __syncthreads();

    // ---- BACKWARD L0: cin=1, cout=8, k=5, pad=2, w_off=0, cl6g[0..39] ----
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

    // Check if any weight gradient is non-zero
    bool lnz = false;
    for (uint32_t c = tid; c < 1424u; c += 256u) {
        if (s_cl6g[c] != 0) lnz = true;
    }
    bool any_d4 = false, any_in4 = false;
    for (int o = 0; o < 32; ++o) if (s_d4[o] != 0) any_d4 = true;
    for (uint32_t j = tid; j < 768u; j += 256u) if (s_in4[j] != 0) any_in4 = true;
    if (any_d4 && any_in4) lnz = true;
    if (__syncthreads_or(lnz ? 1 : 0) == 0) return;

    // Claim compact active slot aid
    if (tid == 0) {
        uint32_t a = atomicAdd(d_active_cnt, 1u);
        s_aid = a;
        if (a < max_M) {
            atomicOr(&d_act_bits[sid >> 5], 1u << (sid & 31u));
            d_aid[sid] = (uint16_t)a;
        }
    }
    if (tid < 8u) s_D[tid] = 0u;
    __syncthreads();
    const uint32_t aid = s_aid;
    if (aid >= max_M) return;

    // Exact single-sample digest Ds[0..7] across all 26,000 weights:
    uint32_t d_acc = 0u;
    for (uint32_t c = tid; c < 1424u; c += 256u) {
        const uint32_t K = neb_conv_l6_kconst((int)c);
        d_acc += (uint32_t)neb_clip256((int32_t)s_cl6g[c]) ^ K;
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
        if (tid == 0u) d_d5m[aid] = dm;
    }
    for (uint32_t idx = tid; idx < 192u; idx += 256u) {
        const uint32_t grp = idx >> 5;
        const uint32_t ln  = idx & 31u;
        const uint32_t qb  = grp * 128u + ln;
        const uint32_t p4 = ((uint32_t)(uint8_t)s_in4[qb])
                          | ((uint32_t)(uint8_t)s_in4[qb + 32u] << 8)
                          | ((uint32_t)(uint8_t)s_in4[qb + 64u] << 16)
                          | ((uint32_t)(uint8_t)s_in4[qb + 96u] << 24);
        d_l5in_p4[(size_t)aid * 192u + idx] = p4;
    }

    for (uint32_t c = tid; c < 1424u; c += 256u) {
        d_cl6g[(size_t)aid * 1424u + c] = s_cl6g[c];
    }
    for (uint32_t w = warp; w < 45u; w += 8u) {
        const uint32_t c = w * 32u + lane;
        const bool nz = (c < 1424u) && (s_cl6g[c] != 0);
        const uint32_t bm = __ballot_sync(0xFFFFFFFFu, nz);
        if (lane == 0u) d_cl6m[(size_t)aid * 45u + w] = bm;
    }
}

// GPU D_PAIR Builder (~3-5 ms on RTX 4070 Ti for M ~ 1350)
// ============================================================================
__global__ void __launch_bounds__(256) k_build_d_pair(
    uint32_t M,
    const uint32_t *__restrict__ d_single,
    const uint32_t *__restrict__ d_d5_mask,
    const int8_t   *__restrict__ d_l5_d,
    const uint32_t *__restrict__ d_l5_in_p4,
    const uint32_t *__restrict__ d_cl6_mask,
    const int16_t  *__restrict__ d_cl6_g,
    uint32_t       *__restrict__ d_pair)
{
    const uint32_t a = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t b = a + blockIdx.x * 8u + warp;
    if (a >= M || b >= M) return;

    uint32_t acc = (lane < 8)
        ? (__ldg(&d_single[(size_t)a * 8u + lane]) + __ldg(&d_single[(size_t)b * 8u + lane]) - c_D0[lane])
        : 0u;

    __shared__ uint8_t s_o[8][32];
    __shared__ int8_t  s_da[8][32], s_db[8][32];

    const uint32_t ov5 = __ldg(&d_d5_mask[a]) & __ldg(&d_d5_mask[b]);
    if (ov5) {
        const int ov_cnt = __popc(ov5);
        if (lane == 0) {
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
        const uint32_t *xa_p = d_l5_in_p4 + (size_t)a * 192u;
        const uint32_t *xb_p = d_l5_in_p4 + (size_t)b * 192u;
        #pragma unroll
        for (int g = 0; g < 6; ++g) {
            const uint32_t ua = __ldg(&xa_p[g * 32 + (int)lane]);
            const uint32_t ub = __ldg(&xb_p[g * 32 + (int)lane]);
            if (ua && ub) {
                const int qbase = g * 128 + (int)lane;
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int32_t xa = (int32_t)(int8_t)((ua >> (t * 8)) & 0xFFu);
                    const int32_t xb = (int32_t)(int8_t)((ub >> (t * 8)) & 0xFFu);
                    if (xa && xb) {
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

    const uint32_t *ma = d_cl6_mask + (size_t)a * 45u;
    const uint32_t *mb = d_cl6_mask + (size_t)b * 45u;
    const int16_t  *ca = d_cl6_g    + (size_t)a * 1424u;
    const int16_t  *cb = d_cl6_g    + (size_t)b * 1424u;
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
    if (lane < 8) d_pair[neb_pair_idx(a, b, M) * 8ull + lane] = acc;
}

// ============================================================================
// MODE 0: FUSED L2-RESIDENT k<=2 SCANNER (ZERO DRAM QUEUE ROUND-TRIP!)
// On RTX 4070 Ti (48 MB L2), D_PAIR (~27 MB) fits 100% in L2 cache!
// ============================================================================
template <int ITERS_PER_THREAD>
__global__ void __launch_bounds__(256) k_mine_tess_k012_fused(
    uint32_t N,
    uint32_t M,
    uint32_t start_nonce,
    const uint32_t *__restrict__ d_act_bits,
    const uint16_t *__restrict__ d_active_id,
    const uint32_t *__restrict__ d_single,
    const uint32_t *__restrict__ d_pair,
    uint32_t       *__restrict__ d_eval_cnt,
    uint32_t       *__restrict__ d_hits,
    uint32_t        max_hits)
{
    extern __shared__ uint32_t s_act_bits[];
    const uint32_t act_words = (N + 31u) >> 5;
    for (uint32_t i = threadIdx.x; i < act_words; i += blockDim.x) s_act_bits[i] = d_act_bits[i];
    __syncthreads();

    const uint32_t tid_global = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const int lane = threadIdx.x & 31;
    uint32_t local_eval = 0u;

    for (int it = 0; it < ITERS_PER_THREAD; ++it) {
        const uint32_t nonce = start_nonce + tid_global + (uint32_t)it * stride;
        uint32_t key[8];
        d_b3_header_key_v3(c_pre, nonce, key);

        uint32_t r0 = 0u, r1 = 0u;
        const int k = d_chacha8_filter_k2(key, N, s_act_bits, r0, r1);
        if (k <= 2) {
            local_eval++;
            uint32_t blk[16], tkt[8];
            if (k == 2) {
                uint32_t s0 = (uint32_t)__ldg(&d_active_id[r0]);
                uint32_t s1 = (uint32_t)__ldg(&d_active_id[r1]);
                if (s0 > s1) { uint32_t t = s0; s0 = s1; s1 = t; }
                const uint64_t pidx = neb_pair_idx(s0, s1, M);
                const uint4 *p4 = reinterpret_cast<const uint4*>(d_pair + pidx * 8ull);
                uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
                blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w;
                blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
            } else if (k == 1) {
                uint32_t s0 = (uint32_t)__ldg(&d_active_id[r0]);
                const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)s0 * 8u);
                uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
                blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w;
                blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) blk[i] = c_D0[i];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) blk[8 + i] = key[i];
            d_b3_ticket_v3(blk, tkt);
            if (neb_ticket_le(tkt)) neb_record_hit(nonce, d_hits, max_hits);
        }
    }

    // Warp reduce evaluated count (1 atomic per warp per batch)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_eval += __shfl_xor_sync(0xFFFFFFFFu, local_eval, off);
    if (lane == 0 && local_eval) atomicAdd(d_eval_cnt, local_eval);
}


__device__ __forceinline__ int d_chacha8_filter_k2_nb(
    const uint32_t k[8], uint32_t N,
    const uint32_t *__restrict__ act_bits,
    uint32_t &r0, uint32_t &r1)
{
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=0u, x13=0u, x14=0u, x15=0u;
    #define CQR3(a,b,c,d) \
        a+=b; d=d_rotr16(d^a); c+=d; b=d_rotl12(b^c); \
        a+=b; d=d_rotl8(d^a);  c+=d; b=d_rotl7(b^c);
    #define CQR3_Z(a,b,c,d) \
        a+=b; d=d_rotr16(a);   c+=d; b=d_rotl12(b^c); \
        a+=b; d=d_rotl8(d^a);  c+=d; b=d_rotl7(b^c);
    CQR3_Z(x0,x4,x8,x12); CQR3_Z(x1,x5,x9,x13); CQR3_Z(x2,x6,x10,x14); CQR3_Z(x3,x7,x11,x15);
    CQR3(x0,x5,x10,x15);  CQR3(x1,x6,x11,x12);  CQR3(x2,x7,x8,x13);    CQR3(x3,x4,x9,x14);
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        CQR3(x0,x4,x8,x12);  CQR3(x1,x5,x9,x13);  CQR3(x2,x6,x10,x14); CQR3(x3,x7,x11,x15);
        CQR3(x0,x5,x10,x15); CQR3(x1,x6,x11,x12); CQR3(x2,x7,x8,x13);  CQR3(x3,x4,x9,x14);
    }
    #undef CQR3
    #undef CQR3_Z

    int cnt = 0;
    #define STEP_SAMP_NB(uval) do { \
        const uint32_t _idx = __umulhi((uval), N); \
        const uint32_t _bit = (act_bits[_idx >> 5] >> (_idx & 31u)) & 1u; \
        if (_bit) { \
            if (cnt == 0) r0 = _idx; \
            if (cnt == 1) r1 = _idx; \
        } \
        cnt += (int)_bit; \
    } while (0)

    STEP_SAMP_NB(x0 + 0x61707865u); STEP_SAMP_NB(x1 + 0x3320646eu);
    STEP_SAMP_NB(x2 + 0x79622d32u); STEP_SAMP_NB(x3 + 0x6b206574u);
    STEP_SAMP_NB(x4 + k[0]);        STEP_SAMP_NB(x5 + k[1]);
    STEP_SAMP_NB(x6 + k[2]);        STEP_SAMP_NB(x7 + k[3]);
    STEP_SAMP_NB(x8 + k[4]);        STEP_SAMP_NB(x9 + k[5]);
    STEP_SAMP_NB(x10 + k[6]);       STEP_SAMP_NB(x11 + k[7]);
    STEP_SAMP_NB(x12);              STEP_SAMP_NB(x13);
    STEP_SAMP_NB(x14);              STEP_SAMP_NB(x15);
    #undef STEP_SAMP_NB
    return cnt;
}

__device__ __forceinline__ int d_chacha8_filter_k2_bytes(
    const uint32_t k[8], uint32_t N,
    const uint8_t *__restrict__ act_bytes,
    uint32_t &r0, uint32_t &r1)
{
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=0u, x13=0u, x14=0u, x15=0u;
    #define CQR3(a,b,c,d) \
        a+=b; d=d_rotr16(d^a); c+=d; b=d_rotl12(b^c); \
        a+=b; d=d_rotl8(d^a);  c+=d; b=d_rotl7(b^c);
    #define CQR3_Z(a,b,c,d) \
        a+=b; d=d_rotr16(a);   c+=d; b=d_rotl12(b^c); \
        a+=b; d=d_rotl8(d^a);  c+=d; b=d_rotl7(b^c);
    CQR3_Z(x0,x4,x8,x12); CQR3_Z(x1,x5,x9,x13); CQR3_Z(x2,x6,x10,x14); CQR3_Z(x3,x7,x11,x15);
    CQR3(x0,x5,x10,x15);  CQR3(x1,x6,x11,x12);  CQR3(x2,x7,x8,x13);    CQR3(x3,x4,x9,x14);
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        CQR3(x0,x4,x8,x12);  CQR3(x1,x5,x9,x13);  CQR3(x2,x6,x10,x14); CQR3(x3,x7,x11,x15);
        CQR3(x0,x5,x10,x15); CQR3(x1,x6,x11,x12); CQR3(x2,x7,x8,x13);  CQR3(x3,x4,x9,x14);
    }
    #undef CQR3
    #undef CQR3_Z

    int cnt = 0;
    #define STEP_SAMP_BY(uval) do { \
        const uint32_t _idx = __umulhi((uval), N); \
        const uint32_t _bit = (uint32_t)act_bytes[_idx]; \
        if (_bit) { \
            if (cnt == 0) r0 = _idx; \
            if (cnt == 1) r1 = _idx; \
        } \
        cnt += (int)_bit; \
    } while (0)

    STEP_SAMP_BY(x0 + 0x61707865u); STEP_SAMP_BY(x1 + 0x3320646eu);
    STEP_SAMP_BY(x2 + 0x79622d32u); STEP_SAMP_BY(x3 + 0x6b206574u);
    STEP_SAMP_BY(x4 + k[0]);        STEP_SAMP_BY(x5 + k[1]);
    STEP_SAMP_BY(x6 + k[2]);        STEP_SAMP_BY(x7 + k[3]);
    STEP_SAMP_BY(x8 + k[4]);        STEP_SAMP_BY(x9 + k[5]);
    STEP_SAMP_BY(x10 + k[6]);       STEP_SAMP_BY(x11 + k[7]);
    STEP_SAMP_BY(x12);              STEP_SAMP_BY(x13);
    STEP_SAMP_BY(x14);              STEP_SAMP_BY(x15);
    #undef STEP_SAMP_BY
    return cnt;
}

template <int TPB, int ITERS_PER_THREAD, bool USE_BYTES>
__global__ void __launch_bounds__(TPB) k_mine_tess_k012_wcompact(
    uint32_t N,
    uint32_t M,
    uint32_t start_nonce,
    const uint32_t *__restrict__ d_act_bits,
    const uint16_t *__restrict__ d_active_id,
    const uint32_t *__restrict__ d_single,
    const uint32_t *__restrict__ d_pair,
    uint32_t       *__restrict__ d_eval_cnt,
    uint32_t       *__restrict__ d_hits,
    uint32_t        max_hits)
{
    extern __shared__ uint32_t s_mem[];
    constexpr uint32_t ACT_WORDS_PAD = USE_BYTES ? 2048u : 256u; // 8KB for bytes, 1KB for bits
    uint32_t *s_act_bits = s_mem;
    uint32_t *s_wq_base  = s_mem + ACT_WORDS_PAD;
    if constexpr (USE_BYTES) {
        uint8_t *s_bytes = reinterpret_cast<uint8_t*>(s_act_bits);
        for (uint32_t i = threadIdx.x; i < N; i += blockDim.x) {
            s_bytes[i] = (uint8_t)((d_act_bits[i >> 5] >> (i & 31u)) & 1u);
        }
    } else {
        const uint32_t act_words = (N + 31u) >> 5;
        for (uint32_t i = threadIdx.x; i < act_words; i += blockDim.x) s_act_bits[i] = d_act_bits[i];
    }
    __syncthreads();

    const uint32_t tid_global = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    uint32_t *wq = s_wq_base + warp * 640;
    int w_head = 0, w_cnt = 0;
    uint32_t local_eval = 0u;

    auto eval_slot = [&](int slot) {
        uint32_t blk[16];
        const uint32_t meta = wq[9 * 64 + slot];
        const uint32_t k = meta & 3u;
        if (k == 2u) {
            const uint32_t s0 = (meta >> 2) & 0xFFFu;
            const uint32_t s1 = (meta >> 14) & 0xFFFu;
            const uint64_t pidx = neb_pair_idx(s0, s1, M);
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_pair + pidx * 8ull);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w;
            blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else if (k == 1u) {
            const uint32_t s0 = (meta >> 2) & 0xFFFu;
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)s0 * 8u);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w;
            blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) blk[i] = c_D0[i];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) blk[8 + i] = wq[i * 64 + slot];
        if (d_b3_ticket_le_fast(blk)) neb_record_hit(wq[8 * 64 + slot], d_hits, max_hits);
    };

    for (int it = 0; it < ITERS_PER_THREAD; ++it) {
        const uint32_t nonce = start_nonce + tid_global + (uint32_t)it * stride;
        uint32_t key[8];
        d_b3_header_key_v3(c_pre, nonce, key);

        uint32_t r0 = 0u, r1 = 0u;
        const int k = USE_BYTES
            ? d_chacha8_filter_k2_bytes(key, N, reinterpret_cast<const uint8_t*>(s_act_bits), r0, r1)
            : d_chacha8_filter_k2_nb(key, N, s_act_bits, r0, r1);
        const bool keep = (k <= 2);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask) {
            const int n_add = __popc(mask);
            const int pos = w_head + w_cnt + __popc(mask & ((1u << lane) - 1u));
            if (keep) {
                uint32_t s0 = (k >= 1) ? (uint32_t)__ldg(&d_active_id[r0]) : 0u;
                uint32_t s1 = (k >= 2) ? (uint32_t)__ldg(&d_active_id[r1]) : 0u;
                if (k == 2 && s0 > s1) { uint32_t t = s0; s0 = s1; s1 = t; }
                const int slot = pos & 63;
                #pragma unroll
                for (int i = 0; i < 8; ++i) wq[i * 64 + slot] = key[i];
                wq[8 * 64 + slot] = nonce;
                wq[9 * 64 + slot] = (uint32_t)k | (s0 << 2) | (s1 << 14);
                local_eval++;
            }
            w_cnt += n_add;
            __syncwarp();
            if (w_cnt >= 32) {
                eval_slot((w_head + lane) & 63);
                w_head = (w_head + 32) & 63;
                w_cnt -= 32;
                __syncwarp();
            }
        }
    }
    if (lane < w_cnt) {
        eval_slot((w_head + lane) & 63);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_eval += __shfl_xor_sync(0xFFFFFFFFu, local_eval, off);
    if (lane == 0 && local_eval) atomicAdd(d_eval_cnt, local_eval);
}


// ============================================================================
// Pipe A/B Dual-Issue Helpers (FMAHeavy IMAD/IMAD.WIDE + ALU LOP3/SHF/PRMT)
// ============================================================================
__device__ __forceinline__ uint32_t add_fma(uint32_t a, uint32_t b, uint32_t one) {
    uint32_t d;
    asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(one), "r"(b));
    return d;
}

__device__ __forceinline__ uint32_t rotl_fma(uint32_t x, uint32_t pow2_k, uint32_t one) {
    uint64_t prod;
    uint32_t lo, hi, res;
    asm("mul.wide.u32 %0, %1, %2;" : "=l"(prod) : "r"(x), "r"(pow2_k));
    asm("mov.b64 {%0, %1}, %2;"    : "=r"(lo), "=r"(hi) : "l"(prod));
    asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(res) : "r"(lo), "r"(one), "r"(hi));
    return res;
}

__device__ __forceinline__ void d_g3_fma(
    uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d,
    uint32_t mx, uint32_t my, uint32_t one, bool rot7_fma, uint32_t p2_25)
{
    a = add_fma(add_fma(a, b, one), mx, one); d = d_rotr16(d ^ a);
    c = add_fma(c, d, one);                   b = d_rotr12(b ^ c);
    a = add_fma(add_fma(a, b, one), my, one); d = d_rotr8(d ^ a);
    c = add_fma(c, d, one);
    b = rot7_fma ? rotl_fma(b ^ c, p2_25, one) : d_rotr7(b ^ c);
}

__device__ __forceinline__ void d_g3_z0_fma(
    uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d,
    uint32_t one, bool rot7_fma, uint32_t p2_25)
{
    a = add_fma(a, b, one); d = d_rotr16(d ^ a);
    c = add_fma(c, d, one); b = d_rotr12(b ^ c);
    a = add_fma(a, b, one); d = d_rotr8(d ^ a);
    c = add_fma(c, d, one);
    b = rot7_fma ? rotl_fma(b ^ c, p2_25, one) : d_rotr7(b ^ c);
}

__device__ __forceinline__ void d_g3_zx_fma(
    uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d,
    uint32_t my, uint32_t one)
{
    a = add_fma(a, b, one);                   d = d_rotr16(d ^ a);
    c = add_fma(c, d, one);                   b = d_rotr12(b ^ c);
    a = add_fma(add_fma(a, b, one), my, one); d = d_rotr8(d ^ a);
    c = add_fma(c, d, one);                   b = d_rotr7(b ^ c);
}

__device__ __forceinline__ void d_g3_zy_fma(
    uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d,
    uint32_t mx, uint32_t one)
{
    a = add_fma(add_fma(a, b, one), mx, one); d = d_rotr16(d ^ a);
    c = add_fma(c, d, one);                   b = d_rotr12(b ^ c);
    a = add_fma(a, b, one);                   d = d_rotr8(d ^ a);
    c = add_fma(c, d, one);                   b = d_rotr7(b ^ c);
}

template <bool USE_ROT_FMA>
__device__ __forceinline__ void d_b3_header_key_fma(
    const B3HeaderPre &pre, uint32_t nonce, uint32_t key[8], uint32_t one, uint32_t p2_25)
{
    uint32_t m0 = pre.m0, m1 = pre.m1, m2 = pre.m2, m3 = nonce;
    uint32_t v0=pre.v0_r0, v4=pre.v4_r0, v8=pre.v8_r0, v12=pre.v12_r0;
    uint32_t v1=pre.v1_init, v5=pre.v5_init, v9=pre.v9_init, v13=pre.v13_init;
    uint32_t v2=pre.v2_r0, v6=pre.v6_r0, v10=pre.v10_r0, v14=pre.v14_r0;
    uint32_t v3=pre.v3_r0, v7=pre.v7_r0, v11=pre.v11_r0, v15=pre.v15_r0;

    // R0
    d_g3_fma(v1, v5, v9, v13, m2, m3, one, USE_ROT_FMA, p2_25);
    d_g3_z0_fma(v0, v5, v10, v15, one, false, p2_25);
    d_g3_z0_fma(v1, v6, v11, v12, one, false, p2_25);
    d_g3_z0_fma(v2, v7, v8,  v13, one, USE_ROT_FMA, p2_25);
    d_g3_z0_fma(v3, v4, v9,  v14, one, false, p2_25);

    // R1
    d_g3_zy_fma(v0,v4,v8,v12, m2, one);
    d_g3_zy_fma(v1,v5,v9,v13, m3, one);
    d_g3_zx_fma(v2,v6,v10,v14,m0, one);
    d_g3_z0_fma(v3,v7,v11,v15, one, USE_ROT_FMA, p2_25);
    d_g3_zy_fma(v0,v5,v10,v15,m1, one);
    d_g3_z0_fma(v1,v6,v11,v12, one, false, p2_25);
    d_g3_z0_fma(v2,v7,v8,v13,  one, USE_ROT_FMA, p2_25);
    d_g3_z0_fma(v3,v4,v9,v14,  one, false, p2_25);

    // R2
    d_g3_zy_fma(v0,v4,v8,v12, m3, one);
    d_g3_z0_fma(v1,v5,v9,v13, one, false, p2_25);
    d_g3_zx_fma(v2,v6,v10,v14,m2, one);
    d_g3_z0_fma(v3,v7,v11,v15, one, USE_ROT_FMA, p2_25);
    d_g3_z0_fma(v0,v5,v10,v15, one, false, p2_25);
    d_g3_zx_fma(v1,v6,v11,v12,m0, one);
    d_g3_z0_fma(v2,v7,v8,v13,  one, USE_ROT_FMA, p2_25);
    d_g3_zx_fma(v3,v4,v9,v14, m1, one);

    // R3
    d_g3_z0_fma(v0,v4,v8,v12, one, false, p2_25);
    d_g3_z0_fma(v1,v5,v9,v13, one, USE_ROT_FMA, p2_25);
    d_g3_zx_fma(v2,v6,v10,v14,m3, one);
    d_g3_z0_fma(v3,v7,v11,v15, one, false, p2_25);
    d_g3_zx_fma(v0,v5,v10,v15,m0, one);
    d_g3_zx_fma(v1,v6,v11,v12,m2, one);
    d_g3_z0_fma(v2,v7,v8,v13,  one, USE_ROT_FMA, p2_25);
    d_g3_zy_fma(v3,v4,v9,v14, m1, one);

    // R4
    d_g3_z0_fma(v0,v4,v8,v12, one, false, p2_25);
    d_g3_z0_fma(v1,v5,v9,v13, one, USE_ROT_FMA, p2_25);
    d_g3_z0_fma(v2,v6,v10,v14,one, false, p2_25);
    d_g3_z0_fma(v3,v7,v11,v15,one, false, p2_25);
    d_g3_zx_fma(v0,v5,v10,v15,m2, one);
    d_g3_zx_fma(v1,v6,v11,v12,m3, one);
    d_g3_fma(v2,v7,v8,v13, m0, m1, one, USE_ROT_FMA, p2_25);
    d_g3_z0_fma(v3,v4,v9,v14, one, false, p2_25);

    // R5
    d_g3_z0_fma(v0,v4,v8,v12, one, false, p2_25);
    d_g3_z0_fma(v1,v5,v9,v13, one, USE_ROT_FMA, p2_25);
    d_g3_z0_fma(v2,v6,v10,v14,one, false, p2_25);
    d_g3_zx_fma(v3,v7,v11,v15,m1, one);
    d_g3_zx_fma(v0,v5,v10,v15,m3, one);
    d_g3_zy_fma(v1,v6,v11,v12,m0, one);
    d_g3_zy_fma(v2,v7,v8,v13, m2, one);
    d_g3_z0_fma(v3,v4,v9,v14, one, USE_ROT_FMA, p2_25);

    // R6
    d_g3_z0_fma(v0,v4,v8,v12, one, false, p2_25);
    d_g3_zx_fma(v1,v5,v9,v13, m0, one);
    d_g3_zy_fma(v2,v6,v10,v14,m1, one);
    d_g3_z0_fma(v3,v7,v11,v15,one, USE_ROT_FMA, p2_25);
    d_g3_z0_fma(v0,v5,v10,v15,one, false, p2_25);
    d_g3_zy_fma(v1,v6,v11,v12,m2, one);
    d_g3_zy_fma(v2,v7,v8,v13, m3, one);
    d_g3_z0_fma(v3,v4,v9,v14, one, false, p2_25);

    key[0]=v0^v8; key[1]=v1^v9; key[2]=v2^v10; key[3]=v3^v11;
    key[4]=v4^v12;key[5]=v5^v13;key[6]=v6^v14; key[7]=v7^v15;
}

template <bool USE_ROT_FMA>
__device__ __forceinline__ int d_chacha8_filter_k2_bytes_fma(
    const uint32_t k[8], uint32_t N,
    const uint8_t *__restrict__ act_bytes,
    uint32_t &r0, uint32_t &r1,
    uint32_t one, uint32_t p2_7)
{
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=0u, x13=0u, x14=0u, x15=0u;

    // Interleaved 4-QR phase helper (cuts dependency chains + balances Pipe A IMAD & Pipe B ALU)
    #define CQR4_INTERLEAVE_Z(a0,b0,c0,d0, a1,b1,c1,d1, a2,b2,c2,d2, a3,b3,c3,d3) \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotr16(a0);       d1=d_rotr16(a1);       d2=d_rotr16(a2);       d3=d_rotr16(a3);       \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl12(b0^c0);    b1=d_rotl12(b1^c1);    b2=d_rotl12(b2^c2);    b3=d_rotl12(b3^c3);    \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotl8(d0^a0);     d1=d_rotl8(d1^a1);     d2=d_rotl8(d2^a2);     d3=d_rotl8(d3^a3);     \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        if constexpr (USE_ROT_FMA) { \
            b0=rotl_fma(b0^c0, p2_7, one); b1=rotl_fma(b1^c1, p2_7, one); \
            b2=rotl_fma(b2^c2, p2_7, one); b3=rotl_fma(b3^c3, p2_7, one); \
        } else { \
            b0=d_rotl7(b0^c0); b1=d_rotl7(b1^c1); b2=d_rotl7(b2^c2); b3=d_rotl7(b3^c3); \
        }

    #define CQR4_INTERLEAVE(a0,b0,c0,d0, a1,b1,c1,d1, a2,b2,c2,d2, a3,b3,c3,d3) \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotr16(d0^a0);    d1=d_rotr16(d1^a1);    d2=d_rotr16(d2^a2);    d3=d_rotr16(d3^a3);    \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl12(b0^c0);    b1=d_rotl12(b1^c1);    b2=d_rotl12(b2^c2);    b3=d_rotl12(b3^c3);    \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotl8(d0^a0);     d1=d_rotl8(d1^a1);     d2=d_rotl8(d2^a2);     d3=d_rotl8(d3^a3);     \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        if constexpr (USE_ROT_FMA) { \
            b0=rotl_fma(b0^c0, p2_7, one); b1=rotl_fma(b1^c1, p2_7, one); \
            b2=rotl_fma(b2^c2, p2_7, one); b3=rotl_fma(b3^c3, p2_7, one); \
        } else { \
            b0=d_rotl7(b0^c0); b1=d_rotl7(b1^c1); b2=d_rotl7(b2^c2); b3=d_rotl7(b3^c3); \
        }

    CQR4_INTERLEAVE_Z(x0,x4,x8,x12, x1,x5,x9,x13, x2,x6,x10,x14, x3,x7,x11,x15);
    CQR4_INTERLEAVE  (x0,x5,x10,x15, x1,x6,x11,x12, x2,x7,x8,x13, x3,x4,x9,x14);
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        CQR4_INTERLEAVE(x0,x4,x8,x12, x1,x5,x9,x13, x2,x6,x10,x14, x3,x7,x11,x15);
        CQR4_INTERLEAVE(x0,x5,x10,x15, x1,x6,x11,x12, x2,x7,x8,x13, x3,x4,x9,x14);
    }
    #undef CQR4_INTERLEAVE_Z
    #undef CQR4_INTERLEAVE

    int cnt = 0;
    #define STEP_SAMP_FMA(uval) do { \
        const uint32_t _idx = __umulhi((uval), N); \
        const uint32_t _bit = (uint32_t)act_bytes[_idx]; \
        if (_bit) { \
            if (cnt == 0) r0 = _idx; \
            if (cnt == 1) r1 = _idx; \
        } \
        cnt += (int)_bit; \
    } while (0)

    STEP_SAMP_FMA(add_fma(x0, 0x61707865u, one)); STEP_SAMP_FMA(add_fma(x1, 0x3320646eu, one));
    STEP_SAMP_FMA(add_fma(x2, 0x79622d32u, one)); STEP_SAMP_FMA(add_fma(x3, 0x6b206574u, one));
    STEP_SAMP_FMA(add_fma(x4, k[0], one));        STEP_SAMP_FMA(add_fma(x5, k[1], one));
    STEP_SAMP_FMA(add_fma(x6, k[2], one));        STEP_SAMP_FMA(add_fma(x7, k[3], one));
    STEP_SAMP_FMA(add_fma(x8, k[4], one));        STEP_SAMP_FMA(add_fma(x9, k[5], one));
    STEP_SAMP_FMA(add_fma(x10, k[6], one));       STEP_SAMP_FMA(add_fma(x11, k[7], one));
    STEP_SAMP_FMA(x12);                           STEP_SAMP_FMA(x13);
    STEP_SAMP_FMA(x14);                           STEP_SAMP_FMA(x15);
    #undef STEP_SAMP_FMA
    return cnt;
}

template <bool USE_ROT_FMA>
__device__ __forceinline__ bool d_b3_ticket_le_fast_fma(
    const uint32_t blk[16], uint32_t one, uint32_t p2_25)
{
    uint32_t m0=blk[0],  m1=blk[1],  m2=blk[2],  m3=blk[3],
             m4=blk[4],  m5=blk[5],  m6=blk[6],  m7=blk[7],
             m8=blk[8],  m9=blk[9],  m10=blk[10],m11=blk[11],
             m12=blk[12],m13=blk[13],m14=blk[14],m15=blk[15];
    uint32_t v0=0x6A09E667u, v1=0xBB67AE85u, v2=0x3C6EF372u, v3=0xA54FF53Au,
             v4=0x510E527Fu, v5=0x9B05688Cu, v6=0x1F83D9ABu, v7=0x5BE0CD19u,
             v8=0x6A09E667u, v9=0xBB67AE85u, v10=0x3C6EF372u, v11=0xA54FF53Au,
             v12=0u, v13=0u, v14=64u, v15=11u;
    #define B3R_FMA(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15) \
        d_g3_fma(v0,v4,v8,v12,  a0, a1, one, USE_ROT_FMA, p2_25);  d_g3_fma(v1,v5,v9,v13,  a2, a3, one, false, p2_25); \
        d_g3_fma(v2,v6,v10,v14, a4, a5, one, false, p2_25);        d_g3_fma(v3,v7,v11,v15, a6, a7, one, false, p2_25); \
        d_g3_fma(v0,v5,v10,v15, a8, a9, one, false, p2_25);        d_g3_fma(v1,v6,v11,v12, a10,a11,one, false, p2_25); \
        d_g3_fma(v2,v7,v8,v13,  a12,a13,one, false, p2_25);        d_g3_fma(v3,v4,v9,v14,  a14,a15,one, false, p2_25);
    B3R_FMA(m0,m1,m2,m3,m4,m5,m6,m7,m8,m9,m10,m11,m12,m13,m14,m15);
    B3R_FMA(m2,m6,m3,m10,m7,m0,m4,m13,m1,m11,m12,m5,m9,m14,m15,m8);
    B3R_FMA(m3,m4,m10,m12,m13,m2,m7,m14,m6,m5,m9,m0,m11,m15,m8,m1);
    B3R_FMA(m10,m7,m12,m9,m14,m3,m13,m15,m4,m0,m11,m2,m5,m8,m1,m6);
    B3R_FMA(m12,m13,m9,m11,m15,m10,m14,m8,m7,m2,m5,m3,m0,m1,m6,m4);
    B3R_FMA(m9,m14,m11,m5,m8,m12,m15,m1,m13,m3,m0,m10,m2,m6,m4,m7);
    #undef B3R_FMA

    d_g3_fma(v0,v4,v8,v12,  m11, m15, one, false, p2_25);
    d_g3_fma(v1,v5,v9,v13,  m5,  m0,  one, false, p2_25);
    d_g3_fma(v2,v6,v10,v14, m1,  m9,  one, false, p2_25);
    d_g3_fma(v3,v7,v11,v15, m8,  m6,  one, false, p2_25);
    d_g3_fma(v0,v5,v10,v15, m14, m10, one, false, p2_25);
    d_g3_fma(v2,v7,v8,v13,  m3,  m4,  one, false, p2_25);
    const uint32_t t7 = v7 ^ v15;
    if (t7 > c_bound[7]) return false;
    if (t7 < c_bound[7]) return true;

    d_g3_fma(v1,v6,v11,v12, m2,  m12, one, false, p2_25);
    d_g3_fma(v3,v4,v9,v14,  m7,  m13, one, false, p2_25);
    uint32_t tkt[8];
    tkt[0]=v0^v8; tkt[1]=v1^v9; tkt[2]=v2^v10; tkt[3]=v3^v11;
    tkt[4]=v4^v12;tkt[5]=v5^v13;tkt[6]=v6^v14; tkt[7]=t7;
    #pragma unroll
    for (int w = 6; w >= 0; --w) {
        if (tkt[w] != c_bound[w]) return tkt[w] < c_bound[w];
    }
    return true;
}

template <int TPB, int ITERS_PER_THREAD, bool USE_ROT_FMA>
__global__ void __launch_bounds__(TPB) k_mine_tess_k012_wcompact_imad(
    uint32_t N,
    uint32_t M,
    uint32_t start_nonce,
    const uint32_t *__restrict__ d_act_bits,
    const uint16_t *__restrict__ d_active_id,
    const uint32_t *__restrict__ d_single,
    const uint32_t *__restrict__ d_pair,
    uint32_t       *__restrict__ d_eval_cnt,
    uint32_t       *__restrict__ d_hits,
    uint32_t        max_hits,
    uint32_t        k_one,
    uint32_t        k_p2_7,
    uint32_t        k_p2_25)
{
    extern __shared__ uint32_t s_mem[];
    uint32_t *s_act_bits = s_mem;
    uint32_t *s_wq_base  = s_mem + 2048u;
    uint8_t *s_bytes = reinterpret_cast<uint8_t*>(s_act_bits);
    for (uint32_t i = threadIdx.x; i < N; i += blockDim.x) {
        s_bytes[i] = (uint8_t)((d_act_bits[i >> 5] >> (i & 31u)) & 1u);
    }
    __syncthreads();

    const uint32_t tid_global = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    uint32_t *wq = s_wq_base + warp * 640;
    int w_head = 0, w_cnt = 0;
    uint32_t local_eval = 0u;

    auto eval_slot = [&](int slot) {
        uint32_t blk[16];
        const uint32_t meta = wq[9 * 64 + slot];
        const uint32_t k = meta & 3u;
        if (k == 2u) {
            const uint32_t s0 = (meta >> 2) & 0xFFFu;
            const uint32_t s1 = (meta >> 14) & 0xFFFu;
            const uint64_t pidx = neb_pair_idx(s0, s1, M);
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_pair + pidx * 8ull);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w;
            blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else if (k == 1u) {
            const uint32_t s0 = (meta >> 2) & 0xFFFu;
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)s0 * 8u);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w;
            blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) blk[i] = c_D0[i];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) blk[8 + i] = wq[i * 64 + slot];
        if (d_b3_ticket_le_fast_fma<USE_ROT_FMA>(blk, k_one, k_p2_25)) {
            neb_record_hit(wq[8 * 64 + slot], d_hits, max_hits);
        }
    };

    for (int it = 0; it < ITERS_PER_THREAD; ++it) {
        const uint32_t nonce = start_nonce + tid_global + (uint32_t)it * stride;
        uint32_t key[8];
        d_b3_header_key_fma<USE_ROT_FMA>(c_pre, nonce, key, k_one, k_p2_25);

        uint32_t r0 = 0u, r1 = 0u;
        const int k = d_chacha8_filter_k2_bytes_fma<USE_ROT_FMA>(key, N, s_bytes, r0, r1, k_one, k_p2_7);
        const bool keep = (k <= 2);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask) {
            const int n_add = __popc(mask);
            const int pos = w_head + w_cnt + __popc(mask & ((1u << lane) - 1u));
            if (keep) {
                uint32_t s0 = (k >= 1) ? (uint32_t)__ldg(&d_active_id[r0]) : 0u;
                uint32_t s1 = (k >= 2) ? (uint32_t)__ldg(&d_active_id[r1]) : 0u;
                if (k == 2 && s0 > s1) { uint32_t t = s0; s0 = s1; s1 = t; }
                const int slot = pos & 63;
                #pragma unroll
                for (int i = 0; i < 8; ++i) wq[i * 64 + slot] = key[i];
                wq[8 * 64 + slot] = nonce;
                wq[9 * 64 + slot] = (uint32_t)k | (s0 << 2) | (s1 << 14);
                local_eval++;
            }
            w_cnt += n_add;
            __syncwarp();
            if (w_cnt >= 32) {
                eval_slot((w_head + lane) & 63);
                w_head = (w_head + 32) & 63;
                w_cnt -= 32;
                __syncwarp();
            }
        }
    }
    if (lane < w_cnt) {
        eval_slot((w_head + lane) & 63);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_eval += __shfl_xor_sync(0xFFFFFFFFu, local_eval, off);
    if (lane == 0 && local_eval) atomicAdd(d_eval_cnt, local_eval);
}

// ============================================================================
// v3 A/B Tunable Scanner for Blackwell sm_120 (Optimizations 1-3)
// ACT_MODE: 0=1KB bitset, 1=8KB bytes, 2=16KB fused uint16 aid (0 global reads)
// ALU_MODE: 0=Pure native IADD3 + 4-QR interleave, 1=Hybrid (B3 IADD3 + ChaCha IMAD), 2=All IMAD
// ============================================================================
template <int ACT_MODE, bool USE_IMAD_ADD>
__device__ __forceinline__ int d_chacha8_k2_v3(
    const uint32_t k[8], uint32_t N,
    const void *__restrict__ s_tbl,
    uint32_t &r0, uint32_t &r1,
    uint32_t one)
{
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=0u, x13=0u, x14=0u, x15=0u;

    auto vadd = [&](uint32_t a, uint32_t b) -> uint32_t {
        if constexpr (USE_IMAD_ADD) return add_fma(a, b, one);
        else return a + b;
    };

    #define CQR4_V3_Z(a0,b0,c0,d0, a1,b1,c1,d1, a2,b2,c2,d2, a3,b3,c3,d3) \
        a0=vadd(a0,b0); a1=vadd(a1,b1); a2=vadd(a2,b2); a3=vadd(a3,b3); \
        d0=d_rotr16(a0); d1=d_rotr16(a1); d2=d_rotr16(a2); d3=d_rotr16(a3); \
        c0=vadd(c0,d0); c1=vadd(c1,d1); c2=vadd(c2,d2); c3=vadd(c3,d3); \
        b0=d_rotl12(b0^c0); b1=d_rotl12(b1^c1); b2=d_rotl12(b2^c2); b3=d_rotl12(b3^c3); \
        a0=vadd(a0,b0); a1=vadd(a1,b1); a2=vadd(a2,b2); a3=vadd(a3,b3); \
        d0=d_rotl8(d0^a0); d1=d_rotl8(d1^a1); d2=d_rotl8(d2^a2); d3=d_rotl8(d3^a3); \
        c0=vadd(c0,d0); c1=vadd(c1,d1); c2=vadd(c2,d2); c3=vadd(c3,d3); \
        b0=d_rotl7(b0^c0); b1=d_rotl7(b1^c1); b2=d_rotl7(b2^c2); b3=d_rotl7(b3^c3);

    #define CQR4_V3(a0,b0,c0,d0, a1,b1,c1,d1, a2,b2,c2,d2, a3,b3,c3,d3) \
        a0=vadd(a0,b0); a1=vadd(a1,b1); a2=vadd(a2,b2); a3=vadd(a3,b3); \
        d0=d_rotr16(d0^a0); d1=d_rotr16(d1^a1); d2=d_rotr16(d2^a2); d3=d_rotr16(d3^a3); \
        c0=vadd(c0,d0); c1=vadd(c1,d1); c2=vadd(c2,d2); c3=vadd(c3,d3); \
        b0=d_rotl12(b0^c0); b1=d_rotl12(b1^c1); b2=d_rotl12(b2^c2); b3=d_rotl12(b3^c3); \
        a0=vadd(a0,b0); a1=vadd(a1,b1); a2=vadd(a2,b2); a3=vadd(a3,b3); \
        d0=d_rotl8(d0^a0); d1=d_rotl8(d1^a1); d2=d_rotl8(d2^a2); d3=d_rotl8(d3^a3); \
        c0=vadd(c0,d0); c1=vadd(c1,d1); c2=vadd(c2,d2); c3=vadd(c3,d3); \
        b0=d_rotl7(b0^c0); b1=d_rotl7(b1^c1); b2=d_rotl7(b2^c2); b3=d_rotl7(b3^c3);

    CQR4_V3_Z(x0,x4,x8,x12, x1,x5,x9,x13, x2,x6,x10,x14, x3,x7,x11,x15);
    CQR4_V3  (x0,x5,x10,x15, x1,x6,x11,x12, x2,x7,x8,x13, x3,x4,x9,x14);
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        CQR4_V3(x0,x4,x8,x12, x1,x5,x9,x13, x2,x6,x10,x14, x3,x7,x11,x15);
        CQR4_V3(x0,x5,x10,x15, x1,x6,x11,x12, x2,x7,x8,x13, x3,x4,x9,x14);
    }
    #undef CQR4_V3_Z
    #undef CQR4_V3

    int cnt = 0;
    auto check_word = [&](uint32_t uval) {
        const uint32_t _idx = __umulhi(uval, N);
        uint32_t _bit = 0u, _outv = _idx;
        if constexpr (ACT_MODE == 0) {
            const uint32_t *bits = reinterpret_cast<const uint32_t*>(s_tbl);
            _bit = (bits[_idx >> 5] >> (_idx & 31u)) & 1u;
        } else if constexpr (ACT_MODE == 1) {
            const uint8_t *bytes = reinterpret_cast<const uint8_t*>(s_tbl);
            _bit = (uint32_t)bytes[_idx];
        } else {
            const uint16_t *aids = reinterpret_cast<const uint16_t*>(s_tbl);
            const uint16_t aid = aids[_idx];
            _bit = (aid != 0xFFFFu) ? 1u : 0u;
            _outv = (uint32_t)aid;
        }
        if (_bit) {
            if (cnt == 0) r0 = _outv;
            if (cnt == 1) r1 = _outv;
        }
        cnt += (int)_bit;
    };

    check_word(vadd(x0, 0x61707865u)); check_word(vadd(x1, 0x3320646eu));
    check_word(vadd(x2, 0x79622d32u)); check_word(vadd(x3, 0x6b206574u));
    check_word(vadd(x4, k[0]));        check_word(vadd(x5, k[1]));
    check_word(vadd(x6, k[2]));        check_word(vadd(x7, k[3]));
    check_word(vadd(x8, k[4]));        check_word(vadd(x9, k[5]));
    check_word(vadd(x10, k[6]));       check_word(vadd(x11, k[7]));
    check_word(x12);                   check_word(x13);
    check_word(x14);                   check_word(x15);
    return cnt;
}

template <int TPB, int ITERS_PER_THREAD, int ACT_MODE, int ALU_MODE>
__global__ void __launch_bounds__(TPB) k_mine_tess_v3(
    uint32_t N,
    uint32_t M,
    uint32_t start_nonce,
    const uint32_t *__restrict__ d_act_bits,
    const uint16_t *__restrict__ d_active_id,
    const uint32_t *__restrict__ d_single,
    const uint32_t *__restrict__ d_pair,
    uint32_t       *__restrict__ d_eval_cnt,
    uint32_t       *__restrict__ d_hits,
    uint32_t        max_hits,
    uint32_t        k_one)
{
    extern __shared__ uint32_t s_mem[];
    constexpr uint32_t TBL_WORDS = (ACT_MODE == 0) ? 256u : ((ACT_MODE == 1) ? 2048u : 4096u);
    uint32_t *s_tbl     = s_mem;
    uint32_t *s_wq_base = s_mem + TBL_WORDS;

    if constexpr (ACT_MODE == 0) {
        const uint32_t act_words = (N + 31u) >> 5;
        for (uint32_t i = threadIdx.x; i < act_words; i += TPB) s_tbl[i] = d_act_bits[i];
    } else if constexpr (ACT_MODE == 1) {
        uint8_t *s_bytes = reinterpret_cast<uint8_t*>(s_tbl);
        for (uint32_t i = threadIdx.x; i < N; i += TPB) {
            s_bytes[i] = (uint8_t)((d_act_bits[i >> 5] >> (i & 31u)) & 1u);
        }
    } else {
        uint16_t *s_aid = reinterpret_cast<uint16_t*>(s_tbl);
        for (uint32_t i = threadIdx.x; i < N; i += TPB) s_aid[i] = d_active_id[i];
    }
    __syncthreads();

    const uint32_t tid_global = blockIdx.x * TPB + threadIdx.x;
    const uint32_t stride = gridDim.x * TPB;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    uint32_t *wq = s_wq_base + warp * 640;
    int w_head = 0, w_cnt = 0;
    uint32_t local_eval = 0u;

    auto eval_slot = [&](int slot) {
        uint32_t blk[16];
        const uint32_t meta = wq[9 * 64 + slot];
        const uint32_t k = meta & 3u;
        if (k == 2u) {
            const uint32_t s0 = (meta >> 2) & 0xFFFu;
            const uint32_t s1 = (meta >> 14) & 0xFFFu;
            const uint64_t pidx = neb_pair_idx(s0, s1, M);
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_pair + pidx * 8ull);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w;
            blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else if (k == 1u) {
            const uint32_t s0 = (meta >> 2) & 0xFFFu;
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)s0 * 8u);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w;
            blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) blk[i] = c_D0[i];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) blk[8 + i] = wq[i * 64 + slot];
        bool hit = false;
        if constexpr (ALU_MODE == 2) hit = d_b3_ticket_le_fast_fma<false>(blk, k_one, 1u);
        else hit = d_b3_ticket_le_fast(blk);
        if (hit) neb_record_hit(wq[8 * 64 + slot], d_hits, max_hits);
    };

    for (int it = 0; it < ITERS_PER_THREAD; ++it) {
        const uint32_t nonce = start_nonce + tid_global + (uint32_t)it * stride;
        uint32_t key[8];
        if constexpr (ALU_MODE == 2) d_b3_header_key_fma<false>(c_pre, nonce, key, k_one, 1u);
        else d_b3_header_key_v3(c_pre, nonce, key);

        uint32_t r0 = 0u, r1 = 0u;
        constexpr bool CHACHA_IMAD = (ALU_MODE != 0);
        const int k = d_chacha8_k2_v3<ACT_MODE, CHACHA_IMAD>(key, N, s_tbl, r0, r1, k_one);
        const bool keep = (k <= 2);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask) {
            const int n_add = __popc(mask);
            const int pos = w_head + w_cnt + __popc(mask & ((1u << lane) - 1u));
            if (keep) {
                uint32_t s0 = 0u, s1 = 0u;
                if constexpr (ACT_MODE == 2) {
                    s0 = (k >= 1) ? r0 : 0u;
                    s1 = (k >= 2) ? r1 : 0u;
                } else {
                    s0 = (k >= 1) ? (uint32_t)__ldg(&d_active_id[r0]) : 0u;
                    s1 = (k >= 2) ? (uint32_t)__ldg(&d_active_id[r1]) : 0u;
                }
                if (k == 2 && s0 > s1) { uint32_t t = s0; s0 = s1; s1 = t; }
                const int slot = pos & 63;
                #pragma unroll
                for (int i = 0; i < 8; ++i) wq[i * 64 + slot] = key[i];
                wq[8 * 64 + slot] = nonce;
                wq[9 * 64 + slot] = (uint32_t)k | (s0 << 2) | (s1 << 14);
                local_eval++;
            }
            w_cnt += n_add;
            __syncwarp();
            if (w_cnt >= 32) {
                eval_slot((w_head + lane) & 63);
                w_head = (w_head + 32) & 63;
                w_cnt -= 32;
                __syncwarp();
            }
        }
    }
    if (lane < w_cnt) {
        eval_slot((w_head + lane) & 63);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_eval += __shfl_xor_sync(0xFFFFFFFFu, local_eval, off);
    if (lane == 0 && local_eval) atomicAdd(d_eval_cnt, local_eval);
}

// ============================================================================

// ============================================================================
// v4 Optimizations A-D on sm_89 (Branchless shl.b32 + LDS.128 + L1 Tables + B3 Trim)
// ============================================================================
struct B3HeaderPreV4 {
    uint32_t m0, m1, m2;
    uint32_t v0_r0, v4_r0, v8_r0, v12_r0;
    uint32_t v1_h0, v5_h0, v9_h0, v13_h0;
    uint32_t v2_r0, v6_r0, v10_r0, v14_r0;
    uint32_t v3_r0, v7_r0, v11_r0, v15_r0;
};
__constant__ B3HeaderPreV4 c_pre_v4;

struct B3HeaderPreV5 {
    uint32_t m0, m1, m2;
    uint32_t v0_r0, v4_r0, v6_r0, v8_r0, v12_r0;
    uint32_t v1_5_sum, v5_h0, v9_h0, v13_h0;
    uint32_t v2_7_sum, v7_r0, v10_r0;
    uint32_t v3_4_sum, v11_r0, v14_d3, v15_r0;
};
__constant__ B3HeaderPreV5 c_pre_v5;

__device__ __forceinline__ void d_g3_z0_v5(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t one) {
    a = add_fma(a, b, one); d = d_rotr16(d ^ a);
    c = add_fma(c, d, one); b = d_rotr12(b ^ c);
    a = add_fma(a, b, one); d = d_rotr8(d ^ a);
    c = add_fma(c, d, one); b = d_rotr7(b ^ c);
}
__device__ __forceinline__ void d_g3_zx_v5(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t my, uint32_t one) {
    a = add_fma(a, b, one);                   d = d_rotr16(d ^ a);
    c = add_fma(c, d, one);                   b = d_rotr12(b ^ c);
    a = add_fma(add_fma(a, b, one), my, one); d = d_rotr8(d ^ a);
    c = add_fma(c, d, one);                   b = d_rotr7(b ^ c);
}
__device__ __forceinline__ void d_g3_zy_v5(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t mx, uint32_t one) {
    a = add_fma(add_fma(a, b, one), mx, one); d = d_rotr16(d ^ a);
    c = add_fma(c, d, one);                   b = d_rotr12(b ^ c);
    a = add_fma(a, b, one);                   d = d_rotr8(d ^ a);
    c = add_fma(c, d, one);                   b = d_rotr7(b ^ c);
}

__device__ __forceinline__ void d_b3_header_key_fma_v5(uint32_t nonce, uint32_t key[8], uint32_t one) {
    const B3HeaderPreV5 &pre = c_pre_v5;
    uint32_t m0 = pre.m0, m1 = pre.m1, m2 = pre.m2, m3 = nonce;
    uint32_t v0=pre.v0_r0, v4=pre.v4_r0, v6=pre.v6_r0, v8=pre.v8_r0, v12=pre.v12_r0;
    uint32_t v1, v5=pre.v5_h0, v9=pre.v9_h0, v13=pre.v13_h0;
    uint32_t v2, v7=pre.v7_r0, v10=pre.v10_r0;
    uint32_t v3, v11=pre.v11_r0, v14, v15=pre.v15_r0;

    v1  = add_fma(pre.v1_5_sum, m3, one);
    v13 = d_rotr8(v13 ^ v1);
    v9  = add_fma(v9, v13, one);
    v5  = d_rotr7(v5 ^ v9);

    d_g3_z0_v5(v0, v5, v10, v15, one);
    d_g3_z0_v5(v1, v6, v11, v12, one);

    v2 = pre.v2_7_sum; v13 = d_rotr16(v13 ^ v2);
    v8 = add_fma(v8, v13, one); v7 = d_rotr12(v7 ^ v8);
    v2 = add_fma(v2, v7, one);  v13 = d_rotr8(v13 ^ v2);
    v8 = add_fma(v8, v13, one); v7 = d_rotr7(v7 ^ v8);

    v3 = pre.v3_4_sum; v14 = pre.v14_d3;
    v9 = add_fma(v9, v14, one); v4 = d_rotr12(v4 ^ v9);
    v3 = add_fma(v3, v4, one);  v14 = d_rotr8(v14 ^ v3);
    v9 = add_fma(v9, v14, one); v4 = d_rotr7(v4 ^ v9);

    d_g3_zy_v5(v0,v4,v8,v12, m2, one); d_g3_zy_v5(v1,v5,v9,v13, m3, one);
    d_g3_zx_v5(v2,v6,v10,v14,m0, one); d_g3_z0_v5(v3,v7,v11,v15,    one);
    d_g3_zy_v5(v0,v5,v10,v15,m1, one); d_g3_z0_v5(v1,v6,v11,v12,    one);
    d_g3_z0_v5(v2,v7,v8,v13,     one); d_g3_z0_v5(v3,v4,v9,v14,     one);

    d_g3_zy_v5(v0,v4,v8,v12, m3, one); d_g3_z0_v5(v1,v5,v9,v13,     one);
    d_g3_zx_v5(v2,v6,v10,v14,m2, one); d_g3_z0_v5(v3,v7,v11,v15,    one);
    d_g3_z0_v5(v0,v5,v10,v15,    one); d_g3_zx_v5(v1,v6,v11,v12,m0, one);
    d_g3_z0_v5(v2,v7,v8,v13,     one); d_g3_zx_v5(v3,v4,v9,v14, m1, one);

    d_g3_z0_v5(v0,v4,v8,v12,     one); d_g3_z0_v5(v1,v5,v9,v13,     one);
    d_g3_zx_v5(v2,v6,v10,v14,m3, one); d_g3_z0_v5(v3,v7,v11,v15,    one);
    d_g3_zx_v5(v0,v5,v10,v15,m0, one); d_g3_zx_v5(v1,v6,v11,v12,m2, one);
    d_g3_z0_v5(v2,v7,v8,v13,     one); d_g3_zy_v5(v3,v4,v9,v14, m1, one);

    d_g3_z0_v5(v0,v4,v8,v12,     one); d_g3_z0_v5(v1,v5,v9,v13,     one);
    d_g3_z0_v5(v2,v6,v10,v14,    one); d_g3_z0_v5(v3,v7,v11,v15,    one);
    d_g3_zx_v5(v0,v5,v10,v15,m2, one); d_g3_zx_v5(v1,v6,v11,v12,m3, one);
    d_g3_fma(v2,v7,v8,v13,m0,m1,one,false,1u); d_g3_z0_v5(v3,v4,v9,v14, one);

    d_g3_z0_v5(v0,v4,v8,v12,     one); d_g3_z0_v5(v1,v5,v9,v13,     one);
    d_g3_z0_v5(v2,v6,v10,v14,    one); d_g3_zx_v5(v3,v7,v11,v15,m1, one);
    d_g3_zx_v5(v0,v5,v10,v15,m3, one); d_g3_zy_v5(v1,v6,v11,v12,m0, one);
    d_g3_zy_v5(v2,v7,v8,v13, m2, one); d_g3_z0_v5(v3,v4,v9,v14,     one);

    d_g3_z0_v5(v0,v4,v8,v12,     one); d_g3_zx_v5(v1,v5,v9,v13, m0, one);
    d_g3_zy_v5(v2,v6,v10,v14,m1, one); d_g3_z0_v5(v3,v7,v11,v15,    one);
    d_g3_z0_v5(v0,v5,v10,v15,    one); d_g3_zy_v5(v1,v6,v11,v12,m2, one);
    d_g3_zy_v5(v2,v7,v8,v13, m3, one); d_g3_z0_v5(v3,v4,v9,v14,     one);

    key[0]=v0^v8; key[1]=v1^v9; key[2]=v2^v10; key[3]=v3^v11;
    key[4]=v4^v12;key[5]=v5^v13;key[6]=v6^v14; key[7]=v7^v15;
}

__device__ __forceinline__ bool d_b3_ticket_le_fast_v5(const uint32_t blk[16], uint32_t one) {
    uint32_t m0=blk[0],  m1=blk[1],  m2=blk[2],  m3=blk[3],
             m4=blk[4],  m5=blk[5],  m6=blk[6],  m7=blk[7],
             m8=blk[8],  m9=blk[9],  m10=blk[10],m11=blk[11],
             m12=blk[12],m13=blk[13],m14=blk[14],m15=blk[15];
    uint32_t v0=0x6A09E667u, v1=0xBB67AE85u, v2=0x3C6EF372u, v3=0xA54FF53Au,
             v4=0x510E527Fu, v5=0x9B05688Cu, v6=0x1F83D9ABu, v7=0x5BE0CD19u,
             v8=0x6A09E667u, v9=0xBB67AE85u, v10=0x3C6EF372u, v11=0xA54FF53Au,
             v12=0u, v13=0u, v14=64u, v15=11u;

    v0 = add_fma(0xBB1838E6u, m0, one); v12 = d_rotr16(v0);
    v8 = add_fma(v8, v12, one);         v4  = d_rotr12(v4 ^ v8);
    v0 = add_fma(add_fma(v0, v4, one), m1, one); v12 = d_rotr8(v12 ^ v0);
    v8 = add_fma(v8, v12, one);         v4  = d_rotr7(v4 ^ v8);

    v1 = add_fma(0x566D1711u, m2, one); v13 = d_rotr16(v1);
    v9 = add_fma(v9, v13, one);         v5  = d_rotr12(v5 ^ v9);
    v1 = add_fma(add_fma(v1, v5, one), m3, one); v13 = d_rotr8(v13 ^ v1);
    v9 = add_fma(v9, v13, one);         v5  = d_rotr7(v5 ^ v9);

    v2 = add_fma(0x5BF2CD1Du, m4, one); v14 = d_rotr16(64u ^ v2);
    v10 = add_fma(v10, v14, one);       v6  = d_rotr12(v6 ^ v10);
    v2 = add_fma(add_fma(v2, v6, one), m5, one); v14 = d_rotr8(v14 ^ v2);
    v10 = add_fma(v10, v14, one);       v6  = d_rotr7(v6 ^ v10);

    v3 = add_fma(0x0130C253u, m6, one); v15 = d_rotr16(11u ^ v3);
    v11 = add_fma(v11, v15, one);       v7  = d_rotr12(v7 ^ v11);
    v3 = add_fma(add_fma(v3, v7, one), m7, one); v15 = d_rotr8(v15 ^ v3);
    v11 = add_fma(v11, v15, one);       v7  = d_rotr7(v7 ^ v11);

    d_g3_fma(v0,v5,v10,v15, m8, m9, one, false, 1u);
    d_g3_fma(v1,v6,v11,v12, m10,m11,one, false, 1u);
    d_g3_fma(v2,v7,v8,v13,  m12,m13,one, false, 1u);
    d_g3_fma(v3,v4,v9,v14,  m14,m15,one, false, 1u);

    #define B3R_V5(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15) \
        d_g3_fma(v0,v4,v8,v12,  a0, a1, one, false, 1u); d_g3_fma(v1,v5,v9,v13,  a2, a3, one, false, 1u); \
        d_g3_fma(v2,v6,v10,v14, a4, a5, one, false, 1u); d_g3_fma(v3,v7,v11,v15, a6, a7, one, false, 1u); \
        d_g3_fma(v0,v5,v10,v15, a8, a9, one, false, 1u); d_g3_fma(v1,v6,v11,v12, a10,a11,one, false, 1u); \
        d_g3_fma(v2,v7,v8,v13,  a12,a13,one, false, 1u); d_g3_fma(v3,v4,v9,v14,  a14,a15,one, false, 1u);
    B3R_V5(m2,m6,m3,m10,m7,m0,m4,m13,m1,m11,m12,m5,m9,m14,m15,m8);
    B3R_V5(m3,m4,m10,m12,m13,m2,m7,m14,m6,m5,m9,m0,m11,m15,m8,m1);
    B3R_V5(m10,m7,m12,m9,m14,m3,m13,m15,m4,m0,m11,m2,m5,m8,m1,m6);
    B3R_V5(m12,m13,m9,m11,m15,m10,m14,m8,m7,m2,m5,m3,m0,m1,m6,m4);
    B3R_V5(m9,m14,m11,m5,m8,m12,m15,m1,m13,m3,m0,m10,m2,m6,m4,m7);
    #undef B3R_V5

    d_g3_fma(v0,v4,v8,v12, m11,m15,one,false,1u); d_g3_fma(v1,v5,v9,v13, m5,m0,one,false,1u);
    d_g3_fma(v2,v6,v10,v14,m1,m9,one,false,1u);   d_g3_fma(v3,v7,v11,v15,m8,m6,one,false,1u);
    v0  = add_fma(add_fma(v0, v5, one), m14, one); v15 = d_rotr16(v15 ^ v0);
    v10 = add_fma(v10, v15, one);                  v5  = d_rotr12(v5 ^ v10);
    v0  = add_fma(add_fma(v0, v5, one), m10, one); v15 = d_rotr8(v15 ^ v0);
    d_g3_fma(v2,v7,v8,v13, m3, m4, one, false, 1u);
    const uint32_t t7 = v7 ^ v15;
    if (t7 > c_bound[7]) return false;
    if (t7 < c_bound[7]) return true;
    v10 = add_fma(v10, v15, one); v5 = d_rotr7(v5 ^ v10);
    d_g3_fma(v1,v6,v11,v12, m2,m12,one,false,1u); d_g3_fma(v3,v4,v9,v14, m7,m13,one,false,1u);
    uint32_t tkt[8]={v0^v8,v1^v9,v2^v10,v3^v11,v4^v12,v5^v13,v6^v14,t7};
    #pragma unroll
    for (int w = 6; w >= 0; --w) { if (tkt[w] != c_bound[w]) return tkt[w] < c_bound[w]; }
    return true;
}


__global__ void __launch_bounds__(256) k_build_lookup_tables(
    uint32_t N,
    const uint32_t *__restrict__ d_act_bits,
    const uint16_t *__restrict__ d_aid,
    uint8_t        *__restrict__ d_act_bytes,
    uint16_t       *__restrict__ d_aid_p1)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const uint32_t bit = (d_act_bits[i >> 5] >> (i & 31u)) & 1u;
    d_act_bytes[i] = (uint8_t)bit;
    const uint16_t aid = d_aid[i];
    d_aid_p1[i] = (aid != 0xFFFFu) ? (uint16_t)(aid + 1u) : (uint16_t)0u;
}

__device__ __forceinline__ void d_b3_header_key_fma_v4(
    const B3HeaderPreV4 &pre, uint32_t nonce, uint32_t key[8], uint32_t one)
{
    uint32_t m0 = pre.m0, m1 = pre.m1, m2 = pre.m2, m3 = nonce;
    uint32_t v0=pre.v0_r0, v4=pre.v4_r0, v8=pre.v8_r0, v12=pre.v12_r0;
    uint32_t v1=pre.v1_h0, v5=pre.v5_h0, v9=pre.v9_h0, v13=pre.v13_h0;
    uint32_t v2=pre.v2_r0, v6=pre.v6_r0, v10=pre.v10_r0, v14=pre.v14_r0;
    uint32_t v3=pre.v3_r0, v7=pre.v7_r0, v11=pre.v11_r0, v15=pre.v15_r0;

    // Complete second half of R0 col 1 with m3 = nonce (saved 6 ops from first half!)
    v1  = add_fma(add_fma(v1, v5, one), m3, one);
    v13 = d_rotr8(v13 ^ v1);
    v9  = add_fma(v9, v13, one);
    v5  = d_rotr7(v5 ^ v9);

    d_g3_z0_fma(v0, v5, v10, v15, one, false, 1u);
    d_g3_z0_fma(v1, v6, v11, v12, one, false, 1u);
    d_g3_z0_fma(v2, v7, v8,  v13, one, false, 1u);
    d_g3_z0_fma(v3, v4, v9,  v14, one, false, 1u);

    // R1
    d_g3_zy_fma(v0,v4,v8,v12, m2, one);
    d_g3_zy_fma(v1,v5,v9,v13, m3, one);
    d_g3_zx_fma(v2,v6,v10,v14,m0, one);
    d_g3_z0_fma(v3,v7,v11,v15, one, false, 1u);
    d_g3_zy_fma(v0,v5,v10,v15,m1, one);
    d_g3_z0_fma(v1,v6,v11,v12, one, false, 1u);
    d_g3_z0_fma(v2,v7,v8,v13,  one, false, 1u);
    d_g3_z0_fma(v3,v4,v9,v14,  one, false, 1u);

    // R2
    d_g3_zy_fma(v0,v4,v8,v12, m3, one);
    d_g3_z0_fma(v1,v5,v9,v13, one, false, 1u);
    d_g3_zx_fma(v2,v6,v10,v14,m2, one);
    d_g3_z0_fma(v3,v7,v11,v15, one, false, 1u);
    d_g3_z0_fma(v0,v5,v10,v15, one, false, 1u);
    d_g3_zx_fma(v1,v6,v11,v12,m0, one);
    d_g3_z0_fma(v2,v7,v8,v13,  one, false, 1u);
    d_g3_zx_fma(v3,v4,v9,v14, m1, one);

    // R3
    d_g3_z0_fma(v0,v4,v8,v12, one, false, 1u);
    d_g3_z0_fma(v1,v5,v9,v13, one, false, 1u);
    d_g3_zx_fma(v2,v6,v10,v14,m3, one);
    d_g3_z0_fma(v3,v7,v11,v15, one, false, 1u);
    d_g3_zx_fma(v0,v5,v10,v15,m0, one);
    d_g3_zx_fma(v1,v6,v11,v12,m2, one);
    d_g3_z0_fma(v2,v7,v8,v13,  one, false, 1u);
    d_g3_zy_fma(v3,v4,v9,v14, m1, one);

    // R4
    d_g3_z0_fma(v0,v4,v8,v12, one, false, 1u);
    d_g3_z0_fma(v1,v5,v9,v13, one, false, 1u);
    d_g3_z0_fma(v2,v6,v10,v14,one, false, 1u);
    d_g3_z0_fma(v3,v7,v11,v15,one, false, 1u);
    d_g3_zx_fma(v0,v5,v10,v15,m2, one);
    d_g3_zx_fma(v1,v6,v11,v12,m3, one);
    d_g3_fma(v2,v7,v8,v13, m0, m1, one, false, 1u);
    d_g3_z0_fma(v3,v4,v9,v14, one, false, 1u);

    // R5
    d_g3_z0_fma(v0,v4,v8,v12, one, false, 1u);
    d_g3_z0_fma(v1,v5,v9,v13, one, false, 1u);
    d_g3_z0_fma(v2,v6,v10,v14,one, false, 1u);
    d_g3_zx_fma(v3,v7,v11,v15,m1, one);
    d_g3_zx_fma(v0,v5,v10,v15,m3, one);
    d_g3_zy_fma(v1,v6,v11,v12,m0, one);
    d_g3_zy_fma(v2,v7,v8,v13, m2, one);
    d_g3_z0_fma(v3,v4,v9,v14, one, false, 1u);

    // R6
    d_g3_z0_fma(v0,v4,v8,v12, one, false, 1u);
    d_g3_zx_fma(v1,v5,v9,v13, m0, one);
    d_g3_zy_fma(v2,v6,v10,v14,m1, one);
    d_g3_z0_fma(v3,v7,v11,v15,one, false, 1u);
    d_g3_z0_fma(v0,v5,v10,v15,one, false, 1u);
    d_g3_zy_fma(v1,v6,v11,v12,m2, one);
    d_g3_zy_fma(v2,v7,v8,v13, m3, one);
    d_g3_z0_fma(v3,v4,v9,v14, one, false, 1u);

    key[0]=v0^v8; key[1]=v1^v9; key[2]=v2^v10; key[3]=v3^v11;
    key[4]=v4^v12;key[5]=v5^v13;key[6]=v6^v14; key[7]=v7^v15;
}

__device__ __forceinline__ bool d_b3_ticket_le_fast_v4(const uint32_t blk[16], uint32_t one) {
    uint32_t m0=blk[0],  m1=blk[1],  m2=blk[2],  m3=blk[3],
             m4=blk[4],  m5=blk[5],  m6=blk[6],  m7=blk[7],
             m8=blk[8],  m9=blk[9],  m10=blk[10],m11=blk[11],
             m12=blk[12],m13=blk[13],m14=blk[14],m15=blk[15];
    uint32_t v0=0x6A09E667u, v1=0xBB67AE85u, v2=0x3C6EF372u, v3=0xA54FF53Au,
             v4=0x510E527Fu, v5=0x9B05688Cu, v6=0x1F83D9ABu, v7=0x5BE0CD19u,
             v8=0x6A09E667u, v9=0xBB67AE85u, v10=0x3C6EF372u, v11=0xA54FF53Au,
             v12=0u, v13=0u, v14=64u, v15=11u;
    #define B3R_V4(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15) \
        d_g3_fma(v0,v4,v8,v12,  a0, a1, one, false, 1u);  d_g3_fma(v1,v5,v9,v13,  a2, a3, one, false, 1u); \
        d_g3_fma(v2,v6,v10,v14, a4, a5, one, false, 1u);  d_g3_fma(v3,v7,v11,v15, a6, a7, one, false, 1u); \
        d_g3_fma(v0,v5,v10,v15, a8, a9, one, false, 1u);  d_g3_fma(v1,v6,v11,v12, a10,a11,one, false, 1u); \
        d_g3_fma(v2,v7,v8,v13,  a12,a13,one, false, 1u);  d_g3_fma(v3,v4,v9,v14,  a14,a15,one, false, 1u);
    B3R_V4(m0,m1,m2,m3,m4,m5,m6,m7,m8,m9,m10,m11,m12,m13,m14,m15);
    B3R_V4(m2,m6,m3,m10,m7,m0,m4,m13,m1,m11,m12,m5,m9,m14,m15,m8);
    B3R_V4(m3,m4,m10,m12,m13,m2,m7,m14,m6,m5,m9,m0,m11,m15,m8,m1);
    B3R_V4(m10,m7,m12,m9,m14,m3,m13,m15,m4,m0,m11,m2,m5,m8,m1,m6);
    B3R_V4(m12,m13,m9,m11,m15,m10,m14,m8,m7,m2,m5,m3,m0,m1,m6,m4);
    B3R_V4(m9,m14,m11,m5,m8,m12,m15,m1,m13,m3,m0,m10,m2,m6,m4,m7);
    #undef B3R_V4

    d_g3_fma(v0,v4,v8,v12,  m11, m15, one, false, 1u);
    d_g3_fma(v1,v5,v9,v13,  m5,  m0,  one, false, 1u);
    d_g3_fma(v2,v6,v10,v14, m1,  m9,  one, false, 1u);
    d_g3_fma(v3,v7,v11,v15, m8,  m6,  one, false, 1u);

    // Diag 0 partial (only compute v15, defer v10/v5 unless t7 == c_bound[7])
    v0  = add_fma(add_fma(v0, v5, one), m14, one); v15 = d_rotr16(v15 ^ v0);
    v10 = add_fma(v10, v15, one);                  v5  = d_rotr12(v5 ^ v10);
    v0  = add_fma(add_fma(v0, v5, one), m10, one); v15 = d_rotr8(v15 ^ v0);

    d_g3_fma(v2,v7,v8,v13, m3, m4, one, false, 1u);
    const uint32_t t7 = v7 ^ v15;
    if (t7 > c_bound[7]) return false;
    if (t7 < c_bound[7]) return true;

    v10 = add_fma(v10, v15, one);
    v5  = d_rotr7(v5 ^ v10);
    d_g3_fma(v1,v6,v11,v12, m2,  m12, one, false, 1u);
    d_g3_fma(v3,v4,v9,v14,  m7,  m13, one, false, 1u);
    uint32_t tkt[8];
    tkt[0]=v0^v8; tkt[1]=v1^v9; tkt[2]=v2^v10; tkt[3]=v3^v11;
    tkt[4]=v4^v12;tkt[5]=v5^v13;tkt[6]=v6^v14; tkt[7]=t7;
    #pragma unroll
    for (int w = 6; w >= 0; --w) {
        if (tkt[w] != c_bound[w]) return tkt[w] < c_bound[w];
    }
    return true;
}

// TBL_MODE:
//   0 = SMEM bytes (8 KB)
//   1 = L1 bytes (__ldg d_act_bytes)
//   2 = L1 aid+1 (__ldg d_aid_p1)
//   3 = SMEM aid+1 (16 KB)
template <int TBL_MODE, bool BRANCHLESS_SHL, int CHECKW_MODE = 0>
__device__ __forceinline__ int d_chacha8_v4(
    const uint32_t k[8], uint32_t N,
    const void *__restrict__ s_tbl,
    const uint8_t *__restrict__ d_act_bytes,
    const uint16_t *__restrict__ d_aid_p1,
    uint32_t &r0, uint32_t &r1,
    uint32_t one,
    uint32_t k_mul = 65536u)
{
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=0u, x13=0u, x14=0u, x15=0u;

    #define CQR4_V4_Z(a0,b0,c0,d0, a1,b1,c1,d1, a2,b2,c2,d2, a3,b3,c3,d3) \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotr16(a0);       d1=d_rotr16(a1);       d2=d_rotr16(a2);       d3=d_rotr16(a3);       \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl12(b0^c0);    b1=d_rotl12(b1^c1);    b2=d_rotl12(b2^c2);    b3=d_rotl12(b3^c3);    \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotl8(d0^a0);     d1=d_rotl8(d1^a1);     d2=d_rotl8(d2^a2);     d3=d_rotl8(d3^a3);     \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl7(b0^c0);     b1=d_rotl7(b1^c1);     b2=d_rotl7(b2^c2);     b3=d_rotl7(b3^c3);

    #define CQR4_V4(a0,b0,c0,d0, a1,b1,c1,d1, a2,b2,c2,d2, a3,b3,c3,d3) \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotr16(d0^a0);    d1=d_rotr16(d1^a1);    d2=d_rotr16(d2^a2);    d3=d_rotr16(d3^a3);    \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl12(b0^c0);    b1=d_rotl12(b1^c1);    b2=d_rotl12(b2^c2);    b3=d_rotl12(b3^c3);    \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotl8(d0^a0);     d1=d_rotl8(d1^a1);     d2=d_rotl8(d2^a2);     d3=d_rotl8(d3^a3);     \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl7(b0^c0);     b1=d_rotl7(b1^c1);     b2=d_rotl7(b2^c2);     b3=d_rotl7(b3^c3);

    CQR4_V4_Z(x0,x4,x8,x12, x1,x5,x9,x13, x2,x6,x10,x14, x3,x7,x11,x15);
    CQR4_V4  (x0,x5,x10,x15, x1,x6,x11,x12, x2,x7,x8,x13, x3,x4,x9,x14);
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        CQR4_V4(x0,x4,x8,x12, x1,x5,x9,x13, x2,x6,x10,x14, x3,x7,x11,x15);
        CQR4_V4(x0,x5,x10,x15, x1,x6,x11,x12, x2,x7,x8,x13, x3,x4,x9,x14);
    }
    #undef CQR4_V4_Z
    #undef CQR4_V4

    if constexpr (CHECKW_MODE == 1 && TBL_MODE == 3 && BRANCHLESS_SHL) {
        uint32_t r01_m = 0u, mul_shift = 1u, cnt_m = 0u;
        const uint16_t *s_ap1 = reinterpret_cast<const uint16_t*>(s_tbl);
        auto check_w_imad = [&](uint32_t uval) {
            const uint32_t _idx = __umulhi(uval, N);
            const uint32_t _val = (uint32_t)s_ap1[_idx];
            asm("mad.lo.u32 %0, %1, %2, %0;" : "+r"(r01_m) : "r"(_val), "r"(mul_shift));
            asm("{\n\t"
                ".reg .pred p;\n\t"
                "setp.ne.u32 p, %2, 0;\n\t"
                "@p mul.lo.u32 %0, %0, %3;\n\t"
                "@p mad.lo.u32 %1, %1, %4, 1;\n\t"
                "}"
                : "+r"(mul_shift), "+r"(cnt_m) : "r"(_val), "r"(k_mul), "r"(one));
        };
        check_w_imad(add_fma(x0, 0x61707865u, one)); check_w_imad(add_fma(x1, 0x3320646eu, one));
        check_w_imad(add_fma(x2, 0x79622d32u, one)); check_w_imad(add_fma(x3, 0x6b206574u, one));
        check_w_imad(add_fma(x4, k[0], one));        check_w_imad(add_fma(x5, k[1], one));
        check_w_imad(add_fma(x6, k[2], one));        check_w_imad(add_fma(x7, k[3], one));
        check_w_imad(add_fma(x8, k[4], one));        check_w_imad(add_fma(x9, k[5], one));
        check_w_imad(add_fma(x10, k[6], one));       check_w_imad(add_fma(x11, k[7], one));
        check_w_imad(x12); check_w_imad(x13); check_w_imad(x14); check_w_imad(x15);
        r0 = (r01_m & 0xFFFFu) - 1u;
        r1 = (r01_m >> 16) - 1u;
        return (int)cnt_m;
    } else if constexpr (CHECKW_MODE == 2 && TBL_MODE == 3 && BRANCHLESS_SHL) {
        uint32_t rA = 0u, mulA = 1u;
        uint32_t rB = 0u, mulB = 1u;
        const uint16_t *s_ap1 = reinterpret_cast<const uint16_t*>(s_tbl);
        auto cw2 = [&](uint32_t ua, uint32_t ub) {
            const uint32_t va = (uint32_t)s_ap1[__umulhi(ua, N)];
            const uint32_t vb = (uint32_t)s_ap1[__umulhi(ub, N)];
            asm("mad.lo.u32 %0, %1, %2, %0;" : "+r"(rA) : "r"(va), "r"(mulA));
            asm("mad.lo.u32 %0, %1, %2, %0;" : "+r"(rB) : "r"(vb), "r"(mulB));
            asm("{\n\t.reg .pred pa;\n\tsetp.ne.u32 pa, %1, 0;\n\t@pa mul.lo.u32 %0, %0, %2;\n\t}"
                : "+r"(mulA) : "r"(va), "r"(k_mul));
            asm("{\n\t.reg .pred pb;\n\tsetp.ne.u32 pb, %1, 0;\n\t@pb mul.lo.u32 %0, %0, %2;\n\t}"
                : "+r"(mulB) : "r"(vb), "r"(k_mul));
        };
        cw2(add_fma(x0, 0x61707865u, one), add_fma(x8,  k[4], one));
        cw2(add_fma(x1, 0x3320646eu, one), add_fma(x9,  k[5], one));
        cw2(add_fma(x2, 0x79622d32u, one), add_fma(x10, k[6], one));
        cw2(add_fma(x3, 0x6b206574u, one), add_fma(x11, k[7], one));
        cw2(add_fma(x4, k[0], one),        x12);
        cw2(add_fma(x5, k[1], one),        x13);
        cw2(add_fma(x6, k[2], one),        x14);
        cw2(add_fma(x7, k[3], one),        x15);
        uint32_t mul_tot, r01_m;
        asm("mul.lo.u32 %0, %1, %2;" : "=r"(mul_tot) : "r"(mulA), "r"(mulB));
        asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r01_m) : "r"(rB), "r"(mulA), "r"(rA));
        r0 = (r01_m & 0xFFFu) - 1u;
        r1 = ((r01_m >> 12) & 0xFFFu) - 1u;
        if (mul_tot == 0u) return 3;
        return (mul_tot == 1u) ? 0 : ((mul_tot == 4096u) ? 1 : 2);
    }

    uint32_t r01 = 0u, shift = 0u;
    int cnt = 0;
    auto check_w = [&](uint32_t uval) {
        const uint32_t _idx = __umulhi(uval, N);
        uint32_t _bit = 0u, _val = 0u;
        if constexpr (TBL_MODE == 0) {
            _bit = (uint32_t)reinterpret_cast<const uint8_t*>(s_tbl)[_idx];
            if constexpr (BRANCHLESS_SHL) _val = (_idx + 1u) & (0u - _bit);
            else _val = _idx;
        } else if constexpr (TBL_MODE == 1) {
            _bit = (uint32_t)__ldg(&d_act_bytes[_idx]);
            if constexpr (BRANCHLESS_SHL) _val = (_idx + 1u) & (0u - _bit);
            else _val = _idx;
        } else if constexpr (TBL_MODE == 2) {
            _val = (uint32_t)__ldg(&d_aid_p1[_idx]);
            _bit = (_val != 0u) ? 1u : 0u;
        } else {
            _val = (uint32_t)reinterpret_cast<const uint16_t*>(s_tbl)[_idx];
            _bit = (_val != 0u) ? 1u : 0u;
        }
        if constexpr (BRANCHLESS_SHL) {
            uint32_t sh;
            asm("shl.b32 %0, %1, %2;" : "=r"(sh) : "r"(_val), "r"(shift));
            r01 |= sh;
            shift += (_bit << 4);
        } else {
            if (_bit) {
                uint32_t outv = (TBL_MODE >= 2) ? (_val - 1u) : _val;
                if (cnt == 0) r0 = outv;
                if (cnt == 1) r1 = outv;
            }
            cnt += (int)_bit;
        }
    };

    check_w(add_fma(x0, 0x61707865u, one)); check_w(add_fma(x1, 0x3320646eu, one));
    check_w(add_fma(x2, 0x79622d32u, one)); check_w(add_fma(x3, 0x6b206574u, one));
    check_w(add_fma(x4, k[0], one));        check_w(add_fma(x5, k[1], one));
    check_w(add_fma(x6, k[2], one));        check_w(add_fma(x7, k[3], one));
    check_w(add_fma(x8, k[4], one));        check_w(add_fma(x9, k[5], one));
    check_w(add_fma(x10, k[6], one));       check_w(add_fma(x11, k[7], one));
    check_w(x12);                           check_w(x13);
    check_w(x14);                           check_w(x15);

    if constexpr (BRANCHLESS_SHL) {
        r0 = (r01 & 0xFFFFu) - 1u;
        r1 = (r01 >> 16) - 1u;
        return (int)(shift >> 4);
    } else {
        return cnt;
    }
}

template <int TPB, int ITERS, int TBL_MODE, bool BRANCHLESS_SHL, bool VEC_SMEM, bool B3_TRIM, int MIN_BLKS = 1, int CHECKW_MODE = 0, bool DUAL_FOLD = false, bool ILP2 = false>
__global__ void __launch_bounds__(TPB, MIN_BLKS) k_mine_tess_v4(
    uint32_t N,
    uint32_t M,
    uint32_t start_nonce,
    const uint32_t *__restrict__ d_act_bits,
    const uint16_t *__restrict__ d_active_id,
    const uint8_t  *__restrict__ d_act_bytes,
    const uint16_t *__restrict__ d_aid_p1,
    const uint32_t *__restrict__ d_single,
    const uint32_t *__restrict__ d_pair,
    uint32_t       *__restrict__ d_eval_cnt,
    uint32_t       *__restrict__ d_hits,
    uint32_t        max_hits,
    uint32_t        k_one,
    uint32_t        k_mul = 65536u)
{
    extern __shared__ uint4 s_mem16[];
    constexpr uint32_t TBL_U4 = (TBL_MODE == 0) ? 512u : ((TBL_MODE == 3) ? 1024u : 0u);
    uint32_t *s_tbl  = reinterpret_cast<uint32_t*>(s_mem16);
    uint4    *s_wq16 = s_mem16 + TBL_U4;

    if constexpr (TBL_MODE == 0) {
        uint8_t *s_bytes = reinterpret_cast<uint8_t*>(s_tbl);
        for (uint32_t i = threadIdx.x; i < N; i += TPB) {
            s_bytes[i] = (uint8_t)((d_act_bits[i >> 5] >> (i & 31u)) & 1u);
        }
        __syncthreads();
    } else if constexpr (TBL_MODE == 3) {
        uint16_t *s_ap1 = reinterpret_cast<uint16_t*>(s_tbl);
        for (uint32_t i = threadIdx.x; i < N; i += TPB) s_ap1[i] = d_aid_p1[i];
        __syncthreads();
    }

    const uint32_t tid_global = blockIdx.x * TPB + threadIdx.x;
    const uint32_t stride = gridDim.x * TPB;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    uint32_t *wq    = reinterpret_cast<uint32_t*>(s_wq16) + warp * 640;
    uint4    *wq_k0 = s_wq16 + warp * 160;
    uint4    *wq_k1 = wq_k0 + 64;
    uint2    *wq_nm = reinterpret_cast<uint2*>(wq_k0 + 128);

    int w_head = 0, w_cnt = 0;
    uint32_t local_eval = 0u;

    auto eval_slot = [&](int slot) {
        uint32_t blk[16];
        uint32_t nonce_v, meta;
        if constexpr (VEC_SMEM) {
            const uint4 q0 = wq_k0[slot];
            const uint4 q1 = wq_k1[slot];
            const uint2 nm = wq_nm[slot];
            blk[8]=q0.x; blk[9]=q0.y; blk[10]=q0.z; blk[11]=q0.w;
            blk[12]=q1.x; blk[13]=q1.y; blk[14]=q1.z; blk[15]=q1.w;
            nonce_v = nm.x; meta = nm.y;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) blk[8 + i] = wq[i * 64 + slot];
            nonce_v = wq[8 * 64 + slot];
            meta    = wq[9 * 64 + slot];
        }
        const uint32_t k = meta & 3u;
        if (k == 2u) {
            const uint32_t s0 = (meta >> 2) & 0xFFFu;
            const uint32_t s1 = (meta >> 14) & 0xFFFu;
            const uint64_t pidx = neb_pair_idx(s0, s1, M);
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_pair + pidx * 8ull);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w;
            blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else if (k == 1u) {
            const uint32_t s0 = (meta >> 2) & 0xFFFu;
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)s0 * 8u);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w;
            blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) blk[i] = c_D0[i];
        }
        bool hit = false;
        if constexpr (DUAL_FOLD) hit = d_b3_ticket_le_fast_v5(blk, k_one);
        else if constexpr (B3_TRIM) hit = d_b3_ticket_le_fast_v4(blk, k_one);
        else hit = d_b3_ticket_le_fast_fma<false>(blk, k_one, 1u);
        if (hit) neb_record_hit(nonce_v, d_hits, max_hits);
    };

    auto push_if = [&](bool keep, int k, uint32_t nonce, const uint32_t key[8], uint32_t r0, uint32_t r1) {
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask) {
            const int n_add = __popc(mask);
            const int pos = w_head + w_cnt + __popc(mask & ((1u << lane) - 1u));
            if (keep) {
                uint32_t s0 = 0u, s1 = 0u;
                if constexpr (TBL_MODE == 2 || TBL_MODE == 3) {
                    s0 = (k >= 1) ? r0 : 0u;
                    s1 = (k >= 2) ? r1 : 0u;
                } else {
                    s0 = (k >= 1) ? (uint32_t)__ldg(&d_active_id[r0]) : 0u;
                    s1 = (k >= 2) ? (uint32_t)__ldg(&d_active_id[r1]) : 0u;
                }
                if (k == 2 && s0 > s1) { uint32_t t = s0; s0 = s1; s1 = t; }
                const int slot = pos & 63;
                const uint32_t meta = (uint32_t)k | (s0 << 2) | (s1 << 14);
                if constexpr (VEC_SMEM) {
                    wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                    wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                    wq_nm[slot] = make_uint2(nonce, meta);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) wq[i * 64 + slot] = key[i];
                    wq[8 * 64 + slot] = nonce;
                    wq[9 * 64 + slot] = meta;
                }
                local_eval++;
            }
            w_cnt += n_add;
            __syncwarp();
            if (w_cnt >= 32) {
                eval_slot((w_head + lane) & 63);
                w_head = (w_head + 32) & 63;
                w_cnt -= 32;
                __syncwarp();
            }
        }
    };

    if constexpr (ILP2) {
        static_assert((ITERS & 1) == 0, "ILP2 requires even ITERS");
        for (int it = 0; it < ITERS; it += 2) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            const uint32_t n1 = n0 + stride;
            uint32_t k0[8], k1[8];
            if constexpr (DUAL_FOLD) { d_b3_header_key_fma_v5(n0, k0, k_one); d_b3_header_key_fma_v5(n1, k1, k_one); }
            else if constexpr (B3_TRIM) { d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one); d_b3_header_key_fma_v4(c_pre_v4, n1, k1, k_one); }
            else { d_b3_header_key_fma<false>(c_pre, n0, k0, k_one, 1u); d_b3_header_key_fma<false>(c_pre, n1, k1, k_one, 1u); }
            uint32_t r0a = 0u, r1a = 0u, r0b = 0u, r1b = 0u;
            const int ka = d_chacha8_v4<TBL_MODE, BRANCHLESS_SHL, CHECKW_MODE>(k0, N, s_tbl, d_act_bytes, d_aid_p1, r0a, r1a, k_one, k_mul);
            const int kb = d_chacha8_v4<TBL_MODE, BRANCHLESS_SHL, CHECKW_MODE>(k1, N, s_tbl, d_act_bytes, d_aid_p1, r0b, r1b, k_one, k_mul);
            push_if(ka <= 2, ka, n0, k0, r0a, r1a);
            push_if(kb <= 2, kb, n1, k1, r0b, r1b);
        }
    } else {
        for (int it = 0; it < ITERS; ++it) {
            const uint32_t nonce = start_nonce + tid_global + (uint32_t)it * stride;
            uint32_t key[8];
            if constexpr (DUAL_FOLD) d_b3_header_key_fma_v5(nonce, key, k_one);
            else if constexpr (B3_TRIM) d_b3_header_key_fma_v4(c_pre_v4, nonce, key, k_one);
            else d_b3_header_key_fma<false>(c_pre, nonce, key, k_one, 1u);
            uint32_t r0 = 0u, r1 = 0u;
            const int k = d_chacha8_v4<TBL_MODE, BRANCHLESS_SHL, CHECKW_MODE>(key, N, s_tbl, d_act_bytes, d_aid_p1, r0, r1, k_one, k_mul);
            push_if(k <= 2, k, nonce, key, r0, r1);
        }
    }
    if (lane < w_cnt) eval_slot((w_head + lane) & 63);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_eval += __shfl_xor_sync(0xFFFFFFFFu, local_eval, off);
    if (lane == 0 && local_eval) atomicAdd(d_eval_cnt, local_eval);
}

// ============================================================================
// MODE 1: DECOUPLED Stage 1 + Stage 2 (100% Warp-Convergent)
// ============================================================================
template <int ITERS_PER_THREAD>
__global__ void __launch_bounds__(256) k_scan_decoupled_k2(
    uint32_t N,
    uint32_t start_nonce,
    const uint32_t *__restrict__ d_act_bits,
    const uint16_t *__restrict__ d_active_id,
    PairJob        *__restrict__ d_q2,
    uint32_t       *__restrict__ d_q2_cnt,
    uint32_t        q2_cap)
{
    extern __shared__ uint32_t s_act_bits[];
    const uint32_t act_words = (N + 31u) >> 5;
    for (uint32_t i = threadIdx.x; i < act_words; i += blockDim.x) s_act_bits[i] = d_act_bits[i];
    __syncthreads();

    const uint32_t tid_global = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const int lane = threadIdx.x & 31;

    for (int it = 0; it < ITERS_PER_THREAD; ++it) {
        const uint32_t nonce = start_nonce + tid_global + (uint32_t)it * stride;
        uint32_t key[8];
        d_b3_header_key_v3(c_pre, nonce, key);

        uint32_t r0 = 0u, r1 = 0u;
        const int k = d_chacha8_filter_k2(key, N, s_act_bits, r0, r1);
        const bool push2 = (k <= 2);
        const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, push2);
        if (m2) {
            const int leader = __ffs((int)m2) - 1;
            uint32_t base = 0u;
            if (lane == leader) base = atomicAdd(d_q2_cnt, (uint32_t)__popc(m2));
            base = __shfl_sync(0xFFFFFFFFu, base, leader);
            if (push2) {
                const uint32_t pos = base + (uint32_t)__popc(m2 & ((1u << lane) - 1u));
                if (pos < q2_cap) {
                    uint32_t s0 = (k >= 1) ? (uint32_t)__ldg(&d_active_id[r0]) : 0u;
                    uint32_t s1 = (k >= 2) ? (uint32_t)__ldg(&d_active_id[r1]) : 0u;
                    if (k == 2 && s0 > s1) { uint32_t t = s0; s0 = s1; s1 = t; }
                    PairJob jb;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) jb.key[i] = key[i];
                    jb.nonce = nonce; jb.a = (uint16_t)s0; jb.b = (uint16_t)s1; jb.k = (uint16_t)k; jb.pad = 0u;
                    d_q2[pos] = jb;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_eval_k012_decoupled(
    uint32_t M,
    const PairJob  *__restrict__ d_q2,
    uint32_t        n_jobs,
    const uint32_t *__restrict__ d_single,
    const uint32_t *__restrict__ d_pair,
    uint32_t       *__restrict__ d_hits,
    uint32_t        max_hits)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_jobs) return;
    const PairJob jb = d_q2[idx];
    uint32_t blk[16], tkt[8];
    if (jb.k == 2u) {
        const uint64_t pidx = neb_pair_idx(jb.a, jb.b, M);
        const uint4 *p4 = reinterpret_cast<const uint4*>(d_pair + pidx * 8ull);
        uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
        blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w;
        blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
    } else if (jb.k == 1u) {
        const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)jb.a * 8u);
        uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
        blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w;
        blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) blk[i] = c_D0[i];
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) blk[8 + i] = jb.key[i];
    d_b3_ticket_v3(blk, tkt);
    if (neb_ticket_le(tkt)) neb_record_hit(jb.nonce, d_hits, max_hits);
}

// ============================================================================
// Host Engine State
// ============================================================================
struct StagedModel {
    bool valid = false;
    uint8_t weights_hash[32] = {0};
    neb2_model model;
    uint32_t M = 0;
    double keep_k2_pct = 0.0;
    std::vector<uint32_t> act_bits;
    std::vector<uint16_t> aid;
    std::vector<uint32_t> single;
    std::vector<uint32_t> d5m;
    std::vector<int8_t>   l5d;
    std::vector<uint32_t> l5in_p4;
    std::vector<uint32_t> cl6m;
    std::vector<int16_t>  cl6g;
};


__device__ __forceinline__ void d_g3_fma_notail(
    uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d,
    uint32_t mx, uint32_t my, uint32_t one)
{
    a = add_fma(add_fma(a, b, one), mx, one); d = d_rotr16(d ^ a);
    c = add_fma(c, d, one);                   b = d_rotr12(b ^ c);
    a = add_fma(add_fma(a, b, one), my, one); d = d_rotr8(d ^ a);
    c = add_fma(c, d, one);
}

__device__ __forceinline__ bool d_b3_ticket_le_fast_v5_r29(const uint32_t blk[16], uint32_t one) {
    uint32_t m0=blk[0],  m1=blk[1],  m2=blk[2],  m3=blk[3],
             m4=blk[4],  m5=blk[5],  m6=blk[6],  m7=blk[7],
             m8=blk[8],  m9=blk[9],  m10=blk[10],m11=blk[11],
             m12=blk[12],m13=blk[13],m14=blk[14],m15=blk[15];
    uint32_t v0=0x6A09E667u, v1=0xBB67AE85u, v2=0x3C6EF372u, v3=0xA54FF53Au,
             v4=0x510E527Fu, v5=0x9B05688Cu, v6=0x1F83D9ABu, v7=0x5BE0CD19u,
             v8=0x6A09E667u, v9=0xBB67AE85u, v10=0x3C6EF372u, v11=0xA54FF53Au,
             v12=0u, v13=0u, v14=64u, v15=11u;

    v0 = add_fma(0xBB1838E6u, m0, one); v12 = d_rotr16(v0);
    v8 = add_fma(v8, v12, one);         v4  = d_rotr12(v4 ^ v8);
    v0 = add_fma(add_fma(v0, v4, one), m1, one); v12 = d_rotr8(v12 ^ v0);
    v8 = add_fma(v8, v12, one);         v4  = d_rotr7(v4 ^ v8);

    v1 = add_fma(0x566D1711u, m2, one); v13 = d_rotr16(v1);
    v9 = add_fma(v9, v13, one);         v5  = d_rotr12(v5 ^ v9);
    v1 = add_fma(add_fma(v1, v5, one), m3, one); v13 = d_rotr8(v13 ^ v1);
    v9 = add_fma(v9, v13, one);         v5  = d_rotr7(v5 ^ v9);

    v2 = add_fma(0x5BF2CD1Du, m4, one); v14 = d_rotr16(64u ^ v2);
    v10 = add_fma(v10, v14, one);       v6  = d_rotr12(v6 ^ v10);
    v2 = add_fma(add_fma(v2, v6, one), m5, one); v14 = d_rotr8(v14 ^ v2);
    v10 = add_fma(v10, v14, one);       v6  = d_rotr7(v6 ^ v10);

    v3 = add_fma(0x0130C253u, m6, one); v15 = d_rotr16(11u ^ v3);
    v11 = add_fma(v11, v15, one);       v7  = d_rotr12(v7 ^ v11);
    v3 = add_fma(add_fma(v3, v7, one), m7, one); v15 = d_rotr8(v15 ^ v3);
    v11 = add_fma(v11, v15, one);       v7  = d_rotr7(v7 ^ v11);

    d_g3_fma(v0,v5,v10,v15, m8, m9, one, false, 1u);
    d_g3_fma(v1,v6,v11,v12, m10,m11,one, false, 1u);
    d_g3_fma(v2,v7,v8,v13,  m12,m13,one, false, 1u);
    d_g3_fma(v3,v4,v9,v14,  m14,m15,one, false, 1u);

    #define B3R_V5R(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15) \
        d_g3_fma(v0,v4,v8,v12,  a0, a1, one, false, 1u); d_g3_fma(v1,v5,v9,v13,  a2, a3, one, false, 1u); \
        d_g3_fma(v2,v6,v10,v14, a4, a5, one, false, 1u); d_g3_fma(v3,v7,v11,v15, a6, a7, one, false, 1u); \
        d_g3_fma(v0,v5,v10,v15, a8, a9, one, false, 1u); d_g3_fma(v1,v6,v11,v12, a10,a11,one, false, 1u); \
        d_g3_fma(v2,v7,v8,v13,  a12,a13,one, false, 1u); d_g3_fma(v3,v4,v9,v14,  a14,a15,one, false, 1u);
    B3R_V5R(m2,m6,m3,m10,m7,m0,m4,m13,m1,m11,m12,m5,m9,m14,m15,m8);
    B3R_V5R(m3,m4,m10,m12,m13,m2,m7,m14,m6,m5,m9,m0,m11,m15,m8,m1);
    B3R_V5R(m10,m7,m12,m9,m14,m3,m13,m15,m4,m0,m11,m2,m5,m8,m1,m6);
    B3R_V5R(m12,m13,m9,m11,m15,m10,m14,m8,m7,m2,m5,m3,m0,m1,m6,m4);
    B3R_V5R(m9,m14,m11,m5,m8,m12,m15,m1,m13,m3,m0,m10,m2,m6,m4,m7);
    #undef B3R_V5R

    // R6_TRIM: defer v4=rotr7(v4^v8) and v6=rotr7(v6^v10) unless t7 == c_bound[7]
    d_g3_fma_notail(v0,v4,v8,v12, m11,m15,one);
    d_g3_fma(v1,v5,v9,v13, m5,m0,one,false,1u);
    d_g3_fma_notail(v2,v6,v10,v14, m1,m9,one);
    d_g3_fma(v3,v7,v11,v15, m8,m6,one,false,1u);

    v0  = add_fma(add_fma(v0, v5, one), m14, one); v15 = d_rotr16(v15 ^ v0);
    v10 = add_fma(v10, v15, one);                  v5  = d_rotr12(v5 ^ v10);
    v0  = add_fma(add_fma(v0, v5, one), m10, one); v15 = d_rotr8(v15 ^ v0);
    d_g3_fma(v2,v7,v8,v13, m3, m4, one, false, 1u);
    const uint32_t t7 = v7 ^ v15;
    if (t7 > c_bound[7]) return false;
    if (t7 < c_bound[7]) return true;
    v4  = d_rotr7(v4 ^ v8);
    v6  = d_rotr7(v6 ^ v10);
    v10 = add_fma(v10, v15, one); v5 = d_rotr7(v5 ^ v10);
    d_g3_fma(v1,v6,v11,v12, m2,m12,one,false,1u);
    d_g3_fma(v3,v4,v9,v14,  m7,m13,one,false,1u);
    uint32_t tkt[8]={v0^v8,v1^v9,v2^v10,v3^v11,v4^v12,v5^v13,v6^v14,t7};
    #pragma unroll
    for (int w = 6; w >= 0; --w) { if (tkt[w] != c_bound[w]) return tkt[w] < c_bound[w]; }
    return true;
}

// CW_RAW:
//  0 = RAW_SHL_W0        (META_BITS=16)
//  1 = RAW_SHL2HALF      (META_BITS=16)
//  2 = RAW_IMAD_NOCNT_4096 (META_BITS=12)
//  3 = RAW_IMAD2H_4096   (META_BITS=12)
template <int CW_RAW>
__device__ __forceinline__ bool d_chacha8_raw_r29(
    const uint32_t k[8], uint32_t N, const uint16_t *__restrict__ s_ap1,
    uint32_t &raw_meta, uint32_t one, uint32_t k_mul)
{
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=0u, x13=0u, x14=0u, x15=0u;

    #define CQR4_R29_Z(a0,b0,c0,d0, a1,b1,c1,d1, a2,b2,c2,d2, a3,b3,c3,d3) \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotr16(a0);       d1=d_rotr16(a1);       d2=d_rotr16(a2);       d3=d_rotr16(a3);       \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl12(b0^c0);    b1=d_rotl12(b1^c1);    b2=d_rotl12(b2^c2);    b3=d_rotl12(b3^c3);    \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotl8(d0^a0);     d1=d_rotl8(d1^a1);     d2=d_rotl8(d2^a2);     d3=d_rotl8(d3^a3);     \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl7(b0^c0);     b1=d_rotl7(b1^c1);     b2=d_rotl7(b2^c2);     b3=d_rotl7(b3^c3);

    #define CQR4_R29(a0,b0,c0,d0, a1,b1,c1,d1, a2,b2,c2,d2, a3,b3,c3,d3) \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotr16(d0^a0);    d1=d_rotr16(d1^a1);    d2=d_rotr16(d2^a2);    d3=d_rotr16(d3^a3);    \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl12(b0^c0);    b1=d_rotl12(b1^c1);    b2=d_rotl12(b2^c2);    b3=d_rotl12(b3^c3);    \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotl8(d0^a0);     d1=d_rotl8(d1^a1);     d2=d_rotl8(d2^a2);     d3=d_rotl8(d3^a3);     \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl7(b0^c0);     b1=d_rotl7(b1^c1);     b2=d_rotl7(b2^c2);     b3=d_rotl7(b3^c3);

    CQR4_R29_Z(x0,x4,x8,x12, x1,x5,x9,x13, x2,x6,x10,x14, x3,x7,x11,x15);
    CQR4_R29  (x0,x5,x10,x15, x1,x6,x11,x12, x2,x7,x8,x13, x3,x4,x9,x14);
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        CQR4_R29(x0,x4,x8,x12, x1,x5,x9,x13, x2,x6,x10,x14, x3,x7,x11,x15);
        CQR4_R29(x0,x5,x10,x15, x1,x6,x11,x12, x2,x7,x8,x13, x3,x4,x9,x14);
    }
    #undef CQR4_R29_Z
    #undef CQR4_R29

    const uint32_t w0  = add_fma(x0, 0x61707865u, one), w1  = add_fma(x1, 0x3320646eu, one);
    const uint32_t w2  = add_fma(x2, 0x79622d32u, one), w3  = add_fma(x3, 0x6b206574u, one);
    const uint32_t w4  = add_fma(x4,  k[0], one),       w5  = add_fma(x5,  k[1], one);
    const uint32_t w6  = add_fma(x6,  k[2], one),       w7  = add_fma(x7,  k[3], one);
    const uint32_t w8  = add_fma(x8,  k[4], one),       w9  = add_fma(x9,  k[5], one);
    const uint32_t w10 = add_fma(x10, k[6], one),       w11 = add_fma(x11, k[7], one);

    if constexpr (CW_RAW == 0) {
        const uint32_t v0 = (uint32_t)s_ap1[__umulhi(w0, N)];
        uint32_t r01 = v0;
        uint32_t shift = (v0 != 0u) ? 16u : 0u;
        auto cw0 = [&](uint32_t uval) {
            const uint32_t _val = (uint32_t)s_ap1[__umulhi(uval, N)];
            const uint32_t _bit = (_val != 0u) ? 1u : 0u;
            uint32_t sh; asm("shl.b32 %0, %1, %2;" : "=r"(sh) : "r"(_val), "r"(shift));
            r01 |= sh; shift += (_bit << 4);
        };
        cw0(w1); cw0(w2); cw0(w3); cw0(w4); cw0(w5); cw0(w6); cw0(w7);
        cw0(w8); cw0(w9); cw0(w10); cw0(w11); cw0(x12); cw0(x13); cw0(x14); cw0(x15);
        raw_meta = r01;
        return shift <= 32u;
    } else if constexpr (CW_RAW == 1) {
        const uint32_t va0 = (uint32_t)s_ap1[__umulhi(w0, N)];
        const uint32_t vb0 = (uint32_t)s_ap1[__umulhi(w8, N)];
        uint32_t rA = va0, shA = (va0 != 0u) ? 16u : 0u;
        uint32_t rB = vb0, shB = (vb0 != 0u) ? 16u : 0u;
        auto cw_pair = [&](uint32_t ua, uint32_t ub) {
            const uint32_t va = (uint32_t)s_ap1[__umulhi(ua, N)];
            const uint32_t vb = (uint32_t)s_ap1[__umulhi(ub, N)];
            uint32_t sa, sb;
            asm("shl.b32 %0, %1, %2;" : "=r"(sa) : "r"(va), "r"(shA));
            asm("shl.b32 %0, %1, %2;" : "=r"(sb) : "r"(vb), "r"(shB));
            rA |= sa; shA += ((va != 0u) ? 16u : 0u);
            rB |= sb; shB += ((vb != 0u) ? 16u : 0u);
        };
        cw_pair(w1, w9); cw_pair(w2, w10); cw_pair(w3, w11);
        cw_pair(w4, x12); cw_pair(w5, x13); cw_pair(w6, x14); cw_pair(w7, x15);
        uint32_t rb_sh;
        asm("shl.b32 %0, %1, %2;" : "=r"(rb_sh) : "r"(rB), "r"(shA));
        raw_meta = rA | rb_sh;
        return (shA + shB) <= 32u;
    } else if constexpr (CW_RAW == 2) {
        uint32_t r01_m = 0u, mul_shift = 1u;
        auto cw1 = [&](uint32_t uval) {
            const uint32_t _val = (uint32_t)s_ap1[__umulhi(uval, N)];
            asm("mad.lo.u32 %0, %1, %2, %0;" : "+r"(r01_m) : "r"(_val), "r"(mul_shift));
            asm("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %1, 0;\n\t@p mul.lo.u32 %0, %0, %2;\n\t}"
                : "+r"(mul_shift) : "r"(_val), "r"(k_mul));
        };
        cw1(w0); cw1(w1); cw1(w2); cw1(w3); cw1(w4); cw1(w5); cw1(w6); cw1(w7);
        cw1(w8); cw1(w9); cw1(w10); cw1(w11); cw1(x12); cw1(x13); cw1(x14); cw1(x15);
        raw_meta = r01_m;
        return mul_shift != 0u;
    } else {
        uint32_t rA = 0u, mulA = 1u, rB = 0u, mulB = 1u;
        auto cw2 = [&](uint32_t ua, uint32_t ub) {
            const uint32_t va = (uint32_t)s_ap1[__umulhi(ua, N)];
            const uint32_t vb = (uint32_t)s_ap1[__umulhi(ub, N)];
            asm("mad.lo.u32 %0, %1, %2, %0;" : "+r"(rA) : "r"(va), "r"(mulA));
            asm("mad.lo.u32 %0, %1, %2, %0;" : "+r"(rB) : "r"(vb), "r"(mulB));
            asm("{\n\t.reg .pred pa;\n\tsetp.ne.u32 pa, %1, 0;\n\t@pa mul.lo.u32 %0, %0, %2;\n\t}" : "+r"(mulA) : "r"(va), "r"(k_mul));
            asm("{\n\t.reg .pred pb;\n\tsetp.ne.u32 pb, %1, 0;\n\t@pb mul.lo.u32 %0, %0, %2;\n\t}" : "+r"(mulB) : "r"(vb), "r"(k_mul));
        };
        cw2(w0, w8); cw2(w1, w9); cw2(w2, w10); cw2(w3, w11);
        cw2(w4, x12); cw2(w5, x13); cw2(w6, x14); cw2(w7, x15);
        uint32_t mul_tot, r01_m;
        asm("mul.lo.u32 %0, %1, %2;" : "=r"(mul_tot) : "r"(mulA), "r"(mulB));
        asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r01_m) : "r"(rB), "r"(mulA), "r"(rA));
        raw_meta = r01_m;
        return mul_tot != 0u;
    }
}

template <int META_BITS, bool TICKET_V5, bool R6_TRIM>
__device__ __forceinline__ void d_eval_slot_r29(
    int slot,
    const uint4 *__restrict__ wq_k0,
    const uint4 *__restrict__ wq_k1,
    const uint2 *__restrict__ wq_nm,
    uint32_t M,
    const uint32_t *__restrict__ d_single,
    const uint32_t *__restrict__ d_pair,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits,
    uint32_t k_one)
{
    uint32_t blk[16];
    const uint4 q0 = wq_k0[slot], q1 = wq_k1[slot];
    const uint2 nm = wq_nm[slot];
    blk[8]=q0.x; blk[9]=q0.y; blk[10]=q0.z; blk[11]=q0.w;
    blk[12]=q1.x; blk[13]=q1.y; blk[14]=q1.z; blk[15]=q1.w;
    const uint32_t rm = nm.y;
    const uint32_t k2_thresh = (META_BITS == 16) ? 0xFFFFu : 0xFFFu;
    if (rm > k2_thresh) {
        uint32_t s0 = (rm & k2_thresh) - 1u;
        uint32_t s1 = (META_BITS == 16) ? ((rm >> 16) - 1u) : (((rm >> 12) & 0xFFFu) - 1u);
        if (s0 > s1) { uint32_t t = s0; s0 = s1; s1 = t; }
        const uint64_t pidx = neb_pair_idx(s0, s1, M);
        const uint4 *p4 = reinterpret_cast<const uint4*>(d_pair + pidx * 8ull);
        uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
        blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
    } else if (rm != 0u) {
        const uint32_t s0 = rm - 1u;
        const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)s0 * 8u);
        uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
        blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
    } else {
        #pragma unroll
        for (int w = 0; w < 8; ++w) blk[w] = c_D0[w];
    }
    bool hit;
    if constexpr (TICKET_V5 && R6_TRIM) hit = d_b3_ticket_le_fast_v5_r29(blk, k_one);
    else if constexpr (TICKET_V5)       hit = d_b3_ticket_le_fast_v5(blk, k_one);
    else                                hit = d_b3_ticket_le_fast_v4(blk, k_one);
    if (hit) neb_record_hit(nm.x, d_hits, max_hits);
}

template <int META_BITS, bool TICKET_V5, bool R6_TRIM, bool HOIST_LTMASK>
__device__ __forceinline__ void d_push_if_r29(
    bool keep, uint32_t nonce, const uint32_t key[8], uint32_t raw_meta,
    uint32_t lt_mask_arg, int lane, int &w_head, int &w_cnt, uint32_t &local_eval,
    uint4 *wq_k0, uint4 *wq_k1, uint2 *wq_nm,
    uint32_t M, const uint32_t *__restrict__ d_single, const uint32_t *__restrict__ d_pair,
    uint32_t *__restrict__ d_hits, uint32_t max_hits, uint32_t k_one)
{
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
    if (mask) {
        uint32_t lt_m;
        if constexpr (HOIST_LTMASK) lt_m = lt_mask_arg;
        else asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
        const int n_add = __popc(mask);
        const int pos = w_head + w_cnt + __popc(mask & lt_m);
        if (keep) {
            const int slot = pos & 63;
            wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
            wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
            wq_nm[slot] = make_uint2(nonce, raw_meta);
            local_eval++;
        }
        w_cnt += n_add;
        __syncwarp();
        if (w_cnt >= 32) {
            d_eval_slot_r29<META_BITS, TICKET_V5, R6_TRIM>(
                (w_head + lane) & 63, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
            w_head = (w_head + 32) & 63;
            w_cnt -= 32;
            __syncwarp();
        }
    }
}

// HDR_FOLD: false -> c_pre_v4, true -> c_pre_v5
// TICKET_V5: true -> v5 ticket (R0 folded)
// MODE_ILP: 0=1-nonce, 1=B3_ILP2 only, 2=FULL_ILP2
template <int TPB, int ITERS, int MIN_BLKS, int CW_RAW, bool HDR_FOLD, bool TICKET_V5, bool R6_TRIM, int MODE_ILP, bool HOIST_LTMASK>
__global__ void __launch_bounds__(TPB, MIN_BLKS) k_mine_tess_r29(
    uint32_t N, uint32_t M, uint32_t start_nonce,
    const uint16_t *__restrict__ d_aid_p1,
    const uint32_t *__restrict__ d_single,
    const uint32_t *__restrict__ d_pair,
    uint32_t *__restrict__ d_eval_cnt,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits, uint32_t k_one, uint32_t k_mul)
{
    extern __shared__ uint4 s_mem16[];
    uint16_t *s_ap1  = reinterpret_cast<uint16_t*>(s_mem16);
    uint4    *s_wq16 = s_mem16 + 1024u;
    for (uint32_t i = threadIdx.x; i < N; i += TPB) s_ap1[i] = d_aid_p1[i];
    __syncthreads();

    const uint32_t tid_global = blockIdx.x * TPB + threadIdx.x;
    const uint32_t stride = gridDim.x * TPB;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    uint32_t lt_mask = 0u;
    if constexpr (HOIST_LTMASK) asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_mask));

    uint4 *wq_k0 = s_wq16 + warp * 160;
    uint4 *wq_k1 = wq_k0 + 64;
    uint2 *wq_nm = reinterpret_cast<uint2*>(wq_k0 + 128);
    int w_head = 0, w_cnt = 0;
    uint32_t local_eval = 0u;
    constexpr int META_BITS = (CW_RAW <= 1) ? 16 : 12;

    if constexpr (MODE_ILP == 1) {
        for (int it = 0; it < ITERS; it += 2) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            const uint32_t n1 = n0 + stride;
            uint32_t k0[8], k1[8];
            if constexpr (HDR_FOLD) { d_b3_header_key_fma_v5(n0, k0, k_one); d_b3_header_key_fma_v5(n1, k1, k_one); }
            else { d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one); d_b3_header_key_fma_v4(c_pre_v4, n1, k1, k_one); }
            uint32_t rma = 0u, rmb = 0u;
            const bool keepa = d_chacha8_raw_r29<CW_RAW>(k0, N, s_ap1, rma, k_one, k_mul);
            d_push_if_r29<META_BITS, TICKET_V5, R6_TRIM, HOIST_LTMASK>(
                keepa, n0, k0, rma, lt_mask, lane, w_head, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
            const bool keepb = d_chacha8_raw_r29<CW_RAW>(k1, N, s_ap1, rmb, k_one, k_mul);
            d_push_if_r29<META_BITS, TICKET_V5, R6_TRIM, HOIST_LTMASK>(
                keepb, n1, k1, rmb, lt_mask, lane, w_head, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
        }
    } else if constexpr (MODE_ILP == 2) {
        for (int it = 0; it < ITERS; it += 2) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            const uint32_t n1 = n0 + stride;
            uint32_t k0[8], k1[8];
            if constexpr (HDR_FOLD) { d_b3_header_key_fma_v5(n0, k0, k_one); d_b3_header_key_fma_v5(n1, k1, k_one); }
            else { d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one); d_b3_header_key_fma_v4(c_pre_v4, n1, k1, k_one); }
            uint32_t rma = 0u, rmb = 0u;
            const bool keepa = d_chacha8_raw_r29<CW_RAW>(k0, N, s_ap1, rma, k_one, k_mul);
            const bool keepb = d_chacha8_raw_r29<CW_RAW>(k1, N, s_ap1, rmb, k_one, k_mul);
            d_push_if_r29<META_BITS, TICKET_V5, R6_TRIM, HOIST_LTMASK>(
                keepa, n0, k0, rma, lt_mask, lane, w_head, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
            d_push_if_r29<META_BITS, TICKET_V5, R6_TRIM, HOIST_LTMASK>(
                keepb, n1, k1, rmb, lt_mask, lane, w_head, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
        }
    } else {
        for (int it = 0; it < ITERS; ++it) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            uint32_t k0[8];
            if constexpr (HDR_FOLD) d_b3_header_key_fma_v5(n0, k0, k_one);
            else d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one);
            uint32_t rma = 0u;
            const bool keepa = d_chacha8_raw_r29<CW_RAW>(k0, N, s_ap1, rma, k_one, k_mul);
            d_push_if_r29<META_BITS, TICKET_V5, R6_TRIM, HOIST_LTMASK>(
                keepa, n0, k0, rma, lt_mask, lane, w_head, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
        }
    }
    if (lane < w_cnt) {
        d_eval_slot_r29<META_BITS, TICKET_V5, R6_TRIM>(
            (w_head + lane) & 63, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_eval += __shfl_xor_sync(0xFFFFFFFFu, local_eval, off);
    if (lane == 0 && local_eval) atomicAdd(d_eval_cnt, local_eval);
}


// Headless 32-slot Q32 push_if (no w_head register, 1280 B/warp SMEM -> unlocks 4 blk/SM on sm_120/89/86, 2 blk/SM on sm_75!)
template <int META_BITS, bool TICKET_V5>
__device__ __forceinline__ void d_push_if_q32_r30(
    bool keep, uint32_t nonce, const uint32_t key[8], uint32_t raw_meta,
    int lane, int &w_cnt, uint32_t &local_eval,
    uint4 *wq_k0, uint4 *wq_k1, uint2 *wq_nm,
    uint32_t M, const uint32_t *__restrict__ d_single, const uint32_t *__restrict__ d_pair,
    uint32_t *__restrict__ d_hits, uint32_t max_hits, uint32_t k_one)
{
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
    if (mask) {
        uint32_t lt_m;
        asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
        const int n_add = __popc(mask);
        const int r = __popc(mask & lt_m);
        const int avail = 32 - w_cnt;
        if (w_cnt + n_add >= 32) {
            if (keep && r < avail) {
                const int slot = w_cnt + r;
                wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                wq_nm[slot] = make_uint2(nonce, raw_meta);
                local_eval++;
            }
            __syncwarp();
            d_eval_slot_r29<META_BITS, TICKET_V5, false>(
                lane, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
            w_cnt = n_add - avail;
            __syncwarp();
            if (keep && r >= avail) {
                const int slot = r - avail;
                wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                wq_nm[slot] = make_uint2(nonce, raw_meta);
                local_eval++;
            }
            __syncwarp();
        } else {
            if (keep) {
                const int slot = w_cnt + r;
                wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                wq_nm[slot] = make_uint2(nonce, raw_meta);
                local_eval++;
            }
            w_cnt += n_add;
        }
    }
}

template <int TPB, int ITERS, int MIN_BLKS, int CW_RAW, bool HDR_FOLD, bool TICKET_V5, int MODE_ILP, bool USE_Q32, int TBL_U4 = 1024>
__global__ void __launch_bounds__(TPB, MIN_BLKS) k_mine_tess_r30(
    uint32_t N, uint32_t M, uint32_t start_nonce,
    const uint16_t *__restrict__ d_aid_p1,
    const uint32_t *__restrict__ d_single,
    const uint32_t *__restrict__ d_pair,
    uint32_t *__restrict__ d_eval_cnt,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits, uint32_t k_one, uint32_t k_mul)
{
    extern __shared__ uint4 s_mem16[];
    uint16_t *s_ap1  = reinterpret_cast<uint16_t*>(s_mem16);
    uint4    *s_wq16 = s_mem16 + TBL_U4;
    for (uint32_t i = threadIdx.x; i < N; i += TPB) s_ap1[i] = d_aid_p1[i];
    __syncthreads();

    const uint32_t tid_global = blockIdx.x * TPB + threadIdx.x;
    const uint32_t stride = gridDim.x * TPB;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    constexpr int WQ_U4_PER_WARP = USE_Q32 ? 80 : 160;
    constexpr int Q_SLOTS = USE_Q32 ? 32 : 64;
    uint4 *wq_k0 = s_wq16 + warp * WQ_U4_PER_WARP;
    uint4 *wq_k1 = wq_k0 + Q_SLOTS;
    uint2 *wq_nm = reinterpret_cast<uint2*>(wq_k0 + 2 * Q_SLOTS);
    int w_head = 0, w_cnt = 0;
    uint32_t local_eval = 0u;
    constexpr int META_BITS = (CW_RAW <= 1) ? 16 : 12;

    if constexpr (MODE_ILP == 1) {
        for (int it = 0; it < ITERS; it += 2) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            const uint32_t n1 = n0 + stride;
            uint32_t k0[8], k1[8];
            if constexpr (HDR_FOLD) { d_b3_header_key_fma_v5(n0, k0, k_one); d_b3_header_key_fma_v5(n1, k1, k_one); }
            else { d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one); d_b3_header_key_fma_v4(c_pre_v4, n1, k1, k_one); }
            uint32_t rma = 0u, rmb = 0u;
            const bool keepa = d_chacha8_raw_r29<CW_RAW>(k0, N, s_ap1, rma, k_one, k_mul);
            if constexpr (USE_Q32) {
                d_push_if_q32_r30<META_BITS, TICKET_V5>(keepa, n0, k0, rma, lane, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
            } else {
                d_push_if_r29<META_BITS, TICKET_V5, false, false>(keepa, n0, k0, rma, 0u, lane, w_head, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
            }
            const bool keepb = d_chacha8_raw_r29<CW_RAW>(k1, N, s_ap1, rmb, k_one, k_mul);
            if constexpr (USE_Q32) {
                d_push_if_q32_r30<META_BITS, TICKET_V5>(keepb, n1, k1, rmb, lane, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
            } else {
                d_push_if_r29<META_BITS, TICKET_V5, false, false>(keepb, n1, k1, rmb, 0u, lane, w_head, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
            }
        }
    } else {
        for (int it = 0; it < ITERS; ++it) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            uint32_t k0[8];
            if constexpr (HDR_FOLD) d_b3_header_key_fma_v5(n0, k0, k_one);
            else d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one);
            uint32_t rma = 0u;
            const bool keepa = d_chacha8_raw_r29<CW_RAW>(k0, N, s_ap1, rma, k_one, k_mul);
            if constexpr (USE_Q32) {
                d_push_if_q32_r30<META_BITS, TICKET_V5>(keepa, n0, k0, rma, lane, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
            } else {
                d_push_if_r29<META_BITS, TICKET_V5, false, false>(keepa, n0, k0, rma, 0u, lane, w_head, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
            }
        }
    }
    if (lane < w_cnt) {
        const int tail_slot = USE_Q32 ? lane : ((w_head + lane) & 63);
        d_eval_slot_r29<META_BITS, TICKET_V5, false>(
            tail_slot, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_eval += __shfl_xor_sync(0xFFFFFFFFu, local_eval, off);
    if (lane == 0 && local_eval) atomicAdd(d_eval_cnt, local_eval);
}


// Unified single-pre-write Q32_V2 (cuts duplicated pre-flush / else STS.128 path!)
template <int META_BITS, bool TICKET_V5>
__device__ __forceinline__ void d_push_if_q32v2_r31(
    bool keep, uint32_t nonce, const uint32_t key[8], uint32_t raw_meta,
    int lane, int &w_cnt, uint32_t &local_eval,
    uint4 *wq_k0, uint4 *wq_k1, uint2 *wq_nm,
    uint32_t M, const uint32_t *__restrict__ d_single, const uint32_t *__restrict__ d_pair,
    uint32_t *__restrict__ d_hits, uint32_t max_hits, uint32_t k_one)
{
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
    if (mask) {
        uint32_t lt_m;
        asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
        const int n_add = __popc(mask);
        const int slot = w_cnt + __popc(mask & lt_m);
        if (keep) {
            local_eval++;
            if (slot < 32) {
                wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                wq_nm[slot] = make_uint2(nonce, raw_meta);
            }
        }
        w_cnt += n_add;
        if (w_cnt >= 32) {
            __syncwarp();
            d_eval_slot_r29<META_BITS, TICKET_V5, false>(
                lane, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
            w_cnt -= 32;
            __syncwarp();
            if (keep && slot >= 32) {
                const int s2 = slot - 32;
                wq_k0[s2] = make_uint4(key[0], key[1], key[2], key[3]);
                wq_k1[s2] = make_uint4(key[4], key[5], key[6], key[7]);
                wq_nm[s2] = make_uint2(nonce, raw_meta);
            }
            __syncwarp();
        }
    }
}

__device__ __forceinline__ bool d_cw_imad2h_raw_r31(
    uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3,
    uint32_t x4, uint32_t x5, uint32_t x6, uint32_t x7,
    uint32_t x8, uint32_t x9, uint32_t x10, uint32_t x11,
    uint32_t x12, uint32_t x13, uint32_t x14, uint32_t x15,
    const uint32_t k[8], uint32_t N, const uint16_t *__restrict__ s_ap1,
    uint32_t &raw_meta, uint32_t one, uint32_t k_mul)
{
    uint32_t rA = 0u, mulA = 1u, rB = 0u, mulB = 1u;
    auto cw2 = [&](uint32_t ua, uint32_t ub) {
        const uint32_t va = (uint32_t)s_ap1[__umulhi(ua, N)];
        const uint32_t vb = (uint32_t)s_ap1[__umulhi(ub, N)];
        asm("mad.lo.u32 %0, %1, %2, %0;" : "+r"(rA) : "r"(va), "r"(mulA));
        asm("mad.lo.u32 %0, %1, %2, %0;" : "+r"(rB) : "r"(vb), "r"(mulB));
        asm("{\n\t.reg .pred pa;\n\tsetp.ne.u32 pa, %1, 0;\n\t@pa mul.lo.u32 %0, %0, %2;\n\t}" : "+r"(mulA) : "r"(va), "r"(k_mul));
        asm("{\n\t.reg .pred pb;\n\tsetp.ne.u32 pb, %1, 0;\n\t@pb mul.lo.u32 %0, %0, %2;\n\t}" : "+r"(mulB) : "r"(vb), "r"(k_mul));
    };
    cw2(add_fma(x0,0x61707865u,one), add_fma(x8, k[4],one));
    cw2(add_fma(x1,0x3320646eu,one), add_fma(x9, k[5],one));
    cw2(add_fma(x2,0x79622d32u,one), add_fma(x10,k[6],one));
    cw2(add_fma(x3,0x6b206574u,one), add_fma(x11,k[7],one));
    cw2(add_fma(x4,k[0],one), x12); cw2(add_fma(x5,k[1],one), x13);
    cw2(add_fma(x6,k[2],one), x14); cw2(add_fma(x7,k[3],one), x15);
    uint32_t mul_tot, r01_m;
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(mul_tot) : "r"(mulA), "r"(mulB));
    asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r01_m) : "r"(rB), "r"(mulA), "r"(rA));
    raw_meta = r01_m;
    return mul_tot != 0u;
}

__device__ __forceinline__ void d_chacha8_paired_raw_r31(
    const uint32_t kA[8], const uint32_t kB[8], uint32_t N, const uint16_t *__restrict__ s_ap1,
    bool &keepA, uint32_t &rmA, bool &keepB, uint32_t &rmB, uint32_t one, uint32_t k_mul)
{
    uint32_t a0=0x61707865u,a1=0x3320646eu,a2=0x79622d32u,a3=0x6b206574u,
             a4=kA[0],a5=kA[1],a6=kA[2],a7=kA[3],a8=kA[4],a9=kA[5],a10=kA[6],a11=kA[7],a12=0u,a13=0u,a14=0u,a15=0u;
    uint32_t b0=0x61707865u,b1=0x3320646eu,b2=0x79622d32u,b3=0x6b206574u,
             b4=kB[0],b5=kB[1],b6=kB[2],b7=kB[3],b8=kB[4],b9=kB[5],b10=kB[6],b11=kB[7],b12=0u,b13=0u,b14=0u,b15=0u;
    #define QR_P31(va,vb,vc,vd, wa,wb,wc,wd, zf) \
        va=add_fma(va,vb,one); wa=add_fma(wa,wb,one); \
        vd=(zf)?d_rotr16(va):d_rotr16(vd^va); wd=(zf)?d_rotr16(wa):d_rotr16(wd^wa); \
        vc=add_fma(vc,vd,one); wc=add_fma(wc,wd,one); \
        vb=d_rotl12(vb^vc); wb=d_rotl12(wb^wc); \
        va=add_fma(va,vb,one); wa=add_fma(wa,wb,one); \
        vd=d_rotl8(vd^va); wd=d_rotl8(wd^wa); \
        vc=add_fma(vc,vd,one); wc=add_fma(wc,wd,one); \
        vb=d_rotl7(vb^vc); wb=d_rotl7(wb^wc);
    QR_P31(a0,a4,a8,a12,  b0,b4,b8,b12,  true); QR_P31(a1,a5,a9,a13,  b1,b5,b9,b13,  true);
    QR_P31(a2,a6,a10,a14, b2,b6,b10,b14, true); QR_P31(a3,a7,a11,a15, b3,b7,b11,b15, true);
    QR_P31(a0,a5,a10,a15, b0,b5,b10,b15, false); QR_P31(a1,a6,a11,a12, b1,b6,b11,b12, false);
    QR_P31(a2,a7,a8,a13,  b2,b7,b8,b13,  false); QR_P31(a3,a4,a9,a14,  b3,b4,b9,b14,  false);
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        QR_P31(a0,a4,a8,a12,  b0,b4,b8,b12,  false); QR_P31(a1,a5,a9,a13,  b1,b5,b9,b13,  false);
        QR_P31(a2,a6,a10,a14, b2,b6,b10,b14, false); QR_P31(a3,a7,a11,a15, b3,b7,b11,b15, false);
        QR_P31(a0,a5,a10,a15, b0,b5,b10,b15, false); QR_P31(a1,a6,a11,a12, b1,b6,b11,b12, false);
        QR_P31(a2,a7,a8,a13,  b2,b7,b8,b13,  false); QR_P31(a3,a4,a9,a14,  b3,b4,b9,b14,  false);
    }
    #undef QR_P31
    keepA = d_cw_imad2h_raw_r31(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15, kA, N, s_ap1, rmA, one, k_mul);
    keepB = d_cw_imad2h_raw_r31(b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15, kB, N, s_ap1, rmB, one, k_mul);
}

// Q_MODE: 0=Q64, 1=Q32 (v15), 2=Q32_V2
// MODE_ILP: 0=1-nonce, 1=B3_ILP2, 2=FULL_ILP2, 3=PAIRED_QR_RAW
template <int TPB, int ITERS, int MIN_BLKS, bool HDR_FOLD, int MODE_ILP, int Q_MODE, int TBL_U4 = 1024>
__global__ void __launch_bounds__(TPB, MIN_BLKS) k_mine_tess_r31(
    uint32_t N, uint32_t M, uint32_t start_nonce,
    const uint16_t *__restrict__ d_aid_p1,
    const uint32_t *__restrict__ d_single,
    const uint32_t *__restrict__ d_pair,
    uint32_t *__restrict__ d_eval_cnt,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits, uint32_t k_one, uint32_t k_mul)
{
    extern __shared__ uint4 s_mem16[];
    uint16_t *s_ap1  = reinterpret_cast<uint16_t*>(s_mem16);
    uint4    *s_wq16 = s_mem16 + TBL_U4;
    for (uint32_t i = threadIdx.x; i < N; i += TPB) s_ap1[i] = d_aid_p1[i];
    __syncthreads();

    const uint32_t tid_global = blockIdx.x * TPB + threadIdx.x;
    const uint32_t stride = gridDim.x * TPB;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    constexpr int WQ_U4 = (Q_MODE >= 1) ? 80 : 160;
    constexpr int QSL   = (Q_MODE >= 1) ? 32 : 64;
    uint4 *wq_k0 = s_wq16 + warp * WQ_U4;
    uint4 *wq_k1 = wq_k0 + QSL;
    uint2 *wq_nm = reinterpret_cast<uint2*>(wq_k0 + 2 * QSL);
    int w_head = 0, w_cnt = 0;
    uint32_t local_eval = 0u;

    auto push = [&](bool keep, uint32_t nn, const uint32_t k[8], uint32_t rm) {
        if constexpr (Q_MODE == 2) {
            d_push_if_q32v2_r31<12, true>(keep, nn, k, rm, lane, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
        } else if constexpr (Q_MODE == 1) {
            d_push_if_q32_r30<12, true>(keep, nn, k, rm, lane, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
        } else {
            d_push_if_r29<12, true, false, false>(keep, nn, k, rm, 0u, lane, w_head, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
        }
    };

    if constexpr (MODE_ILP == 1 || MODE_ILP == 2 || MODE_ILP == 3) {
        for (int it = 0; it < ITERS; it += 2) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            const uint32_t n1 = n0 + stride;
            uint32_t k0[8], k1[8];
            if constexpr (HDR_FOLD) { d_b3_header_key_fma_v5(n0, k0, k_one); d_b3_header_key_fma_v5(n1, k1, k_one); }
            else { d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one); d_b3_header_key_fma_v4(c_pre_v4, n1, k1, k_one); }
            uint32_t rma = 0u, rmb = 0u;
            if constexpr (MODE_ILP == 1) {
                const bool keepa = d_chacha8_raw_r29<3>(k0, N, s_ap1, rma, k_one, k_mul);
                push(keepa, n0, k0, rma);
                const bool keepb = d_chacha8_raw_r29<3>(k1, N, s_ap1, rmb, k_one, k_mul);
                push(keepb, n1, k1, rmb);
            } else if constexpr (MODE_ILP == 2) {
                const bool keepa = d_chacha8_raw_r29<3>(k0, N, s_ap1, rma, k_one, k_mul);
                const bool keepb = d_chacha8_raw_r29<3>(k1, N, s_ap1, rmb, k_one, k_mul);
                push(keepa, n0, k0, rma);
                push(keepb, n1, k1, rmb);
            } else {
                bool keepa = false, keepb = false;
                d_chacha8_paired_raw_r31(k0, k1, N, s_ap1, keepa, rma, keepb, rmb, k_one, k_mul);
                push(keepa, n0, k0, rma);
                push(keepb, n1, k1, rmb);
            }
        }
    } else {
        for (int it = 0; it < ITERS; ++it) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            uint32_t k0[8];
            if constexpr (HDR_FOLD) d_b3_header_key_fma_v5(n0, k0, k_one);
            else d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one);
            uint32_t rma = 0u;
            const bool keepa = d_chacha8_raw_r29<3>(k0, N, s_ap1, rma, k_one, k_mul);
            push(keepa, n0, k0, rma);
        }
    }
    if (lane < w_cnt) {
        const int tail_slot = (Q_MODE >= 1) ? lane : ((w_head + lane) & 63);
        d_eval_slot_r29<12, true, false>(
            tail_slot, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_eval += __shfl_xor_sync(0xFFFFFFFFu, local_eval, off);
    if (lane == 0 && local_eval) atomicAdd(d_eval_cnt, local_eval);
}


template <bool NO_RM_MASK>
__device__ __forceinline__ void d_eval_slot_r33(
    int slot,
    const uint4 *__restrict__ wq_k0,
    const uint4 *__restrict__ wq_k1,
    const uint2 *__restrict__ wq_nm,
    uint32_t M,
    const uint32_t *__restrict__ d_single,
    const uint32_t *__restrict__ d_pair,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits,
    uint32_t k_one)
{
    uint32_t blk[16];
    const uint4 q0 = wq_k0[slot], q1 = wq_k1[slot];
    const uint2 nm = wq_nm[slot];
    blk[8]=q0.x; blk[9]=q0.y; blk[10]=q0.z; blk[11]=q0.w;
    blk[12]=q1.x; blk[13]=q1.y; blk[14]=q1.z; blk[15]=q1.w;
    const uint32_t rm = nm.y;
    if (rm > 0xFFFu) {
        uint32_t s0 = (rm & 0xFFFu) - 1u;
        uint32_t s1 = NO_RM_MASK ? ((rm >> 12) - 1u) : (((rm >> 12) & 0xFFFu) - 1u);
        if (s0 > s1) { uint32_t t = s0; s0 = s1; s1 = t; }
        const uint64_t pidx = neb_pair_idx(s0, s1, M);
        const uint4 *p4 = reinterpret_cast<const uint4*>(d_pair + pidx * 8ull);
        uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
        blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
    } else if (rm != 0u) {
        const uint32_t s0 = rm - 1u;
        const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)s0 * 8u);
        uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
        blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
    } else {
        #pragma unroll
        for (int w = 0; w < 8; ++w) blk[w] = c_D0[w];
    }
    if (d_b3_ticket_le_fast_v5(blk, k_one)) neb_record_hit(nm.x, d_hits, max_hits);
}

template <bool NO_RM_MASK>
__device__ __forceinline__ void d_push_if_q32v2_r33(
    bool keep, uint32_t nonce, const uint32_t key[8], uint32_t raw_meta,
    int lane, int &w_cnt, uint32_t &local_eval,
    uint4 *wq_k0, uint4 *wq_k1, uint2 *wq_nm,
    uint32_t M, const uint32_t *__restrict__ d_single, const uint32_t *__restrict__ d_pair,
    uint32_t *__restrict__ d_hits, uint32_t max_hits, uint32_t k_one)
{
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
    if (mask) {
        uint32_t lt_m;
        asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
        const int n_add = __popc(mask);
        const int slot = w_cnt + __popc(mask & lt_m);
        if (keep) {
            local_eval++;
            if (slot < 32) {
                wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                wq_nm[slot] = make_uint2(nonce, raw_meta);
            }
        }
        w_cnt += n_add;
        if (w_cnt >= 32) {
            __syncwarp();
            d_eval_slot_r33<NO_RM_MASK>(
                lane, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
            w_cnt -= 32;
            __syncwarp();
            if (keep && slot >= 32) {
                const int s2 = slot - 32;
                wq_k0[s2] = make_uint4(key[0], key[1], key[2], key[3]);
                wq_k1[s2] = make_uint4(key[4], key[5], key[6], key[7]);
                wq_nm[s2] = make_uint2(nonce, raw_meta);
            }
            __syncwarp();
        }
    }
}

template <bool NO_RM_MASK>
__device__ __forceinline__ void d_push_if_q64_r33(
    bool keep, uint32_t nonce, const uint32_t key[8], uint32_t raw_meta,
    int lane, int &w_head, int &w_cnt, uint32_t &local_eval,
    uint4 *wq_k0, uint4 *wq_k1, uint2 *wq_nm,
    uint32_t M, const uint32_t *__restrict__ d_single, const uint32_t *__restrict__ d_pair,
    uint32_t *__restrict__ d_hits, uint32_t max_hits, uint32_t k_one)
{
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
    if (mask) {
        uint32_t lt_m;
        asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
        const int n_add = __popc(mask);
        const int pos = w_head + w_cnt + __popc(mask & lt_m);
        if (keep) {
            const int slot = pos & 63;
            wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
            wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
            wq_nm[slot] = make_uint2(nonce, raw_meta);
            local_eval++;
        }
        w_cnt += n_add;
        __syncwarp();
        if (w_cnt >= 32) {
            d_eval_slot_r33<NO_RM_MASK>(
                (w_head + lane) & 63, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
            w_head += 32;
            if (w_head >= 64) w_head -= 64;
            w_cnt -= 32;
            __syncwarp();
        }
    }
}

__device__ __forceinline__ bool d_cw_imad2h_trim_r33(
    uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3,
    uint32_t x4, uint32_t x5, uint32_t x6, uint32_t x7,
    uint32_t x8, uint32_t x9, uint32_t x10, uint32_t x11,
    uint32_t x12, uint32_t x13, uint32_t x14, uint32_t x15,
    const uint32_t k[8], uint32_t N, const uint16_t *__restrict__ s_ap1,
    uint32_t &raw_meta, uint32_t one, uint32_t k_mul)
{
    const uint32_t va0 = (uint32_t)s_ap1[__umulhi(add_fma(x0, 0x61707865u, one), N)];
    const uint32_t vb0 = (uint32_t)s_ap1[__umulhi(add_fma(x8, k[4], one), N)];
    uint32_t rA = va0, rB = vb0;
    uint32_t mulA = (va0 != 0u) ? k_mul : one;
    uint32_t mulB = (vb0 != 0u) ? k_mul : one;
    auto cw2 = [&](uint32_t ua, uint32_t ub) {
        const uint32_t va = (uint32_t)s_ap1[__umulhi(ua, N)];
        const uint32_t vb = (uint32_t)s_ap1[__umulhi(ub, N)];
        asm("mad.lo.u32 %0, %1, %2, %0;" : "+r"(rA) : "r"(va), "r"(mulA));
        asm("mad.lo.u32 %0, %1, %2, %0;" : "+r"(rB) : "r"(vb), "r"(mulB));
        asm("{\n\t.reg .pred pa;\n\tsetp.ne.u32 pa, %1, 0;\n\t@pa mul.lo.u32 %0, %0, %2;\n\t}" : "+r"(mulA) : "r"(va), "r"(k_mul));
        asm("{\n\t.reg .pred pb;\n\tsetp.ne.u32 pb, %1, 0;\n\t@pb mul.lo.u32 %0, %0, %2;\n\t}" : "+r"(mulB) : "r"(vb), "r"(k_mul));
    };
    cw2(add_fma(x1, 0x3320646eu, one), add_fma(x9,  k[5], one));
    cw2(add_fma(x2, 0x79622d32u, one), add_fma(x10, k[6], one));
    cw2(add_fma(x3, 0x6b206574u, one), add_fma(x11, k[7], one));
    cw2(add_fma(x4, k[0], one), x12); cw2(add_fma(x5, k[1], one), x13);
    cw2(add_fma(x6, k[2], one), x14); cw2(add_fma(x7, k[3], one), x15);
    uint32_t mul_tot, r01_m;
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(mul_tot) : "r"(mulA), "r"(mulB));
    asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r01_m) : "r"(rB), "r"(mulA), "r"(rA));
    raw_meta = r01_m;
    return mul_tot != 0u;
}


__device__ __forceinline__ bool d_cw_imad2h_x12early_r33(
    uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3,
    uint32_t x4, uint32_t x5, uint32_t x6, uint32_t x7,
    uint32_t x8, uint32_t x9, uint32_t x10, uint32_t x11,
    uint32_t x12, uint32_t x13, uint32_t x14, uint32_t x15,
    const uint32_t k[8], uint32_t N, const uint16_t *__restrict__ s_ap1,
    uint32_t &raw_meta, uint32_t one, uint32_t k_mul)
{
    const uint32_t va0 = (uint32_t)s_ap1[__umulhi(x12, N)];
    const uint32_t vb0 = (uint32_t)s_ap1[__umulhi(x14, N)];
    uint32_t rA = va0, rB = vb0;
    uint32_t mulA = (va0 != 0u) ? k_mul : one;
    uint32_t mulB = (vb0 != 0u) ? k_mul : one;
    auto cw2 = [&](uint32_t ua, uint32_t ub) {
        const uint32_t va = (uint32_t)s_ap1[__umulhi(ua, N)];
        const uint32_t vb = (uint32_t)s_ap1[__umulhi(ub, N)];
        asm("mad.lo.u32 %0, %1, %2, %0;" : "+r"(rA) : "r"(va), "r"(mulA));
        asm("mad.lo.u32 %0, %1, %2, %0;" : "+r"(rB) : "r"(vb), "r"(mulB));
        asm("{\n\t.reg .pred pa;\n\tsetp.ne.u32 pa, %1, 0;\n\t@pa mul.lo.u32 %0, %0, %2;\n\t}" : "+r"(mulA) : "r"(va), "r"(k_mul));
        asm("{\n\t.reg .pred pb;\n\tsetp.ne.u32 pb, %1, 0;\n\t@pb mul.lo.u32 %0, %0, %2;\n\t}" : "+r"(mulB) : "r"(vb), "r"(k_mul));
    };
    cw2(x13, x15);
    cw2(add_fma(x0, 0x61707865u, one), add_fma(x8,  k[4], one));
    cw2(add_fma(x1, 0x3320646eu, one), add_fma(x9,  k[5], one));
    cw2(add_fma(x2, 0x79622d32u, one), add_fma(x10, k[6], one));
    cw2(add_fma(x3, 0x6b206574u, one), add_fma(x11, k[7], one));
    cw2(add_fma(x4, k[0], one),        add_fma(x5,  k[1], one));
    cw2(add_fma(x6, k[2], one),        add_fma(x7,  k[3], one));
    uint32_t mul_tot, r01_m;
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(mul_tot) : "r"(mulA), "r"(mulB));
    asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r01_m) : "r"(rB), "r"(mulA), "r"(rA));
    raw_meta = r01_m;
    return mul_tot != 0u;
}

template <int CW_MODE>
__device__ __forceinline__ bool d_chacha8_raw_r33m(
    const uint32_t k[8], uint32_t N, const uint16_t *__restrict__ s_ap1,
    uint32_t &raw_meta, uint32_t one, uint32_t k_mul)
{
    if constexpr (CW_MODE == 0) {
        return d_chacha8_raw_r29<3>(k, N, s_ap1, raw_meta, one, k_mul);
    }
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=0u, x13=0u, x14=0u, x15=0u;
    #define CQR4_33Z(a0,b0,c0,d0, a1,b1,c1,d1, a2,b2,c2,d2, a3,b3,c3,d3) \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotr16(a0);       d1=d_rotr16(a1);       d2=d_rotr16(a2);       d3=d_rotr16(a3);       \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl12(b0^c0);    b1=d_rotl12(b1^c1);    b2=d_rotl12(b2^c2);    b3=d_rotl12(b3^c3);    \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotl8(d0^a0);     d1=d_rotl8(d1^a1);     d2=d_rotl8(d2^a2);     d3=d_rotl8(d3^a3);     \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl7(b0^c0);     b1=d_rotl7(b1^c1);     b2=d_rotl7(b2^c2);     b3=d_rotl7(b3^c3);
    #define CQR4_33(a0,b0,c0,d0, a1,b1,c1,d1, a2,b2,c2,d2, a3,b3,c3,d3) \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotr16(d0^a0);    d1=d_rotr16(d1^a1);    d2=d_rotr16(d2^a2);    d3=d_rotr16(d3^a3);    \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl12(b0^c0);    b1=d_rotl12(b1^c1);    b2=d_rotl12(b2^c2);    b3=d_rotl12(b3^c3);    \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotl8(d0^a0);     d1=d_rotl8(d1^a1);     d2=d_rotl8(d2^a2);     d3=d_rotl8(d3^a3);     \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl7(b0^c0);     b1=d_rotl7(b1^c1);     b2=d_rotl7(b2^c2);     b3=d_rotl7(b3^c3);
    CQR4_33Z(x0,x4,x8,x12, x1,x5,x9,x13, x2,x6,x10,x14, x3,x7,x11,x15);
    CQR4_33 (x0,x5,x10,x15, x1,x6,x11,x12, x2,x7,x8,x13, x3,x4,x9,x14);
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        CQR4_33(x0,x4,x8,x12, x1,x5,x9,x13, x2,x6,x10,x14, x3,x7,x11,x15);
        CQR4_33(x0,x5,x10,x15, x1,x6,x11,x12, x2,x7,x8,x13, x3,x4,x9,x14);
    }
    #undef CQR4_33Z
    #undef CQR4_33
    if constexpr (CW_MODE == 1) {
        return d_cw_imad2h_trim_r33(x0,x1,x2,x3,x4,x5,x6,x7,x8,x9,x10,x11,x12,x13,x14,x15, k, N, s_ap1, raw_meta, one, k_mul);
    } else {
        return d_cw_imad2h_x12early_r33(x0,x1,x2,x3,x4,x5,x6,x7,x8,x9,x10,x11,x12,x13,x14,x15, k, N, s_ap1, raw_meta, one, k_mul);
    }
}

template <int TPB, int ITERS, int MIN_BLKS, bool HDR_FOLD, int MODE_ILP, int Q_MODE, int TBL_U4, int CW_MODE>
__global__ void __launch_bounds__(TPB, MIN_BLKS) k_mine_tess_r33m(
    uint32_t N, uint32_t M, uint32_t start_nonce,
    const uint16_t *__restrict__ d_aid_p1,
    const uint32_t *__restrict__ d_single,
    const uint32_t *__restrict__ d_pair,
    uint32_t *__restrict__ d_eval_cnt,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits, uint32_t k_one, uint32_t k_mul)
{
    extern __shared__ uint4 s_mem16[];
    uint16_t *s_ap1  = reinterpret_cast<uint16_t*>(s_mem16);
    uint4    *s_wq16 = s_mem16 + TBL_U4;
    for (uint32_t i = threadIdx.x; i < N; i += TPB) s_ap1[i] = d_aid_p1[i];
    __syncthreads();

    const uint32_t tid_global = blockIdx.x * TPB + threadIdx.x;
    const uint32_t stride = gridDim.x * TPB;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    constexpr int WQ_U4 = (Q_MODE >= 1) ? 80 : 160;
    constexpr int QSL   = (Q_MODE >= 1) ? 32 : 64;
    uint4 *wq_k0 = s_wq16 + warp * WQ_U4;
    uint4 *wq_k1 = wq_k0 + QSL;
    uint2 *wq_nm = reinterpret_cast<uint2*>(wq_k0 + 2 * QSL);
    int w_head = 0, w_cnt = 0;
    uint32_t local_eval = 0u;

    auto push = [&](bool keep, uint32_t nn, const uint32_t k[8], uint32_t rm) {
        if constexpr (Q_MODE == 2) {
            d_push_if_q32v2_r33<(CW_MODE > 0)>(keep, nn, k, rm, lane, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
        } else {
            d_push_if_q64_r33<(CW_MODE > 0)>(keep, nn, k, rm, lane, w_head, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
        }
    };

    if constexpr (MODE_ILP == 1) {
        for (int it = 0; it < ITERS; it += 2) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            const uint32_t n1 = n0 + stride;
            uint32_t k0[8], k1[8];
            if constexpr (HDR_FOLD) { d_b3_header_key_fma_v5(n0, k0, k_one); d_b3_header_key_fma_v5(n1, k1, k_one); }
            else { d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one); d_b3_header_key_fma_v4(c_pre_v4, n1, k1, k_one); }
            uint32_t rma = 0u, rmb = 0u;
            const bool keepa = d_chacha8_raw_r33m<CW_MODE>(k0, N, s_ap1, rma, k_one, k_mul);
            push(keepa, n0, k0, rma);
            const bool keepb = d_chacha8_raw_r33m<CW_MODE>(k1, N, s_ap1, rmb, k_one, k_mul);
            push(keepb, n1, k1, rmb);
        }
    } else {
        for (int it = 0; it < ITERS; ++it) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            uint32_t k0[8];
            if constexpr (HDR_FOLD) d_b3_header_key_fma_v5(n0, k0, k_one);
            else d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one);
            uint32_t rma = 0u;
            const bool keepa = d_chacha8_raw_r33m<CW_MODE>(k0, N, s_ap1, rma, k_one, k_mul);
            push(keepa, n0, k0, rma);
        }
    }
    if (lane < w_cnt) {
        const int tail_slot = (Q_MODE >= 1) ? lane : ((w_head + lane) & 63);
        d_eval_slot_r33<(CW_MODE > 0)>(
            tail_slot, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_eval += __shfl_xor_sync(0xFFFFFFFFu, local_eval, off);
    if (lane == 0 && local_eval) atomicAdd(d_eval_cnt, local_eval);
}


__device__ __forceinline__ uint32_t d_max_u32(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("max.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

template <bool RM_SUMMAX>
__device__ __forceinline__ void d_eval_slot_r35(
    int slot,
    const uint4 *__restrict__ wq_k0,
    const uint4 *__restrict__ wq_k1,
    const uint2 *__restrict__ wq_nm,
    uint32_t M,
    const uint32_t *__restrict__ d_single,
    const uint32_t *__restrict__ d_pair,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits,
    uint32_t k_one)
{
    uint32_t blk[16];
    const uint4 q0 = wq_k0[slot], q1 = wq_k1[slot];
    const uint2 nm = wq_nm[slot];
    blk[8]=q0.x; blk[9]=q0.y; blk[10]=q0.z; blk[11]=q0.w;
    blk[12]=q1.x; blk[13]=q1.y; blk[14]=q1.z; blk[15]=q1.w;
    const uint32_t rm = nm.y;
    if constexpr (RM_SUMMAX) {
        if (rm > 0xFFFFu) {
            const uint32_t s0 = (rm >> 16) - 0x2001u;
            const uint32_t s1 = (rm & 0xFFFFu) - 0x2001u;
            const uint64_t pidx = neb_pair_idx(s0, s1, M);
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_pair + pidx * 8ull);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else if (rm != 0u) {
            const uint32_t s0 = rm - 0x2001u;
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)s0 * 8u);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else {
            #pragma unroll
            for (int w = 0; w < 8; ++w) blk[w] = c_D0[w];
        }
    } else {
        if (rm > 0xFFFu) {
            uint32_t s0 = (rm & 0xFFFu) - 1u;
            uint32_t s1 = ((rm >> 12) & 0xFFFu) - 1u;
            if (s0 > s1) { uint32_t t = s0; s0 = s1; s1 = t; }
            const uint64_t pidx = neb_pair_idx(s0, s1, M);
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_pair + pidx * 8ull);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else if (rm != 0u) {
            const uint32_t s0 = rm - 1u;
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)s0 * 8u);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else {
            #pragma unroll
            for (int w = 0; w < 8; ++w) blk[w] = c_D0[w];
        }
    }
    if (d_b3_ticket_le_fast_v5(blk, k_one)) neb_record_hit(nm.x, d_hits, max_hits);
}

template <int Q_MODE, bool RM_SUMMAX>
__device__ __forceinline__ void d_push_r35(
    bool keep, uint32_t nonce, const uint32_t key[8], uint32_t raw_meta,
    int lane, int &w_head, int &w_cnt, uint32_t &local_eval,
    uint4 *wq_k0, uint4 *wq_k1, uint2 *wq_nm,
    uint32_t M, const uint32_t *__restrict__ d_single, const uint32_t *__restrict__ d_pair,
    uint32_t *__restrict__ d_hits, uint32_t max_hits, uint32_t k_one)
{
    if constexpr (Q_MODE == 2) {
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask) {
            uint32_t lt_m;
            asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
            const int n_add = __popc(mask);
            const int slot = w_cnt + __popc(mask & lt_m);
            if (keep) {
                local_eval++;
                if (slot < 32) {
                    wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                    wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                    wq_nm[slot] = make_uint2(nonce, raw_meta);
                }
            }
            w_cnt += n_add;
            if (w_cnt >= 32) {
                __syncwarp();
                d_eval_slot_r35<RM_SUMMAX>(
                    lane, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
                w_cnt -= 32;
                __syncwarp();
                if (keep && slot >= 32) {
                    const int s2 = slot - 32;
                    wq_k0[s2] = make_uint4(key[0], key[1], key[2], key[3]);
                    wq_k1[s2] = make_uint4(key[4], key[5], key[6], key[7]);
                    wq_nm[s2] = make_uint2(nonce, raw_meta);
                }
                __syncwarp();
            }
        }
    } else {
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask) {
            uint32_t lt_m;
            asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
            const int n_add = __popc(mask);
            const int pos = w_head + w_cnt + __popc(mask & lt_m);
            if (keep) {
                const int slot = pos & 63;
                wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                wq_nm[slot] = make_uint2(nonce, raw_meta);
                local_eval++;
            }
            w_cnt += n_add;
            __syncwarp();
            if (w_cnt >= 32) {
                d_eval_slot_r35<RM_SUMMAX>(
                    (w_head + lane) & 63, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
                w_head = (w_head + 32) & 63;
                w_cnt -= 32;
                __syncwarp();
            }
        }
    }
}

// CW_OPT:
//  0 = V18_BASE (CW2T if sm120 Q_MODE==2 else CW_RAW=3)
//  1 = SUMMAX_IMAD (depth-4 add_fma S + max.u32 M, std order)
//  2 = SUMMAX_IMAD_X12E (x12..x15 loads before 12 add_fma feed-forwards)
//  3 = SUMMAX_IADD3 (3-input native + tree S + max.u32 M)
//  4 = SUMMAX_MIX (5x native 3-input + then 5x add_fma S + max.u32 M)
template <int CW_OPT, bool USE_CW2T_BASE>
__device__ __forceinline__ bool d_chacha8_r35(
    const uint32_t k[8], uint32_t N, const uint16_t *__restrict__ s_ap1,
    uint32_t &raw_meta, uint32_t one, uint32_t k_mul)
{
    if constexpr (CW_OPT == 0 && !USE_CW2T_BASE) {
        return d_chacha8_raw_r29<3>(k, N, s_ap1, raw_meta, one, k_mul);
    }
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=0u, x13=0u, x14=0u, x15=0u;

    #define CQR4_35Z(a0,b0,c0,d0, a1,b1,c1,d1, a2,b2,c2,d2, a3,b3,c3,d3) \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotr16(a0);       d1=d_rotr16(a1);       d2=d_rotr16(a2);       d3=d_rotr16(a3);       \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl12(b0^c0);    b1=d_rotl12(b1^c1);    b2=d_rotl12(b2^c2);    b3=d_rotl12(b3^c3);    \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotl8(d0^a0);     d1=d_rotl8(d1^a1);     d2=d_rotl8(d2^a2);     d3=d_rotl8(d3^a3);     \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl7(b0^c0);     b1=d_rotl7(b1^c1);     b2=d_rotl7(b2^c2);     b3=d_rotl7(b3^c3);
    #define CQR4_35(a0,b0,c0,d0, a1,b1,c1,d1, a2,b2,c2,d2, a3,b3,c3,d3) \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotr16(d0^a0);    d1=d_rotr16(d1^a1);    d2=d_rotr16(d2^a2);    d3=d_rotr16(d3^a3);    \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl12(b0^c0);    b1=d_rotl12(b1^c1);    b2=d_rotl12(b2^c2);    b3=d_rotl12(b3^c3);    \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotl8(d0^a0);     d1=d_rotl8(d1^a1);     d2=d_rotl8(d2^a2);     d3=d_rotl8(d3^a3);     \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl7(b0^c0);     b1=d_rotl7(b1^c1);     b2=d_rotl7(b2^c2);     b3=d_rotl7(b3^c3);
    CQR4_35Z(x0,x4,x8,x12, x1,x5,x9,x13, x2,x6,x10,x14, x3,x7,x11,x15);
    CQR4_35 (x0,x5,x10,x15, x1,x6,x11,x12, x2,x7,x8,x13, x3,x4,x9,x14);
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        CQR4_35(x0,x4,x8,x12, x1,x5,x9,x13, x2,x6,x10,x14, x3,x7,x11,x15);
        CQR4_35(x0,x5,x10,x15, x1,x6,x11,x12, x2,x7,x8,x13, x3,x4,x9,x14);
    }
    #undef CQR4_35Z
    #undef CQR4_35

    if constexpr (CW_OPT == 0) {
        return d_cw_imad2h_trim_r33(x0,x1,x2,x3,x4,x5,x6,x7,x8,x9,x10,x11,x12,x13,x14,x15, k, N, s_ap1, raw_meta, one, k_mul);
    }

    uint32_t v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15;
    if constexpr (CW_OPT == 2) {
        // Overlap x12..x15 SMEM loads with 12 add_fma feed-forwards
        v12 = (uint32_t)s_ap1[__umulhi(x12, N)];
        v13 = (uint32_t)s_ap1[__umulhi(x13, N)];
        v14 = (uint32_t)s_ap1[__umulhi(x14, N)];
        v15 = (uint32_t)s_ap1[__umulhi(x15, N)];
        const uint32_t w0  = add_fma(x0, 0x61707865u, one), w1  = add_fma(x1, 0x3320646eu, one);
        const uint32_t w2  = add_fma(x2, 0x79622d32u, one), w3  = add_fma(x3, 0x6b206574u, one);
        const uint32_t w4  = add_fma(x4,  k[0], one),       w5  = add_fma(x5,  k[1], one);
        const uint32_t w6  = add_fma(x6,  k[2], one),       w7  = add_fma(x7,  k[3], one);
        const uint32_t w8  = add_fma(x8,  k[4], one),       w9  = add_fma(x9,  k[5], one);
        const uint32_t w10 = add_fma(x10, k[6], one),       w11 = add_fma(x11, k[7], one);
        v0  = (uint32_t)s_ap1[__umulhi(w0,  N)]; v1  = (uint32_t)s_ap1[__umulhi(w1,  N)];
        v2  = (uint32_t)s_ap1[__umulhi(w2,  N)]; v3  = (uint32_t)s_ap1[__umulhi(w3,  N)];
        v4  = (uint32_t)s_ap1[__umulhi(w4,  N)]; v5  = (uint32_t)s_ap1[__umulhi(w5,  N)];
        v6  = (uint32_t)s_ap1[__umulhi(w6,  N)]; v7  = (uint32_t)s_ap1[__umulhi(w7,  N)];
        v8  = (uint32_t)s_ap1[__umulhi(w8,  N)]; v9  = (uint32_t)s_ap1[__umulhi(w9,  N)];
        v10 = (uint32_t)s_ap1[__umulhi(w10, N)]; v11 = (uint32_t)s_ap1[__umulhi(w11, N)];
    } else {
        v0  = (uint32_t)s_ap1[__umulhi(add_fma(x0, 0x61707865u, one), N)];
        v1  = (uint32_t)s_ap1[__umulhi(add_fma(x1, 0x3320646eu, one), N)];
        v2  = (uint32_t)s_ap1[__umulhi(add_fma(x2, 0x79622d32u, one), N)];
        v3  = (uint32_t)s_ap1[__umulhi(add_fma(x3, 0x6b206574u, one), N)];
        v4  = (uint32_t)s_ap1[__umulhi(add_fma(x4,  k[0], one), N)];
        v5  = (uint32_t)s_ap1[__umulhi(add_fma(x5,  k[1], one), N)];
        v6  = (uint32_t)s_ap1[__umulhi(add_fma(x6,  k[2], one), N)];
        v7  = (uint32_t)s_ap1[__umulhi(add_fma(x7,  k[3], one), N)];
        v8  = (uint32_t)s_ap1[__umulhi(add_fma(x8,  k[4], one), N)];
        v9  = (uint32_t)s_ap1[__umulhi(add_fma(x9,  k[5], one), N)];
        v10 = (uint32_t)s_ap1[__umulhi(add_fma(x10, k[6], one), N)];
        v11 = (uint32_t)s_ap1[__umulhi(add_fma(x11, k[7], one), N)];
        v12 = (uint32_t)s_ap1[__umulhi(x12, N)];
        v13 = (uint32_t)s_ap1[__umulhi(x13, N)];
        v14 = (uint32_t)s_ap1[__umulhi(x14, N)];
        v15 = (uint32_t)s_ap1[__umulhi(x15, N)];
    }

    uint32_t S;
    if constexpr (CW_OPT == 1 || CW_OPT == 2) {
        const uint32_t s0 = add_fma(v0, v1, one),   s1 = add_fma(v2, v3, one);
        const uint32_t s2 = add_fma(v4, v5, one),   s3 = add_fma(v6, v7, one);
        const uint32_t s4 = add_fma(v8, v9, one),   s5 = add_fma(v10, v11, one);
        const uint32_t s6 = add_fma(v12, v13, one), s7 = add_fma(v14, v15, one);
        const uint32_t t0 = add_fma(s0, s1, one),   t1 = add_fma(s2, s3, one);
        const uint32_t t2 = add_fma(s4, s5, one),   t3 = add_fma(s6, s7, one);
        S = add_fma(add_fma(t0, t1, one), add_fma(t2, t3, one), one);
    } else if constexpr (CW_OPT == 3) {
        const uint32_t q0 = v0 + v1 + v2,   q1 = v3 + v4 + v5,   q2 = v6 + v7 + v8;
        const uint32_t q3 = v9 + v10 + v11, q4 = v12 + v13 + v14;
        const uint32_t r0 = q0 + q1 + q2,   r1 = q3 + q4 + v15;
        S = r0 + r1;
    } else {
        const uint32_t q0 = v0 + v1 + v2,   q1 = v3 + v4 + v5,   q2 = v6 + v7 + v8;
        const uint32_t q3 = v9 + v10 + v11, q4 = v12 + v13 + v14;
        const uint32_t r0 = add_fma(q0, q1, one), r1 = add_fma(q2, q3, one), r2 = add_fma(q4, v15, one);
        S = add_fma(add_fma(r0, r1, one), r2, one);
    }

    const uint32_t m0 = d_max_u32(v0, v1),   m1 = d_max_u32(v2, v3);
    const uint32_t m2 = d_max_u32(v4, v5),   m3 = d_max_u32(v6, v7);
    const uint32_t m4 = d_max_u32(v8, v9),   m5 = d_max_u32(v10, v11);
    const uint32_t m6 = d_max_u32(v12, v13), m7 = d_max_u32(v14, v15);
    const uint32_t n0 = d_max_u32(m0, m1),   n1 = d_max_u32(m2, m3);
    const uint32_t n2 = d_max_u32(m4, m5),   n3 = d_max_u32(m6, m7);
    const uint32_t M  = d_max_u32(d_max_u32(n0, n1), d_max_u32(n2, n3));

    raw_meta = __byte_perm(M, S - M, 0x5410u);
    return S < 0x6000u;
}

template <int TPB, int ITERS, int MIN_BLKS, bool HDR_FOLD, int MODE_ILP, int Q_MODE, int TBL_U4, int CW_OPT>
__global__ void __launch_bounds__(TPB, MIN_BLKS) k_mine_tess_r35(
    uint32_t N, uint32_t M, uint32_t start_nonce,
    const uint16_t *__restrict__ d_aid_p1,
    const uint32_t *__restrict__ d_single,
    const uint32_t *__restrict__ d_pair,
    uint32_t *__restrict__ d_eval_cnt,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits, uint32_t k_one, uint32_t k_mul)
{
    constexpr bool RM_SUMMAX = (CW_OPT >= 1);
    constexpr bool USE_CW2T_BASE = (Q_MODE == 2);
    extern __shared__ uint4 s_mem16[];
    uint16_t *s_ap1  = reinterpret_cast<uint16_t*>(s_mem16);
    uint4    *s_wq16 = s_mem16 + TBL_U4;
    #pragma unroll 1
    for (uint32_t i = threadIdx.x; i < N; i += TPB) {
        const uint16_t v = d_aid_p1[i];
        s_ap1[i] = RM_SUMMAX ? (v ? (uint16_t)(v | 0x2000u) : (uint16_t)0u) : v;
    }
    __syncthreads();

    const uint32_t tid_global = blockIdx.x * TPB + threadIdx.x;
    const uint32_t stride = gridDim.x * TPB;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    constexpr int WQ_U4 = (Q_MODE >= 1) ? 80 : 160;
    constexpr int QSL   = (Q_MODE >= 1) ? 32 : 64;
    uint4 *wq_k0 = s_wq16 + warp * WQ_U4;
    uint4 *wq_k1 = wq_k0 + QSL;
    uint2 *wq_nm = reinterpret_cast<uint2*>(wq_k0 + 2 * QSL);
    int w_head = 0, w_cnt = 0;
    uint32_t local_eval = 0u;

    auto push = [&](bool keep, uint32_t nn, const uint32_t k[8], uint32_t rm) {
        d_push_r35<Q_MODE, RM_SUMMAX>(
            keep, nn, k, rm, lane, w_head, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
    };

    if constexpr (MODE_ILP == 1) {
        for (int it = 0; it < ITERS; it += 2) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            const uint32_t n1 = n0 + stride;
            uint32_t k0[8], k1[8];
            if constexpr (HDR_FOLD) { d_b3_header_key_fma_v5(n0, k0, k_one); d_b3_header_key_fma_v5(n1, k1, k_one); }
            else { d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one); d_b3_header_key_fma_v4(c_pre_v4, n1, k1, k_one); }
            uint32_t rma = 0u, rmb = 0u;
            const bool keepa = d_chacha8_r35<CW_OPT, USE_CW2T_BASE>(k0, N, s_ap1, rma, k_one, k_mul);
            push(keepa, n0, k0, rma);
            const bool keepb = d_chacha8_r35<CW_OPT, USE_CW2T_BASE>(k1, N, s_ap1, rmb, k_one, k_mul);
            push(keepb, n1, k1, rmb);
        }
    } else {
        for (int it = 0; it < ITERS; ++it) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            uint32_t k0[8];
            if constexpr (HDR_FOLD) d_b3_header_key_fma_v5(n0, k0, k_one);
            else d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one);
            uint32_t rma = 0u;
            const bool keepa = d_chacha8_r35<CW_OPT, USE_CW2T_BASE>(k0, N, s_ap1, rma, k_one, k_mul);
            push(keepa, n0, k0, rma);
        }
    }
    if (lane < w_cnt) {
        const int tail_slot = (Q_MODE >= 1) ? lane : ((w_head + lane) & 63);
        d_eval_slot_r35<RM_SUMMAX>(tail_slot, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_eval += __shfl_xor_sync(0xFFFFFFFFu, local_eval, off);
    if (lane == 0 && local_eval) atomicAdd(d_eval_cnt, local_eval);
}


__device__ __forceinline__ uint32_t d_max_u32_r36(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("max.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ uint64_t neb_pair_idx32(uint32_t a, uint32_t b, uint32_t M) {
    return (uint64_t)(((a * (2u * M - 1u - a)) >> 1) + b);
}

template <bool RM_SUMMAX, bool USE_PIDX32>
__device__ __forceinline__ void d_eval_slot_r36(
    int slot,
    const uint4 *__restrict__ wq_k0,
    const uint4 *__restrict__ wq_k1,
    const uint2 *__restrict__ wq_nm,
    uint32_t M,
    const uint32_t *__restrict__ d_single,
    const uint32_t *__restrict__ d_pair,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits,
    uint32_t k_one)
{
    uint32_t blk[16];
    const uint4 q0 = wq_k0[slot], q1 = wq_k1[slot];
    const uint2 nm = wq_nm[slot];
    blk[8]=q0.x; blk[9]=q0.y; blk[10]=q0.z; blk[11]=q0.w;
    blk[12]=q1.x; blk[13]=q1.y; blk[14]=q1.z; blk[15]=q1.w;
    const uint32_t rm = nm.y;
    if constexpr (RM_SUMMAX) {
        if (rm > 0xFFFFu) {
            const uint32_t s0 = (rm >> 16) - 0x2001u;
            const uint32_t s1 = (rm & 0xFFFFu) - 0x2001u;
            const uint64_t pidx = USE_PIDX32 ? neb_pair_idx32(s0, s1, M) : neb_pair_idx(s0, s1, M);
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_pair + pidx * 8ull);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else if (rm != 0u) {
            const uint32_t s0 = rm - 0x2001u;
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)s0 * 8u);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else {
            #pragma unroll
            for (int w = 0; w < 8; ++w) blk[w] = c_D0[w];
        }
    } else {
        if (rm > 0xFFFu) {
            uint32_t s0 = (rm & 0xFFFu) - 1u;
            uint32_t s1 = (rm >> 12) - 1u;
            if (s0 > s1) { uint32_t t = s0; s0 = s1; s1 = t; }
            const uint64_t pidx = USE_PIDX32 ? neb_pair_idx32(s0, s1, M) : neb_pair_idx(s0, s1, M);
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_pair + pidx * 8ull);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else if (rm != 0u) {
            const uint32_t s0 = rm - 1u;
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)s0 * 8u);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else {
            #pragma unroll
            for (int w = 0; w < 8; ++w) blk[w] = c_D0[w];
        }
    }
    if (d_b3_ticket_le_fast_v5(blk, k_one)) neb_record_hit(nm.x, d_hits, max_hits);
}

template <int Q_MODE, bool RM_SUMMAX, bool USE_PIDX32>
__device__ __forceinline__ void d_push_r36(
    bool keep, uint32_t nonce, const uint32_t key[8], uint32_t raw_meta,
    int lane, int &w_head, int &w_cnt, uint32_t &local_eval,
    uint4 *wq_k0, uint4 *wq_k1, uint2 *wq_nm,
    uint32_t M, const uint32_t *__restrict__ d_single, const uint32_t *__restrict__ d_pair,
    uint32_t *__restrict__ d_hits, uint32_t max_hits, uint32_t k_one)
{
    if constexpr (Q_MODE == 2) {
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask) {
            uint32_t lt_m;
            asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
            const int n_add = __popc(mask);
            const int slot = w_cnt + __popc(mask & lt_m);
            if (keep) {
                local_eval++;
                if (slot < 32) {
                    wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                    wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                    wq_nm[slot] = make_uint2(nonce, raw_meta);
                }
            }
            w_cnt += n_add;
            if (w_cnt >= 32) {
                __syncwarp();
                d_eval_slot_r36<RM_SUMMAX, USE_PIDX32>(
                    lane, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
                w_cnt -= 32;
                __syncwarp();
                if (keep && slot >= 32) {
                    const int s2 = slot - 32;
                    wq_k0[s2] = make_uint4(key[0], key[1], key[2], key[3]);
                    wq_k1[s2] = make_uint4(key[4], key[5], key[6], key[7]);
                    wq_nm[s2] = make_uint2(nonce, raw_meta);
                }
                __syncwarp();
            }
        }
    } else {
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask) {
            uint32_t lt_m;
            asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
            const int n_add = __popc(mask);
            const int pos = w_head + w_cnt + __popc(mask & lt_m);
            if (keep) {
                const int slot = pos & 63;
                wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                wq_nm[slot] = make_uint2(nonce, raw_meta);
                local_eval++;
            }
            w_cnt += n_add;
            __syncwarp();
            if (w_cnt >= 32) {
                d_eval_slot_r36<RM_SUMMAX, USE_PIDX32>(
                    (w_head + lane) & 63, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
                w_head = (w_head + 32) & 63;
                w_cnt -= 32;
                __syncwarp();
            }
        }
    }
}

// CW_OPT_R36:
//   0 = CW2T (v19 sm_120)
//   1 = SUMMAX_IMAD (16-reg v0..v15, IMAD tree)
//   2 = SUMMAX_X12E (16-reg, x12..x15 loads first, IMAD tree)
//   3 = SUMMAX_IADD3 (16-reg, native + tree)
//   4 = SUMMAX2S_IMAD (4 accumulator regs: sA, mA, sB, mB)
//   5 = SUMMAX2S_IADD3 (4 accumulator regs, IADD3 sA/sB pairs)
//   6 = SUMMAX4S_IADD3 (8 accumulator regs: 4 chunks x 4 words)
//   7 = SUMMAX2S_X12E (x12..x15 first into sA/sB/mA/mB, then remaining)
template <int CW_OPT>
__device__ __forceinline__ bool d_chacha8_r36(
    const uint32_t k[8], uint32_t N, const uint16_t *__restrict__ s_ap1,
    uint32_t &raw_meta, uint32_t one, uint32_t k_mul)
{
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=0u, x13=0u, x14=0u, x15=0u;

    #define CQR4_36Z(a0,b0,c0,d0, a1,b1,c1,d1, a2,b2,c2,d2, a3,b3,c3,d3) \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotr16(a0);       d1=d_rotr16(a1);       d2=d_rotr16(a2);       d3=d_rotr16(a3);       \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl12(b0^c0);    b1=d_rotl12(b1^c1);    b2=d_rotl12(b2^c2);    b3=d_rotl12(b3^c3);    \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotl8(d0^a0);     d1=d_rotl8(d1^a1);     d2=d_rotl8(d2^a2);     d3=d_rotl8(d3^a3);     \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl7(b0^c0);     b1=d_rotl7(b1^c1);     b2=d_rotl7(b2^c2);     b3=d_rotl7(b3^c3);
    #define CQR4_36(a0,b0,c0,d0, a1,b1,c1,d1, a2,b2,c2,d2, a3,b3,c3,d3) \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotr16(d0^a0);    d1=d_rotr16(d1^a1);    d2=d_rotr16(d2^a2);    d3=d_rotr16(d3^a3);    \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl12(b0^c0);    b1=d_rotl12(b1^c1);    b2=d_rotl12(b2^c2);    b3=d_rotl12(b3^c3);    \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotl8(d0^a0);     d1=d_rotl8(d1^a1);     d2=d_rotl8(d2^a2);     d3=d_rotl8(d3^a3);     \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl7(b0^c0);     b1=d_rotl7(b1^c1);     b2=d_rotl7(b2^c2);     b3=d_rotl7(b3^c3);
    CQR4_36Z(x0,x4,x8,x12, x1,x5,x9,x13, x2,x6,x10,x14, x3,x7,x11,x15);
    CQR4_36 (x0,x5,x10,x15, x1,x6,x11,x12, x2,x7,x8,x13, x3,x4,x9,x14);
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        CQR4_36(x0,x4,x8,x12, x1,x5,x9,x13, x2,x6,x10,x14, x3,x7,x11,x15);
        CQR4_36(x0,x5,x10,x15, x1,x6,x11,x12, x2,x7,x8,x13, x3,x4,x9,x14);
    }
    #undef CQR4_36Z
    #undef CQR4_36

    if constexpr (CW_OPT == 0) {
        return d_cw_imad2h_trim_r33(x0,x1,x2,x3,x4,x5,x6,x7,x8,x9,x10,x11,x12,x13,x14,x15, k, N, s_ap1, raw_meta, one, k_mul);
    }

    auto ld = [&](uint32_t u) -> uint32_t { return (uint32_t)s_ap1[__umulhi(u, N)]; };

    uint32_t S = 0u, M = 0u;
    if constexpr (CW_OPT == 4) {
        // SUMMAX2S_IMAD
        uint32_t sA = ld(add_fma(x0, 0x61707865u, one)), mA = sA;
        uint32_t sB = ld(add_fma(x8, k[4], one)),        mB = sB;
        auto acc2 = [&](uint32_t ua, uint32_t ub) {
            const uint32_t va = ld(ua), vb = ld(ub);
            sA = add_fma(sA, va, one); mA = d_max_u32_r36(mA, va);
            sB = add_fma(sB, vb, one); mB = d_max_u32_r36(mB, vb);
        };
        acc2(add_fma(x1, 0x3320646eu, one), add_fma(x9,  k[5], one));
        acc2(add_fma(x2, 0x79622d32u, one), add_fma(x10, k[6], one));
        acc2(add_fma(x3, 0x6b206574u, one), add_fma(x11, k[7], one));
        acc2(add_fma(x4, k[0], one), x12);
        acc2(add_fma(x5, k[1], one), x13);
        acc2(add_fma(x6, k[2], one), x14);
        acc2(add_fma(x7, k[3], one), x15);
        S = add_fma(sA, sB, one);
        M = d_max_u32_r36(mA, mB);
    } else if constexpr (CW_OPT == 5 || CW_OPT == 7) {
        // SUMMAX2S_IADD3 (5) or SUMMAX2S_X12E (7): 4 accumulator regs + 3-input IADD3 pairs
        uint32_t sA = 0u, mA = 0u, sB = 0u, mB = 0u;
        if constexpr (CW_OPT == 7) {
            const uint32_t v12 = ld(x12), v13 = ld(x13), v14 = ld(x14), v15 = ld(x15);
            const uint32_t w0  = add_fma(x0, 0x61707865u, one), w1  = add_fma(x1, 0x3320646eu, one);
            const uint32_t w2  = add_fma(x2, 0x79622d32u, one), w3  = add_fma(x3, 0x6b206574u, one);
            const uint32_t w4  = add_fma(x4,  k[0], one),       w5  = add_fma(x5,  k[1], one);
            const uint32_t w6  = add_fma(x6,  k[2], one),       w7  = add_fma(x7,  k[3], one);
            const uint32_t w8  = add_fma(x8,  k[4], one),       w9  = add_fma(x9,  k[5], one);
            const uint32_t w10 = add_fma(x10, k[6], one),       w11 = add_fma(x11, k[7], one);
            sA = v12 + v13; mA = d_max_u32_r36(v12, v13);
            sB = v14 + v15; mB = d_max_u32_r36(v14, v15);
            auto step2 = [&](uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
                const uint32_t va0 = ld(a0), va1 = ld(a1), vb0 = ld(b0), vb1 = ld(b1);
                sA = sA + va0 + va1; mA = d_max_u32_r36(mA, d_max_u32_r36(va0, va1));
                sB = sB + vb0 + vb1; mB = d_max_u32_r36(mB, d_max_u32_r36(vb0, vb1));
            };
            step2(w0, w1, w6, w7);
            step2(w2, w3, w8, w9);
            step2(w4, w5, w10, w11);
        } else {
            const uint32_t v0 = ld(add_fma(x0, 0x61707865u, one)), v1 = ld(add_fma(x1, 0x3320646eu, one));
            const uint32_t v8 = ld(add_fma(x8, k[4], one)),        v9 = ld(add_fma(x9, k[5], one));
            sA = v0 + v1; mA = d_max_u32_r36(v0, v1);
            sB = v8 + v9; mB = d_max_u32_r36(v8, v9);
            auto step2 = [&](uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
                const uint32_t va0 = ld(a0), va1 = ld(a1), vb0 = ld(b0), vb1 = ld(b1);
                sA = sA + va0 + va1; mA = d_max_u32_r36(mA, d_max_u32_r36(va0, va1));
                sB = sB + vb0 + vb1; mB = d_max_u32_r36(mB, d_max_u32_r36(vb0, vb1));
            };
            step2(add_fma(x2, 0x79622d32u, one), add_fma(x3, 0x6b206574u, one), add_fma(x10, k[6], one), add_fma(x11, k[7], one));
            step2(add_fma(x4, k[0], one),        add_fma(x5, k[1], one),        x12, x13);
            step2(add_fma(x6, k[2], one),        add_fma(x7, k[3], one),        x14, x15);
        }
        S = sA + sB;
        M = d_max_u32_r36(mA, mB);
    } else if constexpr (CW_OPT == 6) {
        // SUMMAX4S_IADD3
        uint32_t s0=ld(x12), m0=s0, s1=ld(x13), m1=s1, s2=ld(x14), m2=s2, s3=ld(x15), m3=s3;
        auto acc4 = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) {
            const uint32_t a0=ld(u0), a1=ld(u1), a2=ld(u2), a3=ld(u3);
            s0 += a0; m0 = d_max_u32_r36(m0, a0);
            s1 += a1; m1 = d_max_u32_r36(m1, a1);
            s2 += a2; m2 = d_max_u32_r36(m2, a2);
            s3 += a3; m3 = d_max_u32_r36(m3, a3);
        };
        acc4(add_fma(x0,0x61707865u,one), add_fma(x1,0x3320646eu,one), add_fma(x2,0x79622d32u,one), add_fma(x3,0x6b206574u,one));
        acc4(add_fma(x4,k[0],one),        add_fma(x5,k[1],one),        add_fma(x6,k[2],one),        add_fma(x7,k[3],one));
        acc4(add_fma(x8,k[4],one),        add_fma(x9,k[5],one),        add_fma(x10,k[6],one),       add_fma(x11,k[7],one));
        S = (s0 + s1 + s2) + s3;
        M = d_max_u32_r36(d_max_u32_r36(m0, m1), d_max_u32_r36(m2, m3));
    } else {
        // CW_OPT 1, 2, 3 (R35 SUMMAX_IMAD / SUMMAX_X12E / SUMMAX_IADD3)
        uint32_t v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15;
        if constexpr (CW_OPT == 2) {
            v12 = ld(x12); v13 = ld(x13); v14 = ld(x14); v15 = ld(x15);
            const uint32_t w0  = add_fma(x0, 0x61707865u, one), w1  = add_fma(x1, 0x3320646eu, one);
            const uint32_t w2  = add_fma(x2, 0x79622d32u, one), w3  = add_fma(x3, 0x6b206574u, one);
            const uint32_t w4  = add_fma(x4,  k[0], one),       w5  = add_fma(x5,  k[1], one);
            const uint32_t w6  = add_fma(x6,  k[2], one),       w7  = add_fma(x7,  k[3], one);
            const uint32_t w8  = add_fma(x8,  k[4], one),       w9  = add_fma(x9,  k[5], one);
            const uint32_t w10 = add_fma(x10, k[6], one),       w11 = add_fma(x11, k[7], one);
            v0=ld(w0); v1=ld(w1); v2=ld(w2); v3=ld(w3); v4=ld(w4); v5=ld(w5);
            v6=ld(w6); v7=ld(w7); v8=ld(w8); v9=ld(w9); v10=ld(w10); v11=ld(w11);
        } else {
            v0=ld(add_fma(x0,0x61707865u,one)); v1=ld(add_fma(x1,0x3320646eu,one));
            v2=ld(add_fma(x2,0x79622d32u,one)); v3=ld(add_fma(x3,0x6b206574u,one));
            v4=ld(add_fma(x4,k[0],one)); v5=ld(add_fma(x5,k[1],one)); v6=ld(add_fma(x6,k[2],one)); v7=ld(add_fma(x7,k[3],one));
            v8=ld(add_fma(x8,k[4],one)); v9=ld(add_fma(x9,k[5],one)); v10=ld(add_fma(x10,k[6],one)); v11=ld(add_fma(x11,k[7],one));
            v12=ld(x12); v13=ld(x13); v14=ld(x14); v15=ld(x15);
        }
        if constexpr (CW_OPT == 3) {
            const uint32_t q0 = v0+v1+v2, q1 = v3+v4+v5, q2 = v6+v7+v8, q3 = v9+v10+v11, q4 = v12+v13+v14;
            S = (q0 + q1 + q2) + (q3 + q4 + v15);
        } else {
            const uint32_t s0=add_fma(v0,v1,one), s1=add_fma(v2,v3,one), s2=add_fma(v4,v5,one), s3=add_fma(v6,v7,one);
            const uint32_t s4=add_fma(v8,v9,one), s5=add_fma(v10,v11,one), s6=add_fma(v12,v13,one), s7=add_fma(v14,v15,one);
            S = add_fma(add_fma(add_fma(s0,s1,one), add_fma(s2,s3,one), one), add_fma(add_fma(s4,s5,one), add_fma(s6,s7,one), one), one);
        }
        const uint32_t m0=d_max_u32_r36(v0,v1), m1=d_max_u32_r36(v2,v3), m2=d_max_u32_r36(v4,v5), m3=d_max_u32_r36(v6,v7);
        const uint32_t m4=d_max_u32_r36(v8,v9), m5=d_max_u32_r36(v10,v11), m6=d_max_u32_r36(v12,v13), m7=d_max_u32_r36(v14,v15);
        M = d_max_u32_r36(d_max_u32_r36(d_max_u32_r36(m0,m1), d_max_u32_r36(m2,m3)), d_max_u32_r36(d_max_u32_r36(m4,m5), d_max_u32_r36(m6,m7)));
    }

    raw_meta = __byte_perm(M, S - M, 0x5410u);
    return S < 0x6000u;
}

template <int TPB, int ITERS, int MIN_BLKS, bool HDR_FOLD, int MODE_ILP, int Q_MODE, int TBL_U4, int CW_OPT, bool USE_PIDX32, bool Q64_1EVAL>
__global__ void __launch_bounds__(TPB, MIN_BLKS) k_mine_tess_r36(
    uint32_t N, uint32_t M, uint32_t start_nonce,
    const uint16_t *__restrict__ d_aid_p1,
    const uint32_t *__restrict__ d_single,
    const uint32_t *__restrict__ d_pair,
    uint32_t *__restrict__ d_eval_cnt,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits, uint32_t k_one, uint32_t k_mul)
{
    constexpr bool RM_SUMMAX = (CW_OPT >= 1);
    extern __shared__ uint4 s_mem16[];
    uint16_t *s_ap1  = reinterpret_cast<uint16_t*>(s_mem16);
    uint4    *s_wq16 = s_mem16 + TBL_U4;
    if constexpr (RM_SUMMAX) {
        #pragma unroll 1
        for (uint32_t i = threadIdx.x; i < N; i += TPB) {
            const uint16_t v = d_aid_p1[i];
            s_ap1[i] = v ? (uint16_t)(v | 0x2000u) : (uint16_t)0u;
        }
    } else {
        for (uint32_t i = threadIdx.x; i < N; i += TPB) s_ap1[i] = d_aid_p1[i];
    }
    __syncthreads();

    const uint32_t tid_global = blockIdx.x * TPB + threadIdx.x;
    const uint32_t stride = gridDim.x * TPB;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    constexpr int WQ_U4 = (Q_MODE >= 1) ? 80 : 160;
    constexpr int QSL   = (Q_MODE >= 1) ? 32 : 64;
    uint4 *wq_k0 = s_wq16 + warp * WQ_U4;
    uint4 *wq_k1 = wq_k0 + QSL;
    uint2 *wq_nm = reinterpret_cast<uint2*>(wq_k0 + 2 * QSL);
    int w_head = 0, w_cnt = 0;
    uint32_t local_eval = 0u;

    if constexpr (MODE_ILP == 1 && Q64_1EVAL && Q_MODE == 0) {
        uint32_t lt_m;
        asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
        for (int it = 0; it < ITERS; it += 2) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            const uint32_t n1 = n0 + stride;
            uint32_t k0[8], k1[8];
            if constexpr (HDR_FOLD) { d_b3_header_key_fma_v5(n0, k0, k_one); d_b3_header_key_fma_v5(n1, k1, k_one); }
            else { d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one); d_b3_header_key_fma_v4(c_pre_v4, n1, k1, k_one); }

            uint32_t rma = 0u, rmb = 0u;
            const bool keepa = d_chacha8_r36<CW_OPT>(k0, N, s_ap1, rma, k_one, k_mul);
            const uint32_t mask_a = __ballot_sync(0xFFFFFFFFu, keepa);
            if (mask_a) {
                const int n_a = __popc(mask_a);
                if (keepa) {
                    const int slot = (w_head + w_cnt + __popc(mask_a & lt_m)) & 63;
                    wq_k0[slot] = make_uint4(k0[0], k0[1], k0[2], k0[3]);
                    wq_k1[slot] = make_uint4(k0[4], k0[5], k0[6], k0[7]);
                    wq_nm[slot] = make_uint2(n0, rma);
                    local_eval++;
                }
                w_cnt += n_a;
            }

            const bool keepb = d_chacha8_r36<CW_OPT>(k1, N, s_ap1, rmb, k_one, k_mul);
            const uint32_t mask_b = __ballot_sync(0xFFFFFFFFu, keepb);
            if (mask_b || w_cnt >= 32) {
                const int n_b = __popc(mask_b);
                const int pos_b = w_cnt + __popc(mask_b & lt_m);
                if (keepb) {
                    local_eval++;
                    if (pos_b < 64) {
                        const int slot = (w_head + pos_b) & 63;
                        wq_k0[slot] = make_uint4(k1[0], k1[1], k1[2], k1[3]);
                        wq_k1[slot] = make_uint4(k1[4], k1[5], k1[6], k1[7]);
                        wq_nm[slot] = make_uint2(n1, rmb);
                    }
                }
                int total_cnt = w_cnt + n_b;
                if (total_cnt >= 32) {
                    bool spill_done = false;
                    #pragma unroll 1
                    do {
                        __syncwarp();
                        d_eval_slot_r36<RM_SUMMAX, USE_PIDX32>(
                            (w_head + lane) & 63, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
                        w_head = (w_head + 32) & 63;
                        total_cnt -= 32;
                        __syncwarp();
                        if (!spill_done && keepb && pos_b >= 64) {
                            const int s2 = (w_head + (pos_b - 32)) & 63;
                            wq_k0[s2] = make_uint4(k1[0], k1[1], k1[2], k1[3]);
                            wq_k1[s2] = make_uint4(k1[4], k1[5], k1[6], k1[7]);
                            wq_nm[s2] = make_uint2(n1, rmb);
                        }
                        spill_done = true;
                    } while (total_cnt >= 32);
                }
                w_cnt = total_cnt;
            }
        }
    } else if constexpr (MODE_ILP == 1) {
        for (int it = 0; it < ITERS; it += 2) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            const uint32_t n1 = n0 + stride;
            uint32_t k0[8], k1[8];
            if constexpr (HDR_FOLD) { d_b3_header_key_fma_v5(n0, k0, k_one); d_b3_header_key_fma_v5(n1, k1, k_one); }
            else { d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one); d_b3_header_key_fma_v4(c_pre_v4, n1, k1, k_one); }
            uint32_t rma = 0u, rmb = 0u;
            const bool keepa = d_chacha8_r36<CW_OPT>(k0, N, s_ap1, rma, k_one, k_mul);
            d_push_r36<Q_MODE, RM_SUMMAX, USE_PIDX32>(keepa, n0, k0, rma, lane, w_head, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
            const bool keepb = d_chacha8_r36<CW_OPT>(k1, N, s_ap1, rmb, k_one, k_mul);
            d_push_r36<Q_MODE, RM_SUMMAX, USE_PIDX32>(keepb, n1, k1, rmb, lane, w_head, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
        }
    } else {
        for (int it = 0; it < ITERS; ++it) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            uint32_t k0[8];
            if constexpr (HDR_FOLD) d_b3_header_key_fma_v5(n0, k0, k_one);
            else d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one);
            uint32_t rma = 0u;
            const bool keepa = d_chacha8_r36<CW_OPT>(k0, N, s_ap1, rma, k_one, k_mul);
            d_push_r36<Q_MODE, RM_SUMMAX, USE_PIDX32>(keepa, n0, k0, rma, lane, w_head, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
        }
    }
    if (lane < w_cnt) {
        const int tail_slot = (Q_MODE >= 1) ? lane : ((w_head + lane) & 63);
        d_eval_slot_r36<RM_SUMMAX, USE_PIDX32>(tail_slot, wq_k0, wq_k1, wq_nm, M, d_single, d_pair, d_hits, max_hits, k_one);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_eval += __shfl_xor_sync(0xFFFFFFFFu, local_eval, off);
    if (lane == 0 && local_eval) atomicAdd(d_eval_cnt, local_eval);
}


// UNIF_MODE: 1 = UNIF_BL (branchless ternary), 2 = UNIF_IF
template <int UNIF_MODE>
__device__ __forceinline__ void d_eval_slot_r37(
    int slot,
    const uint4 *__restrict__ wq_k0,
    const uint4 *__restrict__ wq_k1,
    const uint2 *__restrict__ wq_nm,
    uint32_t M,
    const uint32_t *__restrict__ d_dig,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits,
    uint32_t k_one)
{
    uint32_t blk[16];
    const uint4 q0 = wq_k0[slot], q1 = wq_k1[slot];
    const uint2 nm = wq_nm[slot];
    blk[8]=q0.x; blk[9]=q0.y; blk[10]=q0.z; blk[11]=q0.w;
    blk[12]=q1.x; blk[13]=q1.y; blk[14]=q1.z; blk[15]=q1.w;
    const uint32_t rm = nm.y;
    uint32_t idx;
    if constexpr (UNIF_MODE == 1) {
        const uint32_t s0 = (rm >> 16) - 0x2001u;
        const uint32_t s1 = (rm & 0xFFFFu) - 0x2001u;
        const uint32_t idx2 = (1u + MAX_M_TESS) + (((s0 * (2u * M - 1u - s0)) >> 1) + s1);
        const uint32_t idx1 = (rm != 0u) ? (rm - 0x2000u) : 0u;
        idx = (rm > 0xFFFFu) ? idx2 : idx1;
    } else {
        if (rm > 0xFFFFu) {
            const uint32_t s0 = (rm >> 16) - 0x2001u;
            const uint32_t s1 = (rm & 0xFFFFu) - 0x2001u;
            idx = (1u + MAX_M_TESS) + (((s0 * (2u * M - 1u - s0)) >> 1) + s1);
        } else {
            idx = (rm != 0u) ? (rm - 0x2000u) : 0u;
        }
    }
    const uint4 *p4 = reinterpret_cast<const uint4*>(d_dig + (size_t)idx * 8u);
    uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
    blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
    if (d_b3_ticket_le_fast_v5(blk, k_one)) neb_record_hit(nm.x, d_hits, max_hits);
}

template <int Q_MODE, int UNIF_MODE>
__device__ __forceinline__ void d_push_r37(
    bool keep, uint32_t nonce, const uint32_t key[8], uint32_t raw_meta,
    int lane, int &w_head, int &w_cnt, uint32_t &local_eval,
    uint4 *wq_k0, uint4 *wq_k1, uint2 *wq_nm,
    uint32_t M, const uint32_t *__restrict__ d_dig,
    uint32_t *__restrict__ d_hits, uint32_t max_hits, uint32_t k_one)
{
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
    if constexpr (Q_MODE == 2) {
        if (mask) {
            uint32_t lt_m;
            asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
            const int n_add = __popc(mask);
            const int slot = w_cnt + __popc(mask & lt_m);
            if (keep) {
                local_eval++;
                if (slot < 32) {
                    wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                    wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                    wq_nm[slot] = make_uint2(nonce, raw_meta);
                }
            }
            w_cnt += n_add;
            if (w_cnt >= 32) {
                __syncwarp();
                d_eval_slot_r37<UNIF_MODE>(lane, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
                w_cnt -= 32;
                __syncwarp();
                if (keep && slot >= 32) {
                    const int s2 = slot - 32;
                    wq_k0[s2] = make_uint4(key[0], key[1], key[2], key[3]);
                    wq_k1[s2] = make_uint4(key[4], key[5], key[6], key[7]);
                    wq_nm[s2] = make_uint2(nonce, raw_meta);
                }
                __syncwarp();
            }
        }
    } else {
        if (mask) {
            uint32_t lt_m;
            asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
            const int n_add = __popc(mask);
            const int pos = w_head + w_cnt + __popc(mask & lt_m);
            if (keep) {
                const int slot = pos & 63;
                wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                wq_nm[slot] = make_uint2(nonce, raw_meta);
                local_eval++;
            }
            w_cnt += n_add;
            __syncwarp();
            if (w_cnt >= 32) {
                d_eval_slot_r37<UNIF_MODE>((w_head + lane) & 63, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
                w_head = (w_head + 32) & 63;
                w_cnt -= 32;
                __syncwarp();
            }
        }
    }
}

template <int TPB, int ITERS, int MIN_BLKS, bool HDR_FOLD, int MODE_ILP, int Q_MODE, int TBL_U4, int CW_OPT, int UNIF_MODE>
__global__ void __launch_bounds__(TPB, MIN_BLKS) k_mine_tess_r37(
    uint32_t N, uint32_t M, uint32_t start_nonce,
    const uint16_t *__restrict__ d_aid_p1,
    const uint32_t *__restrict__ d_dig,
    uint32_t *__restrict__ d_eval_cnt,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits, uint32_t k_one, uint32_t k_mul)
{
    extern __shared__ uint4 s_mem16[];
    uint16_t *s_ap1  = reinterpret_cast<uint16_t*>(s_mem16);
    uint4    *s_wq16 = s_mem16 + TBL_U4;
    #pragma unroll 1
    for (uint32_t i = threadIdx.x; i < N; i += TPB) {
        const uint16_t v = d_aid_p1[i];
        s_ap1[i] = v ? (uint16_t)(v | 0x2000u) : (uint16_t)0u;
    }
    __syncthreads();

    const uint32_t tid_global = blockIdx.x * TPB + threadIdx.x;
    const uint32_t stride = gridDim.x * TPB;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    constexpr int WQ_U4 = (Q_MODE >= 1) ? 80 : 160;
    constexpr int QSL   = (Q_MODE >= 1) ? 32 : 64;
    uint4 *wq_k0 = s_wq16 + warp * WQ_U4;
    uint4 *wq_k1 = wq_k0 + QSL;
    uint2 *wq_nm = reinterpret_cast<uint2*>(wq_k0 + 2 * QSL);
    int w_head = 0, w_cnt = 0;
    uint32_t local_eval = 0u;

    if constexpr (MODE_ILP == 1) {
        for (int it = 0; it < ITERS; it += 2) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            const uint32_t n1 = n0 + stride;
            uint32_t k0[8], k1[8];
            if constexpr (HDR_FOLD) { d_b3_header_key_fma_v5(n0, k0, k_one); d_b3_header_key_fma_v5(n1, k1, k_one); }
            else { d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one); d_b3_header_key_fma_v4(c_pre_v4, n1, k1, k_one); }
            uint32_t rma = 0u, rmb = 0u;
            const bool keepa = d_chacha8_r36<CW_OPT>(k0, N, s_ap1, rma, k_one, k_mul);
            d_push_r37<Q_MODE, UNIF_MODE>(keepa, n0, k0, rma, lane, w_head, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
            const bool keepb = d_chacha8_r36<CW_OPT>(k1, N, s_ap1, rmb, k_one, k_mul);
            d_push_r37<Q_MODE, UNIF_MODE>(keepb, n1, k1, rmb, lane, w_head, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
        }
    } else {
        for (int it = 0; it < ITERS; ++it) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            uint32_t k0[8];
            if constexpr (HDR_FOLD) d_b3_header_key_fma_v5(n0, k0, k_one);
            else d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one);
            uint32_t rma = 0u;
            const bool keepa = d_chacha8_r36<CW_OPT>(k0, N, s_ap1, rma, k_one, k_mul);
            d_push_r37<Q_MODE, UNIF_MODE>(keepa, n0, k0, rma, lane, w_head, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
        }
    }
    if (lane < w_cnt) {
        const int tail_slot = (Q_MODE >= 1) ? lane : ((w_head + lane) & 63);
        d_eval_slot_r37<UNIF_MODE>(tail_slot, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_eval += __shfl_xor_sync(0xFFFFFFFFu, local_eval, off);
    if (lane == 0 && local_eval) atomicAdd(d_eval_cnt, local_eval);
}


// EVAL_MODE:
//   0 = v21 d_single/d_pair/c_D0 (if/else-if/else)
//   1 = v21 UNIF_BL (d_dig contiguous [D0, d_single, d_pair])
//   2 = UNIF_K12 (rm != 0u single/pair unified via d_single + off, rm == 0u via c_D0)
template <int EVAL_MODE>
__device__ __forceinline__ void d_eval_slot_r38(
    int slot,
    const uint4 *__restrict__ wq_k0,
    const uint4 *__restrict__ wq_k1,
    const uint2 *__restrict__ wq_nm,
    uint32_t M,
    const uint32_t *__restrict__ d_dig,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits,
    uint32_t k_one)
{
    uint32_t blk[16];
    const uint4 q0 = wq_k0[slot], q1 = wq_k1[slot];
    const uint2 nm = wq_nm[slot];
    blk[8]=q0.x; blk[9]=q0.y; blk[10]=q0.z; blk[11]=q0.w;
    blk[12]=q1.x; blk[13]=q1.y; blk[14]=q1.z; blk[15]=q1.w;
    const uint32_t rm = nm.y;
    const uint32_t *d_single = d_dig + 8u;
    const uint32_t *d_pair   = d_dig + (size_t)(1u + MAX_M_TESS) * 8u;
    if constexpr (EVAL_MODE == 1) {
        const uint32_t s0 = (rm >> 16) - 0x2001u;
        const uint32_t s1 = (rm & 0xFFFFu) - 0x2001u;
        const uint32_t idx2 = (1u + MAX_M_TESS) + (((s0 * (2u * M - 1u - s0)) >> 1) + s1);
        const uint32_t idx1 = (rm != 0u) ? (rm - 0x2000u) : 0u;
        const uint32_t idx  = (rm > 0xFFFFu) ? idx2 : idx1;
        const uint4 *p4 = reinterpret_cast<const uint4*>(d_dig + (size_t)idx * 8u);
        uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
        blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
    } else if constexpr (EVAL_MODE == 2) {
        if (rm != 0u) {
            const uint32_t s0 = (rm >> 16) - 0x2001u;
            const uint32_t s1 = (rm & 0xFFFFu) - 0x2001u;
            const uint32_t off2 = MAX_M_TESS + (((s0 * (2u * M - 1u - s0)) >> 1) + s1);
            const uint32_t off1 = rm - 0x2001u;
            const uint32_t off  = (rm > 0xFFFFu) ? off2 : off1;
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)off * 8u);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else {
            #pragma unroll
            for (int w = 0; w < 8; ++w) blk[w] = c_D0[w];
        }
    } else {
        if (rm > 0xFFFFu) {
            const uint32_t s0 = (rm >> 16) - 0x2001u;
            const uint32_t s1 = (rm & 0xFFFFu) - 0x2001u;
            const uint64_t pidx = neb_pair_idx32(s0, s1, M);
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_pair + pidx * 8ull);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else if (rm != 0u) {
            const uint32_t s0 = rm - 0x2001u;
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)s0 * 8u);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else {
            #pragma unroll
            for (int w = 0; w < 8; ++w) blk[w] = c_D0[w];
        }
    }
    if (d_b3_ticket_le_fast_v5(blk, k_one)) neb_record_hit(nm.x, d_hits, max_hits);
}

template <int Q_MODE, int EVAL_MODE>
__device__ __forceinline__ void d_push_r38(
    bool keep, uint32_t nonce, const uint32_t key[8], uint32_t raw_meta,
    int lane, int &w_head, int &w_cnt, uint32_t &local_eval,
    uint4 *wq_k0, uint4 *wq_k1, uint2 *wq_nm,
    uint32_t M, const uint32_t *__restrict__ d_dig,
    uint32_t *__restrict__ d_hits, uint32_t max_hits, uint32_t k_one)
{
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
    if constexpr (Q_MODE == 2) {
        if (mask) {
            uint32_t lt_m;
            asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
            const int n_add = __popc(mask);
            const int slot = w_cnt + __popc(mask & lt_m);
            if (keep) {
                local_eval++;
                if (slot < 32) {
                    wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                    wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                    wq_nm[slot] = make_uint2(nonce, raw_meta);
                }
            }
            w_cnt += n_add;
            if (w_cnt >= 32) {
                __syncwarp();
                d_eval_slot_r38<EVAL_MODE>(lane, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
                w_cnt -= 32;
                __syncwarp();
                if (keep && slot >= 32) {
                    const int s2 = slot - 32;
                    wq_k0[s2] = make_uint4(key[0], key[1], key[2], key[3]);
                    wq_k1[s2] = make_uint4(key[4], key[5], key[6], key[7]);
                    wq_nm[s2] = make_uint2(nonce, raw_meta);
                }
                __syncwarp();
            }
        }
    } else {
        if (mask) {
            uint32_t lt_m;
            asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
            const int n_add = __popc(mask);
            const int pos = w_head + w_cnt + __popc(mask & lt_m);
            if (keep) {
                const int slot = pos & 63;
                wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                wq_nm[slot] = make_uint2(nonce, raw_meta);
                local_eval++;
            }
            w_cnt += n_add;
            __syncwarp();
            if (w_cnt >= 32) {
                d_eval_slot_r38<EVAL_MODE>((w_head + lane) & 63, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
                w_head = (w_head + 32) & 63;
                w_cnt -= 32;
                __syncwarp();
            }
        }
    }
}

template <int TPB, int ITERS, int MIN_BLKS, bool HDR_FOLD, int MODE_ILP, int Q_MODE, int TBL_U4, int CW_OPT, int EVAL_MODE>
__global__ void __launch_bounds__(TPB, MIN_BLKS) k_mine_tess_r38(
    uint32_t N, uint32_t M, uint32_t start_nonce,
    const uint16_t *__restrict__ d_aid_p1,
    const uint32_t *__restrict__ d_dig,
    uint32_t *__restrict__ d_eval_cnt,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits, uint32_t k_one, uint32_t k_mul)
{
    extern __shared__ uint4 s_mem16[];
    uint16_t *s_ap1  = reinterpret_cast<uint16_t*>(s_mem16);
    uint4    *s_wq16 = s_mem16 + TBL_U4;
    #pragma unroll 1
    for (uint32_t i = threadIdx.x; i < N; i += TPB) {
        const uint16_t v = d_aid_p1[i];
        s_ap1[i] = v ? (uint16_t)(v | 0x2000u) : (uint16_t)0u;
    }
    __syncthreads();

    const uint32_t tid_global = blockIdx.x * TPB + threadIdx.x;
    const uint32_t stride = gridDim.x * TPB;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    constexpr int WQ_U4 = (Q_MODE >= 1) ? 80 : 160;
    constexpr int QSL   = (Q_MODE >= 1) ? 32 : 64;
    uint4 *wq_k0 = s_wq16 + warp * WQ_U4;
    uint4 *wq_k1 = wq_k0 + QSL;
    uint2 *wq_nm = reinterpret_cast<uint2*>(wq_k0 + 2 * QSL);
    int w_head = 0, w_cnt = 0;
    uint32_t local_eval = 0u;

    if constexpr (MODE_ILP == 1) {
        for (int it = 0; it < ITERS; it += 2) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            const uint32_t n1 = n0 + stride;
            uint32_t k0[8], k1[8];
            if constexpr (HDR_FOLD) { d_b3_header_key_fma_v5(n0, k0, k_one); d_b3_header_key_fma_v5(n1, k1, k_one); }
            else { d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one); d_b3_header_key_fma_v4(c_pre_v4, n1, k1, k_one); }
            uint32_t rma = 0u, rmb = 0u;
            const bool keepa = d_chacha8_r36<CW_OPT>(k0, N, s_ap1, rma, k_one, k_mul);
            d_push_r38<Q_MODE, EVAL_MODE>(keepa, n0, k0, rma, lane, w_head, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
            const bool keepb = d_chacha8_r36<CW_OPT>(k1, N, s_ap1, rmb, k_one, k_mul);
            d_push_r38<Q_MODE, EVAL_MODE>(keepb, n1, k1, rmb, lane, w_head, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
        }
    } else {
        for (int it = 0; it < ITERS; ++it) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            uint32_t k0[8];
            if constexpr (HDR_FOLD) d_b3_header_key_fma_v5(n0, k0, k_one);
            else d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one);
            uint32_t rma = 0u;
            const bool keepa = d_chacha8_r36<CW_OPT>(k0, N, s_ap1, rma, k_one, k_mul);
            d_push_r38<Q_MODE, EVAL_MODE>(keepa, n0, k0, rma, lane, w_head, w_cnt, local_eval, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
        }
    }
    if (lane < w_cnt) {
        const int tail_slot = (Q_MODE >= 1) ? lane : ((w_head + lane) & 63);
        d_eval_slot_r38<EVAL_MODE>(tail_slot, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_eval += __shfl_xor_sync(0xFFFFFFFFu, local_eval, off);
    if (lane == 0 && local_eval) atomicAdd(d_eval_cnt, local_eval);
}


// Round 39: SBASE_IMAD (ld.shared.u16 [idx*2 + s_base]), SUB_IMAD (mad.lo.u32 M,-1,S),
// CW_OPT=8 (SUMMAX4S_IMAD), and WQ_PIN (pinned SMEM uint32_t base + st/ld.shared.v4/v2).
template <int CW_OPT, bool SBASE_IMAD, bool SUB_IMAD>
__device__ __forceinline__ bool d_chacha8_r39(
    const uint32_t k[8], uint32_t N, const uint16_t *__restrict__ s_ap1, uint32_t s_base,
    uint32_t &raw_meta, uint32_t one, uint32_t k_mul)
{
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=0u, x13=0u, x14=0u, x15=0u;

    #define CQR4_39Z(a0,b0,c0,d0, a1,b1,c1,d1, a2,b2,c2,d2, a3,b3,c3,d3) \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotr16(a0);       d1=d_rotr16(a1);       d2=d_rotr16(a2);       d3=d_rotr16(a3);       \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl12(b0^c0);    b1=d_rotl12(b1^c1);    b2=d_rotl12(b2^c2);    b3=d_rotl12(b3^c3);    \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotl8(d0^a0);     d1=d_rotl8(d1^a1);     d2=d_rotl8(d2^a2);     d3=d_rotl8(d3^a3);     \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl7(b0^c0);     b1=d_rotl7(b1^c1);     b2=d_rotl7(b2^c2);     b3=d_rotl7(b3^c3);
    #define CQR4_39(a0,b0,c0,d0, a1,b1,c1,d1, a2,b2,c2,d2, a3,b3,c3,d3) \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotr16(d0^a0);    d1=d_rotr16(d1^a1);    d2=d_rotr16(d2^a2);    d3=d_rotr16(d3^a3);    \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl12(b0^c0);    b1=d_rotl12(b1^c1);    b2=d_rotl12(b2^c2);    b3=d_rotl12(b3^c3);    \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotl8(d0^a0);     d1=d_rotl8(d1^a1);     d2=d_rotl8(d2^a2);     d3=d_rotl8(d3^a3);     \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl7(b0^c0);     b1=d_rotl7(b1^c1);     b2=d_rotl7(b2^c2);     b3=d_rotl7(b3^c3);
    CQR4_39Z(x0,x4,x8,x12, x1,x5,x9,x13, x2,x6,x10,x14, x3,x7,x11,x15);
    CQR4_39 (x0,x5,x10,x15, x1,x6,x11,x12, x2,x7,x8,x13, x3,x4,x9,x14);
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        CQR4_39(x0,x4,x8,x12, x1,x5,x9,x13, x2,x6,x10,x14, x3,x7,x11,x15);
        CQR4_39(x0,x5,x10,x15, x1,x6,x11,x12, x2,x7,x8,x13, x3,x4,x9,x14);
    }
    #undef CQR4_39Z
    #undef CQR4_39

    auto ld = [&](uint32_t u) -> uint32_t {
        const uint32_t idx = __umulhi(u, N);
        if constexpr (SBASE_IMAD) {
            uint32_t off, val;
            asm("mad.lo.u32 %0, %1, 2, %2;" : "=r"(off) : "r"(idx), "r"(s_base));
            asm("ld.shared.u16 %0, [%1];" : "=r"(val) : "r"(off));
            return val;
        } else {
            return (uint32_t)s_ap1[idx];
        }
    };

    uint32_t S = 0u, M = 0u;
    if constexpr (CW_OPT == 4) {
        uint32_t sA = ld(add_fma(x0, 0x61707865u, one)), mA = sA;
        uint32_t sB = ld(add_fma(x8, k[4], one)),        mB = sB;
        auto acc2 = [&](uint32_t ua, uint32_t ub) {
            const uint32_t va = ld(ua), vb = ld(ub);
            sA = add_fma(sA, va, one); mA = d_max_u32_r36(mA, va);
            sB = add_fma(sB, vb, one); mB = d_max_u32_r36(mB, vb);
        };
        acc2(add_fma(x1, 0x3320646eu, one), add_fma(x9,  k[5], one));
        acc2(add_fma(x2, 0x79622d32u, one), add_fma(x10, k[6], one));
        acc2(add_fma(x3, 0x6b206574u, one), add_fma(x11, k[7], one));
        acc2(add_fma(x4, k[0], one), x12);
        acc2(add_fma(x5, k[1], one), x13);
        acc2(add_fma(x6, k[2], one), x14);
        acc2(add_fma(x7, k[3], one), x15);
        S = add_fma(sA, sB, one);
        M = d_max_u32_r36(mA, mB);
    } else if constexpr (CW_OPT == 5) {
        const uint32_t v0 = ld(add_fma(x0, 0x61707865u, one)), v1 = ld(add_fma(x1, 0x3320646eu, one));
        const uint32_t v8 = ld(add_fma(x8, k[4], one)),        v9 = ld(add_fma(x9, k[5], one));
        uint32_t sA = v0 + v1, mA = d_max_u32_r36(v0, v1);
        uint32_t sB = v8 + v9, mB = d_max_u32_r36(v8, v9);
        auto step2 = [&](uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
            const uint32_t va0 = ld(a0), va1 = ld(a1), vb0 = ld(b0), vb1 = ld(b1);
            sA = sA + va0 + va1; mA = d_max_u32_r36(mA, d_max_u32_r36(va0, va1));
            sB = sB + vb0 + vb1; mB = d_max_u32_r36(mB, d_max_u32_r36(vb0, vb1));
        };
        step2(add_fma(x2, 0x79622d32u, one), add_fma(x3, 0x6b206574u, one), add_fma(x10, k[6], one), add_fma(x11, k[7], one));
        step2(add_fma(x4, k[0], one),        add_fma(x5, k[1], one),        x12, x13);
        step2(add_fma(x6, k[2], one),        add_fma(x7, k[3], one),        x14, x15);
        S = sA + sB;
        M = d_max_u32_r36(mA, mB);
    } else if constexpr (CW_OPT == 6 || CW_OPT == 8) {
        uint32_t s0=ld(x12), m0=s0, s1=ld(x13), m1=s1, s2=ld(x14), m2=s2, s3=ld(x15), m3=s3;
        auto acc4 = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) {
            const uint32_t a0=ld(u0), a1=ld(u1), a2=ld(u2), a3=ld(u3);
            if constexpr (CW_OPT == 8) {
                s0 = add_fma(s0, a0, one); s1 = add_fma(s1, a1, one);
                s2 = add_fma(s2, a2, one); s3 = add_fma(s3, a3, one);
            } else {
                s0 += a0; s1 += a1; s2 += a2; s3 += a3;
            }
            m0 = d_max_u32_r36(m0, a0); m1 = d_max_u32_r36(m1, a1);
            m2 = d_max_u32_r36(m2, a2); m3 = d_max_u32_r36(m3, a3);
        };
        acc4(add_fma(x0,0x61707865u,one), add_fma(x1,0x3320646eu,one), add_fma(x2,0x79622d32u,one), add_fma(x3,0x6b206574u,one));
        acc4(add_fma(x4,k[0],one),        add_fma(x5,k[1],one),        add_fma(x6,k[2],one),        add_fma(x7,k[3],one));
        acc4(add_fma(x8,k[4],one),        add_fma(x9,k[5],one),        add_fma(x10,k[6],one),       add_fma(x11,k[7],one));
        if constexpr (CW_OPT == 8) {
            S = add_fma(add_fma(s0, s1, one), add_fma(s2, s3, one), one);
        } else {
            S = (s0 + s1 + s2) + s3;
        }
        M = d_max_u32_r36(d_max_u32_r36(m0, m1), d_max_u32_r36(m2, m3));
    } else {
        uint32_t v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15;
        if constexpr (CW_OPT == 2) {
            v12 = ld(x12); v13 = ld(x13); v14 = ld(x14); v15 = ld(x15);
            const uint32_t w0  = add_fma(x0, 0x61707865u, one), w1  = add_fma(x1, 0x3320646eu, one);
            const uint32_t w2  = add_fma(x2, 0x79622d32u, one), w3  = add_fma(x3, 0x6b206574u, one);
            const uint32_t w4  = add_fma(x4,  k[0], one),       w5  = add_fma(x5,  k[1], one);
            const uint32_t w6  = add_fma(x6,  k[2], one),       w7  = add_fma(x7,  k[3], one);
            const uint32_t w8  = add_fma(x8,  k[4], one),       w9  = add_fma(x9,  k[5], one);
            const uint32_t w10 = add_fma(x10, k[6], one),       w11 = add_fma(x11, k[7], one);
            v0=ld(w0); v1=ld(w1); v2=ld(w2); v3=ld(w3); v4=ld(w4); v5=ld(w5);
            v6=ld(w6); v7=ld(w7); v8=ld(w8); v9=ld(w9); v10=ld(w10); v11=ld(w11);
        } else {
            v0=ld(add_fma(x0,0x61707865u,one)); v1=ld(add_fma(x1,0x3320646eu,one));
            v2=ld(add_fma(x2,0x79622d32u,one)); v3=ld(add_fma(x3,0x6b206574u,one));
            v4=ld(add_fma(x4,k[0],one)); v5=ld(add_fma(x5,k[1],one)); v6=ld(add_fma(x6,k[2],one)); v7=ld(add_fma(x7,k[3],one));
            v8=ld(add_fma(x8,k[4],one)); v9=ld(add_fma(x9,k[5],one)); v10=ld(add_fma(x10,k[6],one)); v11=ld(add_fma(x11,k[7],one));
            v12=ld(x12); v13=ld(x13); v14=ld(x14); v15=ld(x15);
        }
        const uint32_t s0=add_fma(v0,v1,one), s1=add_fma(v2,v3,one), s2=add_fma(v4,v5,one), s3=add_fma(v6,v7,one);
        const uint32_t s4=add_fma(v8,v9,one), s5=add_fma(v10,v11,one), s6=add_fma(v12,v13,one), s7=add_fma(v14,v15,one);
        S = add_fma(add_fma(add_fma(s0,s1,one), add_fma(s2,s3,one), one), add_fma(add_fma(s4,s5,one), add_fma(s6,s7,one), one), one);
        const uint32_t m0=d_max_u32_r36(v0,v1), m1=d_max_u32_r36(v2,v3), m2=d_max_u32_r36(v4,v5), m3=d_max_u32_r36(v6,v7);
        const uint32_t m4=d_max_u32_r36(v8,v9), m5=d_max_u32_r36(v10,v11), m6=d_max_u32_r36(v12,v13), m7=d_max_u32_r36(v14,v15);
        M = d_max_u32_r36(d_max_u32_r36(d_max_u32_r36(m0,m1), d_max_u32_r36(m2,m3)), d_max_u32_r36(d_max_u32_r36(m4,m5), d_max_u32_r36(m6,m7)));
    }

    uint32_t s_minus_m;
    if constexpr (SUB_IMAD) {
        asm("mad.lo.u32 %0, %1, 0xffffffff, %2;" : "=r"(s_minus_m) : "r"(M), "r"(S));
    } else {
        s_minus_m = S - M;
    }
    raw_meta = __byte_perm(M, s_minus_m, 0x5410u);
    return S < 0x6000u;
}

template <int QSL>
__device__ __forceinline__ void d_wq_store_pin(
    uint32_t wq_base, int slot, const uint32_t key[8], uint32_t nonce, uint32_t raw_meta)
{
    uint32_t a16, a8;
    asm("mad.lo.u32 %0, %1, 16, %2;" : "=r"(a16) : "r"(slot), "r"(wq_base));
    asm("mad.lo.u32 %0, %1, 8, %2;"  : "=r"(a8)  : "r"(slot), "r"(wq_base));
    if constexpr (QSL == 32) {
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"      :: "r"(a16), "r"(key[0]), "r"(key[1]), "r"(key[2]), "r"(key[3]));
        asm volatile("st.shared.v4.u32 [%0+512], {%1,%2,%3,%4};"  :: "r"(a16), "r"(key[4]), "r"(key[5]), "r"(key[6]), "r"(key[7]));
        asm volatile("st.shared.v2.u32 [%0+1024], {%1,%2};"       :: "r"(a8),  "r"(nonce), "r"(raw_meta));
    } else {
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"      :: "r"(a16), "r"(key[0]), "r"(key[1]), "r"(key[2]), "r"(key[3]));
        asm volatile("st.shared.v4.u32 [%0+1024], {%1,%2,%3,%4};" :: "r"(a16), "r"(key[4]), "r"(key[5]), "r"(key[6]), "r"(key[7]));
        asm volatile("st.shared.v2.u32 [%0+2048], {%1,%2};"       :: "r"(a8),  "r"(nonce), "r"(raw_meta));
    }
}

template <int QSL>
__device__ __forceinline__ void d_wq_load_pin(
    uint32_t wq_base, int slot, uint4 &q0, uint4 &q1, uint2 &nm)
{
    uint32_t a16, a8;
    asm("mad.lo.u32 %0, %1, 16, %2;" : "=r"(a16) : "r"(slot), "r"(wq_base));
    asm("mad.lo.u32 %0, %1, 8, %2;"  : "=r"(a8)  : "r"(slot), "r"(wq_base));
    if constexpr (QSL == 32) {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"      : "=r"(q0.x), "=r"(q0.y), "=r"(q0.z), "=r"(q0.w) : "r"(a16));
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+512];"  : "=r"(q1.x), "=r"(q1.y), "=r"(q1.z), "=r"(q1.w) : "r"(a16));
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2+1024];"       : "=r"(nm.x), "=r"(nm.y) : "r"(a8));
    } else {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"      : "=r"(q0.x), "=r"(q0.y), "=r"(q0.z), "=r"(q0.w) : "r"(a16));
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(q1.x), "=r"(q1.y), "=r"(q1.z), "=r"(q1.w) : "r"(a16));
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2+2048];"       : "=r"(nm.x), "=r"(nm.y) : "r"(a8));
    }
}

template <int Q_MODE, int EVAL_MODE, bool WQ_PIN>
__device__ __forceinline__ void d_eval_slot_r39(
    int slot,
    uint32_t wq_base,
    const uint4 *__restrict__ wq_k0,
    const uint4 *__restrict__ wq_k1,
    const uint2 *__restrict__ wq_nm,
    uint32_t M,
    const uint32_t *__restrict__ d_dig,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits,
    uint32_t k_one)
{
    uint32_t blk[16];
    uint4 q0, q1;
    uint2 nm;
    if constexpr (WQ_PIN) {
        constexpr int QSL = (Q_MODE >= 1) ? 32 : 64;
        d_wq_load_pin<QSL>(wq_base, slot, q0, q1, nm);
    } else {
        q0 = wq_k0[slot]; q1 = wq_k1[slot]; nm = wq_nm[slot];
    }
    blk[8]=q0.x; blk[9]=q0.y; blk[10]=q0.z; blk[11]=q0.w;
    blk[12]=q1.x; blk[13]=q1.y; blk[14]=q1.z; blk[15]=q1.w;
    const uint32_t rm = nm.y;
    const uint32_t *d_single = d_dig + 8u;
    const uint32_t *d_pair   = d_dig + (size_t)(1u + MAX_M_TESS) * 8u;
    if constexpr (EVAL_MODE == 1) {
        const uint32_t s0 = (rm >> 16) - 0x2001u;
        const uint32_t s1 = (rm & 0xFFFFu) - 0x2001u;
        const uint32_t idx2 = (1u + MAX_M_TESS) + (((s0 * (2u * M - 1u - s0)) >> 1) + s1);
        const uint32_t idx1 = (rm != 0u) ? (rm - 0x2000u) : 0u;
        const uint32_t idx  = (rm > 0xFFFFu) ? idx2 : idx1;
        const uint4 *p4 = reinterpret_cast<const uint4*>(d_dig + (size_t)idx * 8u);
        uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
        blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
    } else if constexpr (EVAL_MODE == 2) {
        if (rm != 0u) {
            const uint32_t s0 = (rm >> 16) - 0x2001u;
            const uint32_t s1 = (rm & 0xFFFFu) - 0x2001u;
            const uint32_t off2 = MAX_M_TESS + (((s0 * (2u * M - 1u - s0)) >> 1) + s1);
            const uint32_t off1 = rm - 0x2001u;
            const uint32_t off  = (rm > 0xFFFFu) ? off2 : off1;
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)off * 8u);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else {
            #pragma unroll
            for (int w = 0; w < 8; ++w) blk[w] = c_D0[w];
        }
    } else {
        if (rm > 0xFFFFu) {
            const uint32_t s0 = (rm >> 16) - 0x2001u;
            const uint32_t s1 = (rm & 0xFFFFu) - 0x2001u;
            const uint64_t pidx = neb_pair_idx32(s0, s1, M);
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_pair + pidx * 8ull);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else if (rm != 0u) {
            const uint32_t s0 = rm - 0x2001u;
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)s0 * 8u);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else {
            #pragma unroll
            for (int w = 0; w < 8; ++w) blk[w] = c_D0[w];
        }
    }
    if (d_b3_ticket_le_fast_v5(blk, k_one)) neb_record_hit(nm.x, d_hits, max_hits);
}

template <int Q_MODE, int EVAL_MODE, bool WQ_PIN>
__device__ __forceinline__ void d_push_r39(
    bool keep, uint32_t nonce, const uint32_t key[8], uint32_t raw_meta,
    int lane, int &w_head, int &w_cnt, uint32_t &local_eval,
    uint32_t wq_base, uint4 *wq_k0, uint4 *wq_k1, uint2 *wq_nm,
    uint32_t M, const uint32_t *__restrict__ d_dig,
    uint32_t *__restrict__ d_hits, uint32_t max_hits, uint32_t k_one)
{
    constexpr int QSL = (Q_MODE >= 1) ? 32 : 64;
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
    if constexpr (Q_MODE == 2) {
        if (mask) {
            uint32_t lt_m;
            asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
            const int n_add = __popc(mask);
            const int slot = w_cnt + __popc(mask & lt_m);
            if (keep) {
                local_eval++;
                if (slot < 32) {
                    if constexpr (WQ_PIN) {
                        d_wq_store_pin<32>(wq_base, slot, key, nonce, raw_meta);
                    } else {
                        wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                        wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                        wq_nm[slot] = make_uint2(nonce, raw_meta);
                    }
                }
            }
            w_cnt += n_add;
            if (w_cnt >= 32) {
                __syncwarp();
                d_eval_slot_r39<Q_MODE, EVAL_MODE, WQ_PIN>(lane, wq_base, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
                w_cnt -= 32;
                __syncwarp();
                if (keep && slot >= 32) {
                    const int s2 = slot - 32;
                    if constexpr (WQ_PIN) {
                        d_wq_store_pin<32>(wq_base, s2, key, nonce, raw_meta);
                    } else {
                        wq_k0[s2] = make_uint4(key[0], key[1], key[2], key[3]);
                        wq_k1[s2] = make_uint4(key[4], key[5], key[6], key[7]);
                        wq_nm[s2] = make_uint2(nonce, raw_meta);
                    }
                }
                __syncwarp();
            }
        }
    } else {
        if (mask) {
            uint32_t lt_m;
            asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
            const int n_add = __popc(mask);
            const int pos = w_head + w_cnt + __popc(mask & lt_m);
            if (keep) {
                const int slot = pos & 63;
                if constexpr (WQ_PIN) {
                    d_wq_store_pin<QSL>(wq_base, slot, key, nonce, raw_meta);
                } else {
                    wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                    wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                    wq_nm[slot] = make_uint2(nonce, raw_meta);
                }
                local_eval++;
            }
            w_cnt += n_add;
            __syncwarp();
            if (w_cnt >= 32) {
                d_eval_slot_r39<Q_MODE, EVAL_MODE, WQ_PIN>((w_head + lane) & 63, wq_base, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
                w_head = (w_head + 32) & 63;
                w_cnt -= 32;
                __syncwarp();
            }
        }
    }
}

template <int TPB, int ITERS, int MIN_BLKS, bool HDR_FOLD, int MODE_ILP, int Q_MODE, int TBL_U4, int CW_OPT, int EVAL_MODE, bool SBASE_IMAD, bool SUB_IMAD, bool WQ_PIN>
__global__ void __launch_bounds__(TPB, MIN_BLKS) k_mine_tess_r39(
    uint32_t N, uint32_t M, uint32_t start_nonce,
    const uint16_t *__restrict__ d_aid_p1,
    const uint32_t *__restrict__ d_dig,
    uint32_t *__restrict__ d_eval_cnt,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits, uint32_t k_one, uint32_t k_mul)
{
    extern __shared__ uint4 s_mem16[];
    uint16_t *s_ap1  = reinterpret_cast<uint16_t*>(s_mem16);
    uint4    *s_wq16 = s_mem16 + TBL_U4;
    #pragma unroll 1
    for (uint32_t i = threadIdx.x; i < N; i += TPB) {
        const uint16_t v = d_aid_p1[i];
        s_ap1[i] = v ? (uint16_t)(v | 0x2000u) : (uint16_t)0u;
    }
    __syncthreads();

    uint32_t s_base = 0u;
    if constexpr (SBASE_IMAD) {
        s_base = (uint32_t)__cvta_generic_to_shared(s_ap1);
        asm("" : "+r"(s_base));
    }

    const uint32_t tid_global = blockIdx.x * TPB + threadIdx.x;
    const uint32_t stride = gridDim.x * TPB;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    constexpr int WQ_U4 = (Q_MODE >= 1) ? 80 : 160;
    constexpr int QSL   = (Q_MODE >= 1) ? 32 : 64;
    uint4 *wq_k0 = s_wq16 + warp * WQ_U4;
    uint4 *wq_k1 = wq_k0 + QSL;
    uint2 *wq_nm = reinterpret_cast<uint2*>(wq_k0 + 2 * QSL);
    uint32_t wq_base = 0u;
    if constexpr (WQ_PIN) {
        wq_base = (uint32_t)__cvta_generic_to_shared(wq_k0);
        asm("" : "+r"(wq_base));
    }

    int w_head = 0, w_cnt = 0;
    uint32_t local_eval = 0u;

    if constexpr (MODE_ILP == 1) {
        for (int it = 0; it < ITERS; it += 2) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            const uint32_t n1 = n0 + stride;
            uint32_t k0[8], k1[8];
            if constexpr (HDR_FOLD) { d_b3_header_key_fma_v5(n0, k0, k_one); d_b3_header_key_fma_v5(n1, k1, k_one); }
            else { d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one); d_b3_header_key_fma_v4(c_pre_v4, n1, k1, k_one); }
            uint32_t rma = 0u, rmb = 0u;
            const bool keepa = d_chacha8_r39<CW_OPT, SBASE_IMAD, SUB_IMAD>(k0, N, s_ap1, s_base, rma, k_one, k_mul);
            d_push_r39<Q_MODE, EVAL_MODE, WQ_PIN>(keepa, n0, k0, rma, lane, w_head, w_cnt, local_eval, wq_base, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
            const bool keepb = d_chacha8_r39<CW_OPT, SBASE_IMAD, SUB_IMAD>(k1, N, s_ap1, s_base, rmb, k_one, k_mul);
            d_push_r39<Q_MODE, EVAL_MODE, WQ_PIN>(keepb, n1, k1, rmb, lane, w_head, w_cnt, local_eval, wq_base, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
        }
    } else {
        for (int it = 0; it < ITERS; ++it) {
            const uint32_t n0 = start_nonce + tid_global + (uint32_t)it * stride;
            uint32_t k0[8];
            if constexpr (HDR_FOLD) d_b3_header_key_fma_v5(n0, k0, k_one);
            else d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one);
            uint32_t rma = 0u;
            const bool keepa = d_chacha8_r39<CW_OPT, SBASE_IMAD, SUB_IMAD>(k0, N, s_ap1, s_base, rma, k_one, k_mul);
            d_push_r39<Q_MODE, EVAL_MODE, WQ_PIN>(keepa, n0, k0, rma, lane, w_head, w_cnt, local_eval, wq_base, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
        }
    }
    if (lane < w_cnt) {
        const int tail_slot = (Q_MODE >= 1) ? lane : ((w_head + lane) & 63);
        d_eval_slot_r39<Q_MODE, EVAL_MODE, WQ_PIN>(tail_slot, wq_base, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_eval += __shfl_xor_sync(0xFFFFFFFFu, local_eval, off);
    if (lane == 0 && local_eval) atomicAdd(d_eval_cnt, local_eval);
}


// Round 40: WEVAL_UNIF (w_eval += n_add), DEFER_RM (S-M + byte_perm inside if(keep)),
// CW_OPT=9 (SUM4_2TREE), NONCE_INC (running n0 += stride).
template <int CW_OPT, bool SBASE_IMAD, bool SUB_IMAD, bool DEFER_RM>
__device__ __forceinline__ bool d_chacha8_r40(
    const uint32_t k[8], uint32_t N, const uint16_t *__restrict__ s_ap1, uint32_t s_base,
    uint32_t &out_a, uint32_t &out_b, uint32_t one, uint32_t k_mul)
{
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=0u, x13=0u, x14=0u, x15=0u;

    #define CQR4_40Z(a0,b0,c0,d0, a1,b1,c1,d1, a2,b2,c2,d2, a3,b3,c3,d3) \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotr16(a0);       d1=d_rotr16(a1);       d2=d_rotr16(a2);       d3=d_rotr16(a3);       \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl12(b0^c0);    b1=d_rotl12(b1^c1);    b2=d_rotl12(b2^c2);    b3=d_rotl12(b3^c3);    \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotl8(d0^a0);     d1=d_rotl8(d1^a1);     d2=d_rotl8(d2^a2);     d3=d_rotl8(d3^a3);     \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl7(b0^c0);     b1=d_rotl7(b1^c1);     b2=d_rotl7(b2^c2);     b3=d_rotl7(b3^c3);
    #define CQR4_40(a0,b0,c0,d0, a1,b1,c1,d1, a2,b2,c2,d2, a3,b3,c3,d3) \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotr16(d0^a0);    d1=d_rotr16(d1^a1);    d2=d_rotr16(d2^a2);    d3=d_rotr16(d3^a3);    \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl12(b0^c0);    b1=d_rotl12(b1^c1);    b2=d_rotl12(b2^c2);    b3=d_rotl12(b3^c3);    \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotl8(d0^a0);     d1=d_rotl8(d1^a1);     d2=d_rotl8(d2^a2);     d3=d_rotl8(d3^a3);     \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl7(b0^c0);     b1=d_rotl7(b1^c1);     b2=d_rotl7(b2^c2);     b3=d_rotl7(b3^c3);
    CQR4_40Z(x0,x4,x8,x12, x1,x5,x9,x13, x2,x6,x10,x14, x3,x7,x11,x15);
    CQR4_40 (x0,x5,x10,x15, x1,x6,x11,x12, x2,x7,x8,x13, x3,x4,x9,x14);
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        CQR4_40(x0,x4,x8,x12, x1,x5,x9,x13, x2,x6,x10,x14, x3,x7,x11,x15);
        CQR4_40(x0,x5,x10,x15, x1,x6,x11,x12, x2,x7,x8,x13, x3,x4,x9,x14);
    }
    #undef CQR4_40Z
    #undef CQR4_40

    auto ld = [&](uint32_t u) -> uint32_t {
        const uint32_t idx = __umulhi(u, N);
        if constexpr (SBASE_IMAD) {
            uint32_t off, val;
            asm("mad.lo.u32 %0, %1, 2, %2;" : "=r"(off) : "r"(idx), "r"(s_base));
            asm("ld.shared.u16 %0, [%1];" : "=r"(val) : "r"(off));
            return val;
        } else {
            return (uint32_t)s_ap1[idx];
        }
    };

    uint32_t S = 0u, M = 0u;
    if constexpr (CW_OPT == 10) {
        uint32_t s0 = ld(x12), m0 = s0;
        uint32_t s1 = ld(x13), m1 = s1;
        uint32_t s2 = ld(x14), m2 = s2;
        uint32_t s3 = ld(x15), m3 = s3;
        auto acc4 = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) {
            const uint32_t a0=ld(u0), a1=ld(u1), a2=ld(u2), a3=ld(u3);
            s0 = add_fma(s0, a0, one); s1 = add_fma(s1, a1, one);
            s2 = add_fma(s2, a2, one); s3 = add_fma(s3, a3, one);
            m0 = d_max_u32_r36(m0, a0); m1 = d_max_u32_r36(m1, a1);
            m2 = d_max_u32_r36(m2, a2); m3 = d_max_u32_r36(m3, a3);
        };
        acc4(add_fma(x0,0x61707865u,one), add_fma(x1,0x3320646eu,one), add_fma(x2,0x79622d32u,one), add_fma(x3,0x6b206574u,one));
        acc4(add_fma(x4,k[0],one),        add_fma(x5,k[1],one),        add_fma(x6,k[2],one),        add_fma(x7,k[3],one));
        acc4(add_fma(x8,k[4],one),        add_fma(x9,k[5],one),        add_fma(x10,k[6],one),       add_fma(x11,k[7],one));
        S = add_fma(add_fma(s0, s1, one), add_fma(s2, s3, one), one);
        M = d_max_u32_r36(d_max_u32_r36(m0, m1), d_max_u32_r36(m2, m3));
    } else if constexpr (CW_OPT == 9) {
        uint32_t v12 = ld(x12), m0 = v12;
        uint32_t v13 = ld(x13), m1 = v13;
        uint32_t v14 = ld(x14), m2 = v14;
        uint32_t v15 = ld(x15), m3 = v15;
        const uint32_t a0 = ld(add_fma(x0, 0x61707865u, one)), a1 = ld(add_fma(x1, 0x3320646eu, one));
        const uint32_t a2 = ld(add_fma(x2, 0x79622d32u, one)), a3 = ld(add_fma(x3, 0x6b206574u, one));
        uint32_t sA = v12 + v13 + a0;
        uint32_t sB = v14 + v15 + a1;
        m0 = d_max_u32_r36(m0, a0); m1 = d_max_u32_r36(m1, a1);
        m2 = d_max_u32_r36(m2, a2); m3 = d_max_u32_r36(m3, a3);

        const uint32_t b0 = ld(add_fma(x4, k[0], one)), b1 = ld(add_fma(x5, k[1], one));
        const uint32_t b2 = ld(add_fma(x6, k[2], one)), b3 = ld(add_fma(x7, k[3], one));
        sA = sA + a2 + a3;
        sB = sB + b0 + b1;
        m0 = d_max_u32_r36(m0, b0); m1 = d_max_u32_r36(m1, b1);
        m2 = d_max_u32_r36(m2, b2); m3 = d_max_u32_r36(m3, b3);

        const uint32_t c0 = ld(add_fma(x8, k[4], one)), c1 = ld(add_fma(x9, k[5], one));
        const uint32_t c2 = ld(add_fma(x10, k[6], one)), c3 = ld(add_fma(x11, k[7], one));
        sA = sA + b2 + b3;
        sB = sB + c0 + c1;
        m0 = d_max_u32_r36(m0, c0); m1 = d_max_u32_r36(m1, c1);
        m2 = d_max_u32_r36(m2, c2); m3 = d_max_u32_r36(m3, c3);

        sA = sA + c2 + c3;
        asm("" : "+r"(sA), "+r"(sB));
        S = sA + sB;
        M = d_max_u32_r36(d_max_u32_r36(m0, m1), d_max_u32_r36(m2, m3));
    } else if constexpr (CW_OPT == 6 || CW_OPT == 8) {
        uint32_t s0=ld(x12), m0=s0, s1=ld(x13), m1=s1, s2=ld(x14), m2=s2, s3=ld(x15), m3=s3;
        auto acc4 = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) {
            const uint32_t a0=ld(u0), a1=ld(u1), a2=ld(u2), a3=ld(u3);
            if constexpr (CW_OPT == 8) {
                s0 = add_fma(s0, a0, one); s1 = add_fma(s1, a1, one);
                s2 = add_fma(s2, a2, one); s3 = add_fma(s3, a3, one);
            } else {
                s0 += a0; s1 += a1; s2 += a2; s3 += a3;
            }
            m0 = d_max_u32_r36(m0, a0); m1 = d_max_u32_r36(m1, a1);
            m2 = d_max_u32_r36(m2, a2); m3 = d_max_u32_r36(m3, a3);
        };
        acc4(add_fma(x0,0x61707865u,one), add_fma(x1,0x3320646eu,one), add_fma(x2,0x79622d32u,one), add_fma(x3,0x6b206574u,one));
        acc4(add_fma(x4,k[0],one),        add_fma(x5,k[1],one),        add_fma(x6,k[2],one),        add_fma(x7,k[3],one));
        acc4(add_fma(x8,k[4],one),        add_fma(x9,k[5],one),        add_fma(x10,k[6],one),       add_fma(x11,k[7],one));
        if constexpr (CW_OPT == 8) {
            S = add_fma(add_fma(s0, s1, one), add_fma(s2, s3, one), one);
        } else {
            S = (s0 + s1 + s2) + s3;
        }
        M = d_max_u32_r36(d_max_u32_r36(m0, m1), d_max_u32_r36(m2, m3));
    } else {
        uint32_t v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15;
        if constexpr (CW_OPT == 2) {
            v12 = ld(x12); v13 = ld(x13); v14 = ld(x14); v15 = ld(x15);
            const uint32_t w0  = add_fma(x0, 0x61707865u, one), w1  = add_fma(x1, 0x3320646eu, one);
            const uint32_t w2  = add_fma(x2, 0x79622d32u, one), w3  = add_fma(x3, 0x6b206574u, one);
            const uint32_t w4  = add_fma(x4,  k[0], one),       w5  = add_fma(x5,  k[1], one);
            const uint32_t w6  = add_fma(x6,  k[2], one),       w7  = add_fma(x7,  k[3], one);
            const uint32_t w8  = add_fma(x8,  k[4], one),       w9  = add_fma(x9,  k[5], one);
            const uint32_t w10 = add_fma(x10, k[6], one),       w11 = add_fma(x11, k[7], one);
            v0=ld(w0); v1=ld(w1); v2=ld(w2); v3=ld(w3); v4=ld(w4); v5=ld(w5);
            v6=ld(w6); v7=ld(w7); v8=ld(w8); v9=ld(w9); v10=ld(w10); v11=ld(w11);
        } else {
            v0=ld(add_fma(x0,0x61707865u,one)); v1=ld(add_fma(x1,0x3320646eu,one));
            v2=ld(add_fma(x2,0x79622d32u,one)); v3=ld(add_fma(x3,0x6b206574u,one));
            v4=ld(add_fma(x4,k[0],one)); v5=ld(add_fma(x5,k[1],one)); v6=ld(add_fma(x6,k[2],one)); v7=ld(add_fma(x7,k[3],one));
            v8=ld(add_fma(x8,k[4],one)); v9=ld(add_fma(x9,k[5],one)); v10=ld(add_fma(x10,k[6],one)); v11=ld(add_fma(x11,k[7],one));
            v12=ld(x12); v13=ld(x13); v14=ld(x14); v15=ld(x15);
        }
        const uint32_t s0=add_fma(v0,v1,one), s1=add_fma(v2,v3,one), s2=add_fma(v4,v5,one), s3=add_fma(v6,v7,one);
        const uint32_t s4=add_fma(v8,v9,one), s5=add_fma(v10,v11,one), s6=add_fma(v12,v13,one), s7=add_fma(v14,v15,one);
        S = add_fma(add_fma(add_fma(s0,s1,one), add_fma(s2,s3,one), one), add_fma(add_fma(s4,s5,one), add_fma(s6,s7,one), one), one);
        const uint32_t m0=d_max_u32_r36(v0,v1), m1=d_max_u32_r36(v2,v3), m2=d_max_u32_r36(v4,v5), m3=d_max_u32_r36(v6,v7);
        const uint32_t m4=d_max_u32_r36(v8,v9), m5=d_max_u32_r36(v10,v11), m6=d_max_u32_r36(v12,v13), m7=d_max_u32_r36(v14,v15);
        M = d_max_u32_r36(d_max_u32_r36(d_max_u32_r36(m0,m1), d_max_u32_r36(m2,m3)), d_max_u32_r36(d_max_u32_r36(m4,m5), d_max_u32_r36(m6,m7)));
    }

    if constexpr (DEFER_RM) {
        out_a = S;
        out_b = M;
    } else {
        uint32_t s_minus_m;
        if constexpr (SUB_IMAD) {
            asm("mad.lo.u32 %0, %1, 0xffffffff, %2;" : "=r"(s_minus_m) : "r"(M), "r"(S));
        } else {
            s_minus_m = S - M;
        }
        out_a = __byte_perm(M, s_minus_m, 0x5410u);
        out_b = 0u;
    }
    return S < 0x6000u;
}

template <int Q_MODE, int EVAL_MODE, bool WQ_PIN, bool WEVAL_UNIF, bool DEFER_RM>
__device__ __forceinline__ void d_push_r40(
    bool keep, uint32_t nonce, const uint32_t key[8], uint32_t in_a, uint32_t in_b,
    int lane, int &w_head, int &w_cnt, uint32_t &eval_acc,
    uint32_t wq_base, uint4 *wq_k0, uint4 *wq_k1, uint2 *wq_nm,
    uint32_t M, const uint32_t *__restrict__ d_dig,
    uint32_t *__restrict__ d_hits, uint32_t max_hits, uint32_t k_one)
{
    constexpr int QSL = (Q_MODE >= 1) ? 32 : 64;
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
    if constexpr (Q_MODE == 2) {
        if (mask) {
            uint32_t lt_m;
            asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
            const int n_add = __popc(mask);
            if constexpr (WEVAL_UNIF) eval_acc += (uint32_t)n_add;
            const int slot = w_cnt + __popc(mask & lt_m);
            uint32_t rm_val = in_a;
            if (keep) {
                if constexpr (!WEVAL_UNIF) eval_acc++;
                if constexpr (DEFER_RM) rm_val = __byte_perm(in_b, in_a - in_b, 0x5410u);
                if (slot < 32) {
                    if constexpr (WQ_PIN) {
                        d_wq_store_pin<32>(wq_base, slot, key, nonce, rm_val);
                    } else {
                        wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                        wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                        wq_nm[slot] = make_uint2(nonce, rm_val);
                    }
                }
            }
            w_cnt += n_add;
            if (w_cnt >= 32) {
                __syncwarp();
                d_eval_slot_r39<Q_MODE, EVAL_MODE, WQ_PIN>(lane, wq_base, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
                w_cnt -= 32;
                __syncwarp();
                if (keep && slot >= 32) {
                    const int s2 = slot - 32;
                    if constexpr (WQ_PIN) {
                        d_wq_store_pin<32>(wq_base, s2, key, nonce, rm_val);
                    } else {
                        wq_k0[s2] = make_uint4(key[0], key[1], key[2], key[3]);
                        wq_k1[s2] = make_uint4(key[4], key[5], key[6], key[7]);
                        wq_nm[s2] = make_uint2(nonce, rm_val);
                    }
                }
                __syncwarp();
            }
        }
    } else {
        if (mask) {
            uint32_t lt_m;
            asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
            const int n_add = __popc(mask);
            if constexpr (WEVAL_UNIF) eval_acc += (uint32_t)n_add;
            const int pos = w_head + w_cnt + __popc(mask & lt_m);
            if (keep) {
                if constexpr (!WEVAL_UNIF) eval_acc++;
                const int slot = pos & 63;
                const uint32_t rm_val = DEFER_RM ? __byte_perm(in_b, in_a - in_b, 0x5410u) : in_a;
                if constexpr (WQ_PIN) {
                    d_wq_store_pin<QSL>(wq_base, slot, key, nonce, rm_val);
                } else {
                    wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                    wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                    wq_nm[slot] = make_uint2(nonce, rm_val);
                }
            }
            w_cnt += n_add;
            __syncwarp();
            if (w_cnt >= 32) {
                d_eval_slot_r39<Q_MODE, EVAL_MODE, WQ_PIN>((w_head + lane) & 63, wq_base, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
                w_head = (w_head + 32) & 63;
                w_cnt -= 32;
                __syncwarp();
            }
        }
    }
}

template <int TPB, int ITERS, int MIN_BLKS, bool HDR_FOLD, int MODE_ILP, int Q_MODE, int TBL_U4, int CW_OPT, int EVAL_MODE, bool SBASE_IMAD, bool SUB_IMAD, bool WQ_PIN, bool WEVAL_UNIF, bool DEFER_RM, bool NONCE_INC>
__global__ void __launch_bounds__(TPB, MIN_BLKS) k_mine_tess_r40(
    uint32_t N, uint32_t M, uint32_t start_nonce,
    const uint16_t *__restrict__ d_aid_p1,
    const uint32_t *__restrict__ d_dig,
    uint32_t *__restrict__ d_eval_cnt,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits, uint32_t k_one, uint32_t k_mul)
{
    extern __shared__ uint4 s_mem16[];
    uint16_t *s_ap1  = reinterpret_cast<uint16_t*>(s_mem16);
    uint4    *s_wq16 = s_mem16 + TBL_U4;
    #pragma unroll 1
    for (uint32_t i = threadIdx.x; i < N; i += TPB) {
        const uint16_t v = d_aid_p1[i];
        s_ap1[i] = v ? (uint16_t)(v | 0x2000u) : (uint16_t)0u;
    }
    __syncthreads();

    uint32_t s_base = 0u;
    if constexpr (SBASE_IMAD) {
        s_base = (uint32_t)__cvta_generic_to_shared(s_ap1);
        asm("" : "+r"(s_base));
    }

    const uint32_t tid_global = blockIdx.x * TPB + threadIdx.x;
    const uint32_t stride = gridDim.x * TPB;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    constexpr int WQ_U4 = (Q_MODE >= 1) ? 80 : 160;
    constexpr int QSL   = (Q_MODE >= 1) ? 32 : 64;
    uint4 *wq_k0 = s_wq16 + warp * WQ_U4;
    uint4 *wq_k1 = wq_k0 + QSL;
    uint2 *wq_nm = reinterpret_cast<uint2*>(wq_k0 + 2 * QSL);
    uint32_t wq_base = 0u;
    if constexpr (WQ_PIN) {
        wq_base = (uint32_t)__cvta_generic_to_shared(wq_k0);
        asm("" : "+r"(wq_base));
    }

    int w_head = 0, w_cnt = 0;
    uint32_t eval_acc = 0u;

    if constexpr (MODE_ILP == 1) {
        uint32_t n_run = start_nonce + tid_global;
        for (int it = 0; it < ITERS; it += 2) {
            const uint32_t n0 = NONCE_INC ? n_run : (start_nonce + tid_global + (uint32_t)it * stride);
            const uint32_t n1 = n0 + stride;
            if constexpr (NONCE_INC) n_run = n1 + stride;
            uint32_t k0[8], k1[8];
            if constexpr (HDR_FOLD) { d_b3_header_key_fma_v5(n0, k0, k_one); d_b3_header_key_fma_v5(n1, k1, k_one); }
            else { d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one); d_b3_header_key_fma_v4(c_pre_v4, n1, k1, k_one); }
            uint32_t a0 = 0u, b0 = 0u, a1 = 0u, b1 = 0u;
            const bool keepa = d_chacha8_r40<CW_OPT, SBASE_IMAD, SUB_IMAD, DEFER_RM>(k0, N, s_ap1, s_base, a0, b0, k_one, k_mul);
            d_push_r40<Q_MODE, EVAL_MODE, WQ_PIN, WEVAL_UNIF, DEFER_RM>(keepa, n0, k0, a0, b0, lane, w_head, w_cnt, eval_acc, wq_base, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
            const bool keepb = d_chacha8_r40<CW_OPT, SBASE_IMAD, SUB_IMAD, DEFER_RM>(k1, N, s_ap1, s_base, a1, b1, k_one, k_mul);
            d_push_r40<Q_MODE, EVAL_MODE, WQ_PIN, WEVAL_UNIF, DEFER_RM>(keepb, n1, k1, a1, b1, lane, w_head, w_cnt, eval_acc, wq_base, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
        }
    } else {
        uint32_t n_run = start_nonce + tid_global;
        for (int it = 0; it < ITERS; ++it) {
            const uint32_t n0 = NONCE_INC ? n_run : (start_nonce + tid_global + (uint32_t)it * stride);
            if constexpr (NONCE_INC) n_run += stride;
            uint32_t k0[8];
            if constexpr (HDR_FOLD) d_b3_header_key_fma_v5(n0, k0, k_one);
            else d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one);
            uint32_t a0 = 0u, b0 = 0u;
            const bool keepa = d_chacha8_r40<CW_OPT, SBASE_IMAD, SUB_IMAD, DEFER_RM>(k0, N, s_ap1, s_base, a0, b0, k_one, k_mul);
            d_push_r40<Q_MODE, EVAL_MODE, WQ_PIN, WEVAL_UNIF, DEFER_RM>(keepa, n0, k0, a0, b0, lane, w_head, w_cnt, eval_acc, wq_base, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
        }
    }
    if (lane < w_cnt) {
        const int tail_slot = (Q_MODE >= 1) ? lane : ((w_head + lane) & 63);
        d_eval_slot_r39<Q_MODE, EVAL_MODE, WQ_PIN>(tail_slot, wq_base, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
    }
    if constexpr (!WEVAL_UNIF) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) eval_acc += __shfl_xor_sync(0xFFFFFFFFu, eval_acc, off);
    }
    if (lane == 0 && eval_acc) atomicAdd(d_eval_cnt, eval_acc);
}


// Round 44: Q32_NO_TAIL_SYNC + TKT_R6_TRIM in k_mine_tess_r44
template <bool TKT_R6_TRIM>
__device__ __forceinline__ bool d_b3_ticket_le_fast_r44(const uint32_t blk[16], uint32_t one) {
    uint32_t m0=blk[0],  m1=blk[1],  m2=blk[2],  m3=blk[3],
             m4=blk[4],  m5=blk[5],  m6=blk[6],  m7=blk[7],
             m8=blk[8],  m9=blk[9],  m10=blk[10],m11=blk[11],
             m12=blk[12],m13=blk[13],m14=blk[14],m15=blk[15];
    uint32_t v0=0x6A09E667u, v1=0xBB67AE85u, v2=0x3C6EF372u, v3=0xA54FF53Au,
             v4=0x510E527Fu, v5=0x9B05688Cu, v6=0x1F83D9ABu, v7=0x5BE0CD19u,
             v8=0x6A09E667u, v9=0xBB67AE85u, v10=0x3C6EF372u, v11=0xA54FF53Au,
             v12=0u, v13=0u, v14=64u, v15=11u;

    v0 = add_fma(0xBB1838E6u, m0, one); v12 = d_rotr16(v0);
    v8 = add_fma(v8, v12, one);         v4  = d_rotr12(v4 ^ v8);
    v0 = add_fma(add_fma(v0, v4, one), m1, one); v12 = d_rotr8(v12 ^ v0);
    v8 = add_fma(v8, v12, one);         v4  = d_rotr7(v4 ^ v8);

    v1 = add_fma(0x566D1711u, m2, one); v13 = d_rotr16(v1);
    v9 = add_fma(v9, v13, one);         v5  = d_rotr12(v5 ^ v9);
    v1 = add_fma(add_fma(v1, v5, one), m3, one); v13 = d_rotr8(v13 ^ v1);
    v9 = add_fma(v9, v13, one);         v5  = d_rotr7(v5 ^ v9);

    v2 = add_fma(0x5BF2CD1Du, m4, one); v14 = d_rotr16(64u ^ v2);
    v10 = add_fma(v10, v14, one);       v6  = d_rotr12(v6 ^ v10);
    v2 = add_fma(add_fma(v2, v6, one), m5, one); v14 = d_rotr8(v14 ^ v2);
    v10 = add_fma(v10, v14, one);       v6  = d_rotr7(v6 ^ v10);

    v3 = add_fma(0x0130C253u, m6, one); v15 = d_rotr16(11u ^ v3);
    v11 = add_fma(v11, v15, one);       v7  = d_rotr12(v7 ^ v11);
    v3 = add_fma(add_fma(v3, v7, one), m7, one); v15 = d_rotr8(v15 ^ v3);
    v11 = add_fma(v11, v15, one);       v7  = d_rotr7(v7 ^ v11);

    d_g3_fma(v0,v5,v10,v15, m8, m9, one, false, 1u);
    d_g3_fma(v1,v6,v11,v12, m10,m11,one, false, 1u);
    d_g3_fma(v2,v7,v8,v13,  m12,m13,one, false, 1u);
    d_g3_fma(v3,v4,v9,v14,  m14,m15,one, false, 1u);

    #define B3R_R44(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15) \
        d_g3_fma(v0,v4,v8,v12,  a0, a1, one, false, 1u); d_g3_fma(v1,v5,v9,v13,  a2, a3, one, false, 1u); \
        d_g3_fma(v2,v6,v10,v14, a4, a5, one, false, 1u); d_g3_fma(v3,v7,v11,v15, a6, a7, one, false, 1u); \
        d_g3_fma(v0,v5,v10,v15, a8, a9, one, false, 1u); d_g3_fma(v1,v6,v11,v12, a10,a11,one, false, 1u); \
        d_g3_fma(v2,v7,v8,v13,  a12,a13,one, false, 1u); d_g3_fma(v3,v4,v9,v14,  a14,a15,one, false, 1u);
    B3R_R44(m2,m6,m3,m10,m7,m0,m4,m13,m1,m11,m12,m5,m9,m14,m15,m8);
    B3R_R44(m3,m4,m10,m12,m13,m2,m7,m14,m6,m5,m9,m0,m11,m15,m8,m1);
    B3R_R44(m10,m7,m12,m9,m14,m3,m13,m15,m4,m0,m11,m2,m5,m8,m1,m6);
    B3R_R44(m12,m13,m9,m11,m15,m10,m14,m8,m7,m2,m5,m3,m0,m1,m6,m4);
    B3R_R44(m9,m14,m11,m5,m8,m12,m15,m1,m13,m3,m0,m10,m2,m6,m4,m7);
    #undef B3R_R44

    if constexpr (TKT_R6_TRIM) {
        v0 = add_fma(add_fma(v0, v4, one), m11, one); v12 = d_rotr16(v12 ^ v0);
        v8 = add_fma(v8, v12, one);                   v4  = d_rotr12(v4 ^ v8);
        v0 = add_fma(add_fma(v0, v4, one), m15, one); v12 = d_rotr8(v12 ^ v0);
        v8 = add_fma(v8, v12, one);                   v4 ^= v8;

        d_g3_fma(v1,v5,v9,v13, m5,m0,one,false,1u);

        v2  = add_fma(add_fma(v2, v6, one), m1, one); v14 = d_rotr16(v14 ^ v2);
        v10 = add_fma(v10, v14, one);                 v6  = d_rotr12(v6 ^ v10);
        v2  = add_fma(add_fma(v2, v6, one), m9, one); v14 = d_rotr8(v14 ^ v2);
        v10 = add_fma(v10, v14, one);                 v6 ^= v10;

        d_g3_fma(v3,v7,v11,v15, m8,m6,one,false,1u);
    } else {
        d_g3_fma(v0,v4,v8,v12, m11,m15,one,false,1u); d_g3_fma(v1,v5,v9,v13, m5,m0,one,false,1u);
        d_g3_fma(v2,v6,v10,v14,m1,m9,one,false,1u);   d_g3_fma(v3,v7,v11,v15,m8,m6,one,false,1u);
    }

    v0  = add_fma(add_fma(v0, v5, one), m14, one); v15 = d_rotr16(v15 ^ v0);
    v10 = add_fma(v10, v15, one);                  v5  = d_rotr12(v5 ^ v10);
    v0  = add_fma(add_fma(v0, v5, one), m10, one); v15 = d_rotr8(v15 ^ v0);
    d_g3_fma(v2,v7,v8,v13, m3, m4, one, false, 1u);
    const uint32_t t7 = v7 ^ v15;
    if (t7 > c_bound[7]) return false;
    if (t7 < c_bound[7]) return true;
    v10 = add_fma(v10, v15, one); v5 = d_rotr7(v5 ^ v10);
    if constexpr (TKT_R6_TRIM) { v6 = d_rotr7(v6); }
    d_g3_fma(v1,v6,v11,v12, m2,m12,one,false,1u);
    if constexpr (TKT_R6_TRIM) { v4 = d_rotr7(v4); }
    d_g3_fma(v3,v4,v9,v14, m7,m13,one,false,1u);
    uint32_t tkt[8]={v0^v8,v1^v9,v2^v10,v3^v11,v4^v12,v5^v13,v6^v14,t7};
    #pragma unroll
    for (int w = 6; w >= 0; --w) { if (tkt[w] != c_bound[w]) return tkt[w] < c_bound[w]; }
    return true;
}

template <int Q_MODE, int EVAL_MODE, bool WQ_PIN, bool TKT_R6_TRIM>
__device__ __forceinline__ void d_eval_slot_r44(
    int slot,
    uint32_t wq_base,
    const uint4 *__restrict__ wq_k0,
    const uint4 *__restrict__ wq_k1,
    const uint2 *__restrict__ wq_nm,
    uint32_t M,
    const uint32_t *__restrict__ d_dig,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits,
    uint32_t k_one)
{
    uint32_t blk[16];
    uint4 q0, q1;
    uint2 nm;
    if constexpr (WQ_PIN) {
        constexpr int QSL = (Q_MODE >= 1) ? 32 : 64;
        d_wq_load_pin<QSL>(wq_base, slot, q0, q1, nm);
    } else {
        q0 = wq_k0[slot]; q1 = wq_k1[slot]; nm = wq_nm[slot];
    }
    blk[8]=q0.x; blk[9]=q0.y; blk[10]=q0.z; blk[11]=q0.w;
    blk[12]=q1.x; blk[13]=q1.y; blk[14]=q1.z; blk[15]=q1.w;
    const uint32_t rm = nm.y;
    const uint32_t *d_single = d_dig + 8u;
    const uint32_t *d_pair   = d_dig + (size_t)(1u + MAX_M_TESS) * 8u;
    if constexpr (EVAL_MODE == 1) {
        const uint32_t s0 = (rm >> 16) - 0x2001u;
        const uint32_t s1 = (rm & 0xFFFFu) - 0x2001u;
        const uint32_t idx2 = (1u + MAX_M_TESS) + (((s0 * (2u * M - 1u - s0)) >> 1) + s1);
        const uint32_t idx1 = (rm != 0u) ? (rm - 0x2000u) : 0u;
        const uint32_t idx  = (rm > 0xFFFFu) ? idx2 : idx1;
        const uint4 *p4 = reinterpret_cast<const uint4*>(d_dig + (size_t)idx * 8u);
        uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
        blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
    } else if constexpr (EVAL_MODE == 2) {
        if (rm != 0u) {
            const uint32_t s0 = (rm >> 16) - 0x2001u;
            const uint32_t s1 = (rm & 0xFFFFu) - 0x2001u;
            const uint32_t off2 = MAX_M_TESS + (((s0 * (2u * M - 1u - s0)) >> 1) + s1);
            const uint32_t off1 = rm - 0x2001u;
            const uint32_t off  = (rm > 0xFFFFu) ? off2 : off1;
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)off * 8u);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else {
            #pragma unroll
            for (int w = 0; w < 8; ++w) blk[w] = c_D0[w];
        }
    } else {
        if (rm > 0xFFFFu) {
            const uint32_t s0 = (rm >> 16) - 0x2001u;
            const uint32_t s1 = (rm & 0xFFFFu) - 0x2001u;
            const uint64_t pidx = neb_pair_idx32(s0, s1, M);
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_pair + pidx * 8ull);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else if (rm != 0u) {
            const uint32_t s0 = rm - 0x2001u;
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)s0 * 8u);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else {
            #pragma unroll
            for (int w = 0; w < 8; ++w) blk[w] = c_D0[w];
        }
    }
    if (d_b3_ticket_le_fast_r44<TKT_R6_TRIM>(blk, k_one)) neb_record_hit(nm.x, d_hits, max_hits);
}

template <int Q_MODE, int EVAL_MODE, bool WQ_PIN, bool WEVAL_UNIF, bool DEFER_RM, bool TKT_R6_TRIM, bool Q32_NO_TAIL_SYNC>
__device__ __forceinline__ void d_push_r44(
    bool keep, uint32_t nonce, const uint32_t key[8], uint32_t in_a, uint32_t in_b,
    int lane, int &w_head, int &w_cnt, uint32_t &eval_acc,
    uint32_t wq_base, uint4 *wq_k0, uint4 *wq_k1, uint2 *wq_nm,
    uint32_t M, const uint32_t *__restrict__ d_dig,
    uint32_t *__restrict__ d_hits, uint32_t max_hits, uint32_t k_one)
{
    constexpr int QSL = (Q_MODE >= 1) ? 32 : 64;
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
    if constexpr (Q_MODE == 2) {
        if (mask) {
            uint32_t lt_m;
            asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
            const int n_add = __popc(mask);
            if constexpr (WEVAL_UNIF) eval_acc += (uint32_t)n_add;
            const int slot = w_cnt + __popc(mask & lt_m);
            uint32_t rm_val = in_a;
            if (keep) {
                if constexpr (!WEVAL_UNIF) eval_acc++;
                if constexpr (DEFER_RM) rm_val = __byte_perm(in_b, in_a - in_b, 0x5410u);
                if (slot < 32) {
                    if constexpr (WQ_PIN) {
                        d_wq_store_pin<32>(wq_base, slot, key, nonce, rm_val);
                    } else {
                        wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                        wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                        wq_nm[slot] = make_uint2(nonce, rm_val);
                    }
                }
            }
            w_cnt += n_add;
            if (w_cnt >= 32) {
                __syncwarp();
                d_eval_slot_r44<Q_MODE, EVAL_MODE, WQ_PIN, TKT_R6_TRIM>(lane, wq_base, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
                w_cnt -= 32;
                __syncwarp();
                if (keep && slot >= 32) {
                    const int s2 = slot - 32;
                    if constexpr (WQ_PIN) {
                        d_wq_store_pin<32>(wq_base, s2, key, nonce, rm_val);
                    } else {
                        wq_k0[s2] = make_uint4(key[0], key[1], key[2], key[3]);
                        wq_k1[s2] = make_uint4(key[4], key[5], key[6], key[7]);
                        wq_nm[s2] = make_uint2(nonce, rm_val);
                    }
                }
                if constexpr (!Q32_NO_TAIL_SYNC) {
                    __syncwarp();
                }
            }
        }
    } else {
        if (mask) {
            uint32_t lt_m;
            asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
            const int n_add = __popc(mask);
            if constexpr (WEVAL_UNIF) eval_acc += (uint32_t)n_add;
            const int pos = w_head + w_cnt + __popc(mask & lt_m);
            if (keep) {
                if constexpr (!WEVAL_UNIF) eval_acc++;
                const int slot = pos & 63;
                const uint32_t rm_val = DEFER_RM ? __byte_perm(in_b, in_a - in_b, 0x5410u) : in_a;
                if constexpr (WQ_PIN) {
                    d_wq_store_pin<QSL>(wq_base, slot, key, nonce, rm_val);
                } else {
                    wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                    wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                    wq_nm[slot] = make_uint2(nonce, rm_val);
                }
            }
            w_cnt += n_add;
            __syncwarp();
            if (w_cnt >= 32) {
                d_eval_slot_r44<Q_MODE, EVAL_MODE, WQ_PIN, TKT_R6_TRIM>((w_head + lane) & 63, wq_base, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
                w_head = (w_head + 32) & 63;
                w_cnt -= 32;
                __syncwarp();
            }
        }
    }
}

template <int TPB, int ITERS, int MIN_BLKS, bool HDR_FOLD, int MODE_ILP, int Q_MODE, int TBL_U4, int CW_OPT, int EVAL_MODE, bool SBASE_IMAD, bool SUB_IMAD, bool WQ_PIN, bool WEVAL_UNIF, bool DEFER_RM, bool NONCE_INC, bool TKT_R6_TRIM, bool Q32_NO_TAIL_SYNC>
__global__ void __launch_bounds__(TPB, MIN_BLKS) k_mine_tess_r44(
    uint32_t N, uint32_t M, uint32_t start_nonce,
    const uint16_t *__restrict__ d_aid_p1,
    const uint32_t *__restrict__ d_dig,
    uint32_t *__restrict__ d_eval_cnt,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits, uint32_t k_one, uint32_t k_mul)
{
    extern __shared__ uint4 s_mem16[];
    uint16_t *s_ap1  = reinterpret_cast<uint16_t*>(s_mem16);
    uint4    *s_wq16 = s_mem16 + TBL_U4;
    #pragma unroll 1
    for (uint32_t i = threadIdx.x; i < N; i += TPB) {
        const uint16_t v = d_aid_p1[i];
        s_ap1[i] = v ? (uint16_t)(v | 0x2000u) : (uint16_t)0u;
    }
    __syncthreads();

    uint32_t s_base = 0u;
    if constexpr (SBASE_IMAD) {
        s_base = (uint32_t)__cvta_generic_to_shared(s_ap1);
        asm("" : "+r"(s_base));
    }

    const uint32_t tid_global = blockIdx.x * TPB + threadIdx.x;
    const uint32_t stride = gridDim.x * TPB;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    constexpr int WQ_U4 = (Q_MODE >= 1) ? 80 : 160;
    constexpr int QSL   = (Q_MODE >= 1) ? 32 : 64;
    uint4 *wq_k0 = s_wq16 + warp * WQ_U4;
    uint4 *wq_k1 = wq_k0 + QSL;
    uint2 *wq_nm = reinterpret_cast<uint2*>(wq_k0 + 2 * QSL);
    uint32_t wq_base = 0u;
    if constexpr (WQ_PIN) {
        wq_base = (uint32_t)__cvta_generic_to_shared(wq_k0);
        asm("" : "+r"(wq_base));
    }

    int w_head = 0, w_cnt = 0;
    uint32_t eval_acc = 0u;

    if constexpr (MODE_ILP == 1) {
        uint32_t n_run = start_nonce + tid_global;
        for (int it = 0; it < ITERS; it += 2) {
            const uint32_t n0 = NONCE_INC ? n_run : (start_nonce + tid_global + (uint32_t)it * stride);
            const uint32_t n1 = n0 + stride;
            if constexpr (NONCE_INC) n_run = n1 + stride;
            uint32_t k0[8], k1[8];
            if constexpr (HDR_FOLD) { d_b3_header_key_fma_v5(n0, k0, k_one); d_b3_header_key_fma_v5(n1, k1, k_one); }
            else { d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one); d_b3_header_key_fma_v4(c_pre_v4, n1, k1, k_one); }
            uint32_t a0 = 0u, b0 = 0u, a1 = 0u, b1 = 0u;
            const bool keepa = d_chacha8_r40<CW_OPT, SBASE_IMAD, SUB_IMAD, DEFER_RM>(k0, N, s_ap1, s_base, a0, b0, k_one, k_mul);
            d_push_r44<Q_MODE, EVAL_MODE, WQ_PIN, WEVAL_UNIF, DEFER_RM, TKT_R6_TRIM, Q32_NO_TAIL_SYNC>(keepa, n0, k0, a0, b0, lane, w_head, w_cnt, eval_acc, wq_base, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
            const bool keepb = d_chacha8_r40<CW_OPT, SBASE_IMAD, SUB_IMAD, DEFER_RM>(k1, N, s_ap1, s_base, a1, b1, k_one, k_mul);
            d_push_r44<Q_MODE, EVAL_MODE, WQ_PIN, WEVAL_UNIF, DEFER_RM, TKT_R6_TRIM, Q32_NO_TAIL_SYNC>(keepb, n1, k1, a1, b1, lane, w_head, w_cnt, eval_acc, wq_base, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
        }
    } else {
        uint32_t n_run = start_nonce + tid_global;
        for (int it = 0; it < ITERS; ++it) {
            const uint32_t n0 = NONCE_INC ? n_run : (start_nonce + tid_global + (uint32_t)it * stride);
            if constexpr (NONCE_INC) n_run += stride;
            uint32_t k0[8];
            if constexpr (HDR_FOLD) d_b3_header_key_fma_v5(n0, k0, k_one);
            else d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one);
            uint32_t a0 = 0u, b0 = 0u;
            const bool keepa = d_chacha8_r40<CW_OPT, SBASE_IMAD, SUB_IMAD, DEFER_RM>(k0, N, s_ap1, s_base, a0, b0, k_one, k_mul);
            d_push_r44<Q_MODE, EVAL_MODE, WQ_PIN, WEVAL_UNIF, DEFER_RM, TKT_R6_TRIM, Q32_NO_TAIL_SYNC>(keepa, n0, k0, a0, b0, lane, w_head, w_cnt, eval_acc, wq_base, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
        }
    }
    if constexpr (Q32_NO_TAIL_SYNC && Q_MODE == 2) __syncwarp();
    if (lane < w_cnt) {
        const int tail_slot = (Q_MODE >= 1) ? lane : ((w_head + lane) & 63);
        d_eval_slot_r44<Q_MODE, EVAL_MODE, WQ_PIN, TKT_R6_TRIM>(tail_slot, wq_base, wq_k0, wq_k1, wq_nm, M, d_dig, d_hits, max_hits, k_one);
    }
    if constexpr (!WEVAL_UNIF) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) eval_acc += __shfl_xor_sync(0xFFFFFFFFu, eval_acc, off);
    }
    if (lane == 0 && eval_acc) atomicAdd(d_eval_cnt, eval_acc);
}


template <int Q_MODE, int EVAL_MODE, bool WQ_PIN, bool TKT_R6_TRIM, bool WQ_LANE_HOIST, bool M2M1_HOIST>
__device__ __forceinline__ void d_eval_slot_r45(
    int slot,
    uint32_t wq_base,
    const uint4 *__restrict__ wq_k0,
    const uint4 *__restrict__ wq_k1,
    const uint2 *__restrict__ wq_nm,
    uint32_t lane_a16,
    uint32_t lane_a8,
    uint32_t M,
    uint32_t m2m1,
    const uint32_t *__restrict__ d_dig,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits,
    uint32_t k_one)
{
    uint32_t blk[16];
    uint4 q0, q1;
    uint2 nm;
    if constexpr (WQ_LANE_HOIST && Q_MODE == 2) {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"     : "=r"(q0.x), "=r"(q0.y), "=r"(q0.z), "=r"(q0.w) : "r"(lane_a16));
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+512];" : "=r"(q1.x), "=r"(q1.y), "=r"(q1.z), "=r"(q1.w) : "r"(lane_a16));
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];"           : "=r"(nm.x), "=r"(nm.y) : "r"(lane_a8));
    } else if constexpr (WQ_PIN) {
        constexpr int QSL = (Q_MODE >= 1) ? 32 : 64;
        d_wq_load_pin<QSL>(wq_base, slot, q0, q1, nm);
    } else {
        q0 = wq_k0[slot]; q1 = wq_k1[slot]; nm = wq_nm[slot];
    }
    blk[8]=q0.x; blk[9]=q0.y; blk[10]=q0.z; blk[11]=q0.w;
    blk[12]=q1.x; blk[13]=q1.y; blk[14]=q1.z; blk[15]=q1.w;
    const uint32_t rm = nm.y;
    const uint32_t *d_single = d_dig + 8u;
    const uint32_t *d_pair   = d_dig + (size_t)(1u + MAX_M_TESS) * 8u;
    const uint32_t m2m1_v = M2M1_HOIST ? m2m1 : (2u * M - 1u);
    if constexpr (EVAL_MODE == 1) {
        const uint32_t s0 = (rm >> 16) - 0x2001u;
        const uint32_t s1 = (rm & 0xFFFFu) - 0x2001u;
        const uint32_t idx2 = (1u + MAX_M_TESS) + (((s0 * (m2m1_v - s0)) >> 1) + s1);
        const uint32_t idx1 = (rm != 0u) ? (rm - 0x2000u) : 0u;
        const uint32_t idx  = (rm > 0xFFFFu) ? idx2 : idx1;
        const uint4 *p4 = reinterpret_cast<const uint4*>(d_dig + (size_t)idx * 8u);
        uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
        blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
    } else if constexpr (EVAL_MODE == 2) {
        if (rm != 0u) {
            const uint32_t s0 = (rm >> 16) - 0x2001u;
            const uint32_t s1 = (rm & 0xFFFFu) - 0x2001u;
            const uint32_t off2 = MAX_M_TESS + (((s0 * (m2m1_v - s0)) >> 1) + s1);
            const uint32_t off1 = rm - 0x2001u;
            const uint32_t off  = (rm > 0xFFFFu) ? off2 : off1;
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)off * 8u);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else {
            #pragma unroll
            for (int w = 0; w < 8; ++w) blk[w] = c_D0[w];
        }
    } else {
        if (rm > 0xFFFFu) {
            const uint32_t s0 = (rm >> 16) - 0x2001u;
            const uint32_t s1 = (rm & 0xFFFFu) - 0x2001u;
            const uint64_t pidx = neb_pair_idx32(s0, s1, M);
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_pair + pidx * 8ull);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else if (rm != 0u) {
            const uint32_t s0 = rm - 0x2001u;
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)s0 * 8u);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else {
            #pragma unroll
            for (int w = 0; w < 8; ++w) blk[w] = c_D0[w];
        }
    }
    if (d_b3_ticket_le_fast_r44<TKT_R6_TRIM>(blk, k_one)) neb_record_hit(nm.x, d_hits, max_hits);
}

template <int Q_MODE, int EVAL_MODE, bool WQ_PIN, bool WEVAL_UNIF, bool DEFER_RM, bool TKT_R6_TRIM, bool Q32_NO_TAIL_SYNC, bool WQ_LANE_HOIST, bool M2M1_HOIST>
__device__ __forceinline__ void d_push_r45(
    bool keep, uint32_t nonce, const uint32_t key[8], uint32_t in_a, uint32_t in_b,
    int lane, int &w_head, int &w_cnt, uint32_t &eval_acc,
    uint32_t wq_base, uint4 *wq_k0, uint4 *wq_k1, uint2 *wq_nm,
    uint32_t lane_a16, uint32_t lane_a8,
    uint32_t M, uint32_t m2m1, const uint32_t *__restrict__ d_dig,
    uint32_t *__restrict__ d_hits, uint32_t max_hits, uint32_t k_one)
{
    constexpr int QSL = (Q_MODE >= 1) ? 32 : 64;
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
    if constexpr (Q_MODE == 2) {
        if (mask) {
            uint32_t lt_m;
            asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
            const int n_add = __popc(mask);
            if constexpr (WEVAL_UNIF) eval_acc += (uint32_t)n_add;
            const int slot = w_cnt + __popc(mask & lt_m);
            uint32_t rm_val = in_a;
            if (keep) {
                if constexpr (!WEVAL_UNIF) eval_acc++;
                if constexpr (DEFER_RM) rm_val = __byte_perm(in_b, in_a - in_b, 0x5410u);
                if (slot < 32) {
                    if constexpr (WQ_PIN) {
                        d_wq_store_pin<32>(wq_base, slot, key, nonce, rm_val);
                    } else {
                        wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                        wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                        wq_nm[slot] = make_uint2(nonce, rm_val);
                    }
                }
            }
            w_cnt += n_add;
            if (w_cnt >= 32) {
                __syncwarp();
                d_eval_slot_r45<Q_MODE, EVAL_MODE, WQ_PIN, TKT_R6_TRIM, WQ_LANE_HOIST, M2M1_HOIST>(lane, wq_base, wq_k0, wq_k1, wq_nm, lane_a16, lane_a8, M, m2m1, d_dig, d_hits, max_hits, k_one);
                w_cnt -= 32;
                __syncwarp();
                if (keep && slot >= 32) {
                    const int s2 = slot - 32;
                    if constexpr (WQ_PIN) {
                        d_wq_store_pin<32>(wq_base, s2, key, nonce, rm_val);
                    } else {
                        wq_k0[s2] = make_uint4(key[0], key[1], key[2], key[3]);
                        wq_k1[s2] = make_uint4(key[4], key[5], key[6], key[7]);
                        wq_nm[s2] = make_uint2(nonce, rm_val);
                    }
                }
                if constexpr (!Q32_NO_TAIL_SYNC) {
                    __syncwarp();
                }
            }
        }
    } else {
        if (mask) {
            uint32_t lt_m;
            asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
            const int n_add = __popc(mask);
            if constexpr (WEVAL_UNIF) eval_acc += (uint32_t)n_add;
            const int pos = w_head + w_cnt + __popc(mask & lt_m);
            if (keep) {
                if constexpr (!WEVAL_UNIF) eval_acc++;
                const int slot = pos & 63;
                const uint32_t rm_val = DEFER_RM ? __byte_perm(in_b, in_a - in_b, 0x5410u) : in_a;
                if constexpr (WQ_PIN) {
                    d_wq_store_pin<QSL>(wq_base, slot, key, nonce, rm_val);
                } else {
                    wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                    wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                    wq_nm[slot] = make_uint2(nonce, rm_val);
                }
            }
            w_cnt += n_add;
            __syncwarp();
            if (w_cnt >= 32) {
                d_eval_slot_r45<Q_MODE, EVAL_MODE, WQ_PIN, TKT_R6_TRIM, WQ_LANE_HOIST, M2M1_HOIST>((w_head + lane) & 63, wq_base, wq_k0, wq_k1, wq_nm, lane_a16, lane_a8, M, m2m1, d_dig, d_hits, max_hits, k_one);
                w_head = (w_head + 32) & 63;
                w_cnt -= 32;
                __syncwarp();
            }
        }
    }
}

template <int TPB, int ITERS, int MIN_BLKS, bool HDR_FOLD, int MODE_ILP, int Q_MODE, int TBL_U4, int CW_OPT, int EVAL_MODE, bool SBASE_IMAD, bool SUB_IMAD, bool WQ_PIN, bool WEVAL_UNIF, bool DEFER_RM, bool NONCE_INC, bool TKT_R6_TRIM, bool Q32_NO_TAIL_SYNC, bool WQ_LANE_HOIST, bool M2M1_HOIST>
__global__ void __launch_bounds__(TPB, MIN_BLKS) k_mine_tess_r45(
    uint32_t N, uint32_t M, uint32_t start_nonce,
    const uint16_t *__restrict__ d_aid_p1,
    const uint32_t *__restrict__ d_dig,
    uint32_t *__restrict__ d_eval_cnt,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits, uint32_t k_one, uint32_t k_mul,
    const volatile uint32_t *d_abort = nullptr)
{
    extern __shared__ uint4 s_mem16[];
    uint16_t *s_ap1  = reinterpret_cast<uint16_t*>(s_mem16);
    uint4    *s_wq16 = s_mem16 + TBL_U4;
    #pragma unroll 1
    for (uint32_t i = threadIdx.x; i < N; i += TPB) {
        const uint16_t v = d_aid_p1[i];
        s_ap1[i] = v ? (uint16_t)(v | 0x2000u) : (uint16_t)0u;
    }
    __syncthreads();

    uint32_t s_base = 0u;
    if constexpr (SBASE_IMAD) {
        s_base = (uint32_t)__cvta_generic_to_shared(s_ap1);
        asm("" : "+r"(s_base));
    }

    const uint32_t tid_global = blockIdx.x * TPB + threadIdx.x;
    const uint32_t stride = gridDim.x * TPB;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    constexpr int WQ_U4 = (Q_MODE >= 1) ? 80 : 160;
    constexpr int QSL   = (Q_MODE >= 1) ? 32 : 64;
    uint4 *wq_k0 = s_wq16 + warp * WQ_U4;
    uint4 *wq_k1 = wq_k0 + QSL;
    uint2 *wq_nm = reinterpret_cast<uint2*>(wq_k0 + 2 * QSL);
    uint32_t wq_base = 0u;
    if constexpr (WQ_PIN) {
        wq_base = (uint32_t)__cvta_generic_to_shared(wq_k0);
        asm("" : "+r"(wq_base));
    }
    uint32_t lane_a16 = 0u, lane_a8 = 0u;
    if constexpr (WQ_LANE_HOIST && Q_MODE == 2) {
        const uint32_t wq_b = WQ_PIN ? wq_base : (uint32_t)__cvta_generic_to_shared(wq_k0);
        lane_a16 = wq_b + (uint32_t)lane * 16u;
        lane_a8  = wq_b + 1024u + (uint32_t)lane * 8u;
        asm("" : "+r"(lane_a16), "+r"(lane_a8));
    }
    const uint32_t m2m1 = M2M1_HOIST ? (2u * M - 1u) : 0u;

    int w_head = 0, w_cnt = 0;
    uint32_t eval_acc = 0u;

    if constexpr (MODE_ILP == 1) {
        uint32_t n_run = start_nonce + tid_global;
        for (int it = 0; it < ITERS; it += 2) {
            if ((it & 255) == 0 && d_abort) {
                uint32_t ab = (lane == 0) ? *d_abort : 0u;
                if (__shfl_sync(0xFFFFFFFFu, ab, 0)) break;
            }
            const uint32_t n0 = NONCE_INC ? n_run : (start_nonce + tid_global + (uint32_t)it * stride);
            const uint32_t n1 = n0 + stride;
            if constexpr (NONCE_INC) n_run = n1 + stride;
            uint32_t k0[8], k1[8];
            if constexpr (HDR_FOLD) { d_b3_header_key_fma_v5(n0, k0, k_one); d_b3_header_key_fma_v5(n1, k1, k_one); }
            else { d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one); d_b3_header_key_fma_v4(c_pre_v4, n1, k1, k_one); }
            uint32_t a0 = 0u, b0 = 0u, a1 = 0u, b1 = 0u;
            const bool keepa = d_chacha8_r40<CW_OPT, SBASE_IMAD, SUB_IMAD, DEFER_RM>(k0, N, s_ap1, s_base, a0, b0, k_one, k_mul);
            d_push_r45<Q_MODE, EVAL_MODE, WQ_PIN, WEVAL_UNIF, DEFER_RM, TKT_R6_TRIM, Q32_NO_TAIL_SYNC, WQ_LANE_HOIST, M2M1_HOIST>(keepa, n0, k0, a0, b0, lane, w_head, w_cnt, eval_acc, wq_base, wq_k0, wq_k1, wq_nm, lane_a16, lane_a8, M, m2m1, d_dig, d_hits, max_hits, k_one);
            const bool keepb = d_chacha8_r40<CW_OPT, SBASE_IMAD, SUB_IMAD, DEFER_RM>(k1, N, s_ap1, s_base, a1, b1, k_one, k_mul);
            d_push_r45<Q_MODE, EVAL_MODE, WQ_PIN, WEVAL_UNIF, DEFER_RM, TKT_R6_TRIM, Q32_NO_TAIL_SYNC, WQ_LANE_HOIST, M2M1_HOIST>(keepb, n1, k1, a1, b1, lane, w_head, w_cnt, eval_acc, wq_base, wq_k0, wq_k1, wq_nm, lane_a16, lane_a8, M, m2m1, d_dig, d_hits, max_hits, k_one);
        }
    } else if constexpr (MODE_ILP == 3) {
        uint32_t n_run = start_nonce + tid_global;
        for (int it = 0; it < ITERS; it += 2) {
            if ((it & 255) == 0 && d_abort) {
                uint32_t ab = (lane == 0) ? *d_abort : 0u;
                if (__shfl_sync(0xFFFFFFFFu, ab, 0)) break;
            }
            const uint32_t n0 = NONCE_INC ? n_run : (start_nonce + tid_global + (uint32_t)it * stride);
            const uint32_t n1 = n0 + stride;
            if constexpr (NONCE_INC) n_run = n1 + stride;
            uint32_t k0[8], k1[8];
            if constexpr (HDR_FOLD) { d_b3_header_key_fma_v5(n0, k0, k_one); d_b3_header_key_fma_v5(n1, k1, k_one); }
            else { d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one); d_b3_header_key_fma_v4(c_pre_v4, n1, k1, k_one); }
            uint32_t a0 = 0u, b0 = 0u, a1 = 0u, b1 = 0u;
            const bool keepa = d_chacha8_r40<CW_OPT, SBASE_IMAD, SUB_IMAD, DEFER_RM>(k0, N, s_ap1, s_base, a0, b0, k_one, k_mul);
            const bool keepb = d_chacha8_r40<CW_OPT, SBASE_IMAD, SUB_IMAD, DEFER_RM>(k1, N, s_ap1, s_base, a1, b1, k_one, k_mul);
            d_push_r45<Q_MODE, EVAL_MODE, WQ_PIN, WEVAL_UNIF, DEFER_RM, TKT_R6_TRIM, Q32_NO_TAIL_SYNC, WQ_LANE_HOIST, M2M1_HOIST>(keepa, n0, k0, a0, b0, lane, w_head, w_cnt, eval_acc, wq_base, wq_k0, wq_k1, wq_nm, lane_a16, lane_a8, M, m2m1, d_dig, d_hits, max_hits, k_one);
            d_push_r45<Q_MODE, EVAL_MODE, WQ_PIN, WEVAL_UNIF, DEFER_RM, TKT_R6_TRIM, Q32_NO_TAIL_SYNC, WQ_LANE_HOIST, M2M1_HOIST>(keepb, n1, k1, a1, b1, lane, w_head, w_cnt, eval_acc, wq_base, wq_k0, wq_k1, wq_nm, lane_a16, lane_a8, M, m2m1, d_dig, d_hits, max_hits, k_one);
        }
    } else {
        uint32_t n_run = start_nonce + tid_global;
        for (int it = 0; it < ITERS; ++it) {
            if ((it & 255) == 0 && d_abort) {
                uint32_t ab = (lane == 0) ? *d_abort : 0u;
                if (__shfl_sync(0xFFFFFFFFu, ab, 0)) break;
            }
            const uint32_t n0 = NONCE_INC ? n_run : (start_nonce + tid_global + (uint32_t)it * stride);
            if constexpr (NONCE_INC) n_run += stride;
            uint32_t k0[8];
            if constexpr (HDR_FOLD) d_b3_header_key_fma_v5(n0, k0, k_one);
            else d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one);
            uint32_t a0 = 0u, b0 = 0u;
            const bool keepa = d_chacha8_r40<CW_OPT, SBASE_IMAD, SUB_IMAD, DEFER_RM>(k0, N, s_ap1, s_base, a0, b0, k_one, k_mul);
            d_push_r45<Q_MODE, EVAL_MODE, WQ_PIN, WEVAL_UNIF, DEFER_RM, TKT_R6_TRIM, Q32_NO_TAIL_SYNC, WQ_LANE_HOIST, M2M1_HOIST>(keepa, n0, k0, a0, b0, lane, w_head, w_cnt, eval_acc, wq_base, wq_k0, wq_k1, wq_nm, lane_a16, lane_a8, M, m2m1, d_dig, d_hits, max_hits, k_one);
        }
    }
    if constexpr (Q32_NO_TAIL_SYNC && Q_MODE == 2) __syncwarp();
    if (lane < w_cnt) {
        const int tail_slot = (Q_MODE >= 1) ? lane : ((w_head + lane) & 63);
        d_eval_slot_r45<Q_MODE, EVAL_MODE, WQ_PIN, TKT_R6_TRIM, WQ_LANE_HOIST, M2M1_HOIST>(tail_slot, wq_base, wq_k0, wq_k1, wq_nm, lane_a16, lane_a8, M, m2m1, d_dig, d_hits, max_hits, k_one);
    }
    if constexpr (!WEVAL_UNIF) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) eval_acc += __shfl_xor_sync(0xFFFFFFFFu, eval_acc, off);
    }
    if (lane == 0 && eval_acc) atomicAdd(d_eval_cnt, eval_acc);
}


template <int CW_OPT, bool SBASE_IMAD, bool SUB_IMAD, bool DEFER_RM>
__device__ __forceinline__ bool d_chacha8_r47(
    const uint32_t k[8], uint32_t N, const uint16_t *__restrict__ s_ap1, uint32_t s_base,
    uint32_t &out_a, uint32_t &out_b, uint32_t one, uint32_t k_mul)
{
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=0u, x13=0u, x14=0u, x15=0u;

    #define CQR4_47Z(a0,b0,c0,d0, a1,b1,c1,d1, a2,b2,c2,d2, a3,b3,c3,d3) \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotr16(a0);       d1=d_rotr16(a1);       d2=d_rotr16(a2);       d3=d_rotr16(a3);       \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl12(b0^c0);    b1=d_rotl12(b1^c1);    b2=d_rotl12(b2^c2);    b3=d_rotl12(b3^c3);    \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotl8(d0^a0);     d1=d_rotl8(d1^a1);     d2=d_rotl8(d2^a2);     d3=d_rotl8(d3^a3);     \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl7(b0^c0);     b1=d_rotl7(b1^c1);     b2=d_rotl7(b2^c2);     b3=d_rotl7(b3^c3);
    #define CQR4_47(a0,b0,c0,d0, a1,b1,c1,d1, a2,b2,c2,d2, a3,b3,c3,d3) \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotr16(d0^a0);    d1=d_rotr16(d1^a1);    d2=d_rotr16(d2^a2);    d3=d_rotr16(d3^a3);    \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl12(b0^c0);    b1=d_rotl12(b1^c1);    b2=d_rotl12(b2^c2);    b3=d_rotl12(b3^c3);    \
        a0=add_fma(a0,b0,one); a1=add_fma(a1,b1,one); a2=add_fma(a2,b2,one); a3=add_fma(a3,b3,one); \
        d0=d_rotl8(d0^a0);     d1=d_rotl8(d1^a1);     d2=d_rotl8(d2^a2);     d3=d_rotl8(d3^a3);     \
        c0=add_fma(c0,d0,one); c1=add_fma(c1,d1,one); c2=add_fma(c2,d2,one); c3=add_fma(c3,d3,one); \
        b0=d_rotl7(b0^c0);     b1=d_rotl7(b1^c1);     b2=d_rotl7(b2^c2);     b3=d_rotl7(b3^c3);
    CQR4_47Z(x0,x4,x8,x12, x1,x5,x9,x13, x2,x6,x10,x14, x3,x7,x11,x15);
    CQR4_47 (x0,x5,x10,x15, x1,x6,x11,x12, x2,x7,x8,x13, x3,x4,x9,x14);
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        CQR4_47(x0,x4,x8,x12, x1,x5,x9,x13, x2,x6,x10,x14, x3,x7,x11,x15);
        CQR4_47(x0,x5,x10,x15, x1,x6,x11,x12, x2,x7,x8,x13, x3,x4,x9,x14);
    }
    #undef CQR4_47Z
    #undef CQR4_47

    auto ld = [&](uint32_t u) -> uint32_t {
        const uint32_t idx = __umulhi(u, N);
        if constexpr (SBASE_IMAD) {
            uint32_t off, val;
            asm("mad.lo.u32 %0, %1, 2, %2;" : "=r"(off) : "r"(idx), "r"(s_base));
            asm("ld.shared.u16 %0, [%1];" : "=r"(val) : "r"(off));
            return val;
        } else {
            return (uint32_t)s_ap1[idx];
        }
    };

    uint32_t S = 0u, M = 0u;
    if constexpr (CW_OPT == 10) {
        uint32_t s0 = ld(x12), m0 = s0;
        uint32_t s1 = ld(x13), m1 = s1;
        uint32_t s2 = ld(x14), m2 = s2;
        uint32_t s3 = ld(x15), m3 = s3;
        auto acc4 = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) {
            const uint32_t a0=ld(u0), a1=ld(u1), a2=ld(u2), a3=ld(u3);
            s0 = add_fma(s0, a0, one); s1 = add_fma(s1, a1, one);
            s2 = add_fma(s2, a2, one); s3 = add_fma(s3, a3, one);
            m0 = d_max_u32_r36(m0, a0); m1 = d_max_u32_r36(m1, a1);
            m2 = d_max_u32_r36(m2, a2); m3 = d_max_u32_r36(m3, a3);
        };
        acc4(add_fma(x0,0x61707865u,one), add_fma(x1,0x3320646eu,one), add_fma(x2,0x79622d32u,one), add_fma(x3,0x6b206574u,one));
        acc4(add_fma(x4,k[0],one),        add_fma(x5,k[1],one),        add_fma(x6,k[2],one),        add_fma(x7,k[3],one));
        acc4(add_fma(x8,k[4],one),        add_fma(x9,k[5],one),        add_fma(x10,k[6],one),       add_fma(x11,k[7],one));
        S = add_fma(add_fma(s0, s1, one), add_fma(s2, s3, one), one);
        M = d_max_u32_r36(d_max_u32_r36(m0, m1), d_max_u32_r36(m2, m3));
    } else if constexpr (CW_OPT == 9) {
        uint32_t v12 = ld(x12), m0 = v12;
        uint32_t v13 = ld(x13), m1 = v13;
        uint32_t v14 = ld(x14), m2 = v14;
        uint32_t v15 = ld(x15), m3 = v15;
        const uint32_t a0 = ld(add_fma(x0, 0x61707865u, one)), a1 = ld(add_fma(x1, 0x3320646eu, one));
        const uint32_t a2 = ld(add_fma(x2, 0x79622d32u, one)), a3 = ld(add_fma(x3, 0x6b206574u, one));
        uint32_t sA = v12 + v13 + a0;
        uint32_t sB = v14 + v15 + a1;
        m0 = d_max_u32_r36(m0, a0); m1 = d_max_u32_r36(m1, a1);
        m2 = d_max_u32_r36(m2, a2); m3 = d_max_u32_r36(m3, a3);

        const uint32_t b0 = ld(add_fma(x4, k[0], one)), b1 = ld(add_fma(x5, k[1], one));
        const uint32_t b2 = ld(add_fma(x6, k[2], one)), b3 = ld(add_fma(x7, k[3], one));
        sA = sA + a2 + a3;
        sB = sB + b0 + b1;
        m0 = d_max_u32_r36(m0, b0); m1 = d_max_u32_r36(m1, b1);
        m2 = d_max_u32_r36(m2, b2); m3 = d_max_u32_r36(m3, b3);

        const uint32_t c0 = ld(add_fma(x8, k[4], one)), c1 = ld(add_fma(x9, k[5], one));
        const uint32_t c2 = ld(add_fma(x10, k[6], one)), c3 = ld(add_fma(x11, k[7], one));
        sA = sA + b2 + b3;
        sB = sB + c0 + c1;
        m0 = d_max_u32_r36(m0, c0); m1 = d_max_u32_r36(m1, c1);
        m2 = d_max_u32_r36(m2, c2); m3 = d_max_u32_r36(m3, c3);

        sA = sA + c2 + c3;
        asm("" : "+r"(sA), "+r"(sB));
        S = sA + sB;
        M = d_max_u32_r36(d_max_u32_r36(m0, m1), d_max_u32_r36(m2, m3));
    } else if constexpr (CW_OPT == 6 || CW_OPT == 8) {
        uint32_t s0=ld(x12), m0=s0, s1=ld(x13), m1=s1, s2=ld(x14), m2=s2, s3=ld(x15), m3=s3;
        auto acc4 = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) {
            const uint32_t a0=ld(u0), a1=ld(u1), a2=ld(u2), a3=ld(u3);
            if constexpr (CW_OPT == 8) {
                s0 = add_fma(s0, a0, one); s1 = add_fma(s1, a1, one);
                s2 = add_fma(s2, a2, one); s3 = add_fma(s3, a3, one);
            } else {
                s0 += a0; s1 += a1; s2 += a2; s3 += a3;
            }
            m0 = d_max_u32_r36(m0, a0); m1 = d_max_u32_r36(m1, a1);
            m2 = d_max_u32_r36(m2, a2); m3 = d_max_u32_r36(m3, a3);
        };
        acc4(add_fma(x0,0x61707865u,one), add_fma(x1,0x3320646eu,one), add_fma(x2,0x79622d32u,one), add_fma(x3,0x6b206574u,one));
        acc4(add_fma(x4,k[0],one),        add_fma(x5,k[1],one),        add_fma(x6,k[2],one),        add_fma(x7,k[3],one));
        acc4(add_fma(x8,k[4],one),        add_fma(x9,k[5],one),        add_fma(x10,k[6],one),       add_fma(x11,k[7],one));
        if constexpr (CW_OPT == 8) {
            S = add_fma(add_fma(s0, s1, one), add_fma(s2, s3, one), one);
        } else {
            S = (s0 + s1 + s2) + s3;
        }
        M = d_max_u32_r36(d_max_u32_r36(m0, m1), d_max_u32_r36(m2, m3));
    } else {
        uint32_t v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15;
        if constexpr (CW_OPT == 2) {
            v12 = ld(x12); v13 = ld(x13); v14 = ld(x14); v15 = ld(x15);
            const uint32_t w0  = add_fma(x0, 0x61707865u, one), w1  = add_fma(x1, 0x3320646eu, one);
            const uint32_t w2  = add_fma(x2, 0x79622d32u, one), w3  = add_fma(x3, 0x6b206574u, one);
            const uint32_t w4  = add_fma(x4,  k[0], one),       w5  = add_fma(x5,  k[1], one);
            const uint32_t w6  = add_fma(x6,  k[2], one),       w7  = add_fma(x7,  k[3], one);
            const uint32_t w8  = add_fma(x8,  k[4], one),       w9  = add_fma(x9,  k[5], one);
            const uint32_t w10 = add_fma(x10, k[6], one),       w11 = add_fma(x11, k[7], one);
            v0=ld(w0); v1=ld(w1); v2=ld(w2); v3=ld(w3); v4=ld(w4); v5=ld(w5);
            v6=ld(w6); v7=ld(w7); v8=ld(w8); v9=ld(w9); v10=ld(w10); v11=ld(w11);
        } else {
            v0=ld(add_fma(x0,0x61707865u,one)); v1=ld(add_fma(x1,0x3320646eu,one));
            v2=ld(add_fma(x2,0x79622d32u,one)); v3=ld(add_fma(x3,0x6b206574u,one));
            v4=ld(add_fma(x4,k[0],one)); v5=ld(add_fma(x5,k[1],one)); v6=ld(add_fma(x6,k[2],one)); v7=ld(add_fma(x7,k[3],one));
            v8=ld(add_fma(x8,k[4],one)); v9=ld(add_fma(x9,k[5],one)); v10=ld(add_fma(x10,k[6],one)); v11=ld(add_fma(x11,k[7],one));
            v12=ld(x12); v13=ld(x13); v14=ld(x14); v15=ld(x15);
        }
        const uint32_t s0=add_fma(v0,v1,one), s1=add_fma(v2,v3,one), s2=add_fma(v4,v5,one), s3=add_fma(v6,v7,one);
        const uint32_t s4=add_fma(v8,v9,one), s5=add_fma(v10,v11,one), s6=add_fma(v12,v13,one), s7=add_fma(v14,v15,one);
        S = add_fma(add_fma(add_fma(s0,s1,one), add_fma(s2,s3,one), one), add_fma(add_fma(s4,s5,one), add_fma(s6,s7,one), one), one);
        const uint32_t m0=d_max_u32_r36(v0,v1), m1=d_max_u32_r36(v2,v3), m2=d_max_u32_r36(v4,v5), m3=d_max_u32_r36(v6,v7);
        const uint32_t m4=d_max_u32_r36(v8,v9), m5=d_max_u32_r36(v10,v11), m6=d_max_u32_r36(v12,v13), m7=d_max_u32_r36(v14,v15);
        M = d_max_u32_r36(d_max_u32_r36(d_max_u32_r36(m0,m1), d_max_u32_r36(m2,m3)), d_max_u32_r36(d_max_u32_r36(m4,m5), d_max_u32_r36(m6,m7)));
    }

    if constexpr (DEFER_RM) {
        out_a = S;
        out_b = M;
    } else {
        uint32_t s_minus_m;
        if constexpr (SUB_IMAD) {
            asm("mad.lo.u32 %0, %1, 0xffffffff, %2;" : "=r"(s_minus_m) : "r"(M), "r"(S));
        } else {
            s_minus_m = S - M;
        }
        out_a = __byte_perm(M, s_minus_m, 0x5410u);
        out_b = 0u;
    }
    return S < 0x6000u;
}

template <int Q_MODE, int EVAL_MODE, bool WQ_PIN, bool TKT_R6_TRIM, bool WQ_LANE_HOIST, bool M2M1_HOIST, bool LDG_FIRST>
__device__ __forceinline__ void d_eval_slot_r47(
    int slot,
    uint32_t wq_base,
    const uint4 *__restrict__ wq_k0,
    const uint4 *__restrict__ wq_k1,
    const uint2 *__restrict__ wq_nm,
    uint32_t lane_a16,
    uint32_t lane_a8,
    uint32_t M,
    uint32_t m2m1,
    const uint32_t *__restrict__ d_dig,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits,
    uint32_t k_one)
{
    uint32_t blk[16];
    uint4 q0, q1;
    uint2 nm;
    const uint32_t *d_single = d_dig + 8u;
    const uint32_t *d_pair   = d_dig + (size_t)(1u + MAX_M_TESS) * 8u;
    const uint32_t m2m1_v = M2M1_HOIST ? m2m1 : (2u * M - 1u);

    auto load_dig = [&](uint32_t rm) {
        if constexpr (EVAL_MODE == 1) {
            const uint32_t s0 = (rm >> 16) - 0x2001u;
            const uint32_t s1 = (rm & 0xFFFFu) - 0x2001u;
            const uint32_t idx2 = (1u + MAX_M_TESS) + (((s0 * (m2m1_v - s0)) >> 1) + s1);
            const uint32_t idx1 = (rm != 0u) ? (rm - 0x2000u) : 0u;
            const uint32_t idx  = (rm > 0xFFFFu) ? idx2 : idx1;
            const uint4 *p4 = reinterpret_cast<const uint4*>(d_dig + (size_t)idx * 8u);
            uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
            blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
        } else if constexpr (EVAL_MODE == 2) {
            if (rm != 0u) {
                const uint32_t s0 = (rm >> 16) - 0x2001u;
                const uint32_t s1 = (rm & 0xFFFFu) - 0x2001u;
                const uint32_t off2 = MAX_M_TESS + (((s0 * (m2m1_v - s0)) >> 1) + s1);
                const uint32_t off1 = rm - 0x2001u;
                const uint32_t off  = (rm > 0xFFFFu) ? off2 : off1;
                const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)off * 8u);
                uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
                blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
            } else {
                #pragma unroll
                for (int w = 0; w < 8; ++w) blk[w] = c_D0[w];
            }
        } else {
            if (rm > 0xFFFFu) {
                const uint32_t s0 = (rm >> 16) - 0x2001u;
                const uint32_t s1 = (rm & 0xFFFFu) - 0x2001u;
                const uint64_t pidx = neb_pair_idx32(s0, s1, M);
                const uint4 *p4 = reinterpret_cast<const uint4*>(d_pair + pidx * 8ull);
                uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
                blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
            } else if (rm != 0u) {
                const uint32_t s0 = rm - 0x2001u;
                const uint4 *p4 = reinterpret_cast<const uint4*>(d_single + (size_t)s0 * 8u);
                uint4 v0 = __ldg(&p4[0]), v1 = __ldg(&p4[1]);
                blk[0]=v0.x; blk[1]=v0.y; blk[2]=v0.z; blk[3]=v0.w; blk[4]=v1.x; blk[5]=v1.y; blk[6]=v1.z; blk[7]=v1.w;
            } else {
                #pragma unroll
                for (int w = 0; w < 8; ++w) blk[w] = c_D0[w];
            }
        }
    };

    if constexpr (LDG_FIRST && Q_MODE == 2) {
        if constexpr (WQ_LANE_HOIST) {
            asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(nm.x), "=r"(nm.y) : "r"(lane_a8));
        } else if constexpr (WQ_PIN) {
            uint32_t a8;
            asm("mad.lo.u32 %0, %1, 8, %2;" : "=r"(a8) : "r"(slot), "r"(wq_base));
            asm volatile("ld.shared.v2.u32 {%0,%1}, [%2+1024];" : "=r"(nm.x), "=r"(nm.y) : "r"(a8));
        } else {
            nm = wq_nm[slot];
        }
        load_dig(nm.y);
        if constexpr (WQ_LANE_HOIST) {
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"     : "=r"(q0.x), "=r"(q0.y), "=r"(q0.z), "=r"(q0.w) : "r"(lane_a16));
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+512];" : "=r"(q1.x), "=r"(q1.y), "=r"(q1.z), "=r"(q1.w) : "r"(lane_a16));
        } else if constexpr (WQ_PIN) {
            uint32_t a16;
            asm("mad.lo.u32 %0, %1, 16, %2;" : "=r"(a16) : "r"(slot), "r"(wq_base));
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"     : "=r"(q0.x), "=r"(q0.y), "=r"(q0.z), "=r"(q0.w) : "r"(a16));
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+512];" : "=r"(q1.x), "=r"(q1.y), "=r"(q1.z), "=r"(q1.w) : "r"(a16));
        } else {
            q0 = wq_k0[slot]; q1 = wq_k1[slot];
        }
        blk[8]=q0.x; blk[9]=q0.y; blk[10]=q0.z; blk[11]=q0.w;
        blk[12]=q1.x; blk[13]=q1.y; blk[14]=q1.z; blk[15]=q1.w;
    } else {
        if constexpr (WQ_LANE_HOIST && Q_MODE == 2) {
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"     : "=r"(q0.x), "=r"(q0.y), "=r"(q0.z), "=r"(q0.w) : "r"(lane_a16));
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+512];" : "=r"(q1.x), "=r"(q1.y), "=r"(q1.z), "=r"(q1.w) : "r"(lane_a16));
            asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];"           : "=r"(nm.x), "=r"(nm.y) : "r"(lane_a8));
        } else if constexpr (WQ_PIN) {
            constexpr int QSL = (Q_MODE >= 1) ? 32 : 64;
            d_wq_load_pin<QSL>(wq_base, slot, q0, q1, nm);
        } else {
            q0 = wq_k0[slot]; q1 = wq_k1[slot]; nm = wq_nm[slot];
        }
        blk[8]=q0.x; blk[9]=q0.y; blk[10]=q0.z; blk[11]=q0.w;
        blk[12]=q1.x; blk[13]=q1.y; blk[14]=q1.z; blk[15]=q1.w;
        load_dig(nm.y);
    }
    if (d_b3_ticket_le_fast_r44<TKT_R6_TRIM>(blk, k_one)) neb_record_hit(nm.x, d_hits, max_hits);
}

template <int Q_MODE, int EVAL_MODE, bool WQ_PIN, bool WEVAL_UNIF, bool DEFER_RM, bool TKT_R6_TRIM, bool Q32_NO_TAIL_SYNC, bool WQ_LANE_HOIST, bool M2M1_HOIST, bool LDG_FIRST, bool NO_MASK_BRA>
__device__ __forceinline__ void d_push_r47(
    bool keep, uint32_t nonce, const uint32_t key[8], uint32_t in_a, uint32_t in_b,
    int lane, int &w_head, int &w_cnt, uint32_t &eval_acc,
    uint32_t wq_base, uint4 *wq_k0, uint4 *wq_k1, uint2 *wq_nm,
    uint32_t lane_a16, uint32_t lane_a8,
    uint32_t M, uint32_t m2m1, const uint32_t *__restrict__ d_dig,
    uint32_t *__restrict__ d_hits, uint32_t max_hits, uint32_t k_one)
{
    constexpr int QSL = (Q_MODE >= 1) ? 32 : 64;
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
    auto push_q32 = [&]() {
        uint32_t lt_m;
        asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
        const int n_add = __popc(mask);
        if constexpr (WEVAL_UNIF) eval_acc += (uint32_t)n_add;
        const int slot = w_cnt + __popc(mask & lt_m);
        uint32_t rm_val = in_a;
        if (keep) {
            if constexpr (!WEVAL_UNIF) eval_acc++;
            if constexpr (DEFER_RM) rm_val = __byte_perm(in_b, in_a - in_b, 0x5410u);
            if (slot < 32) {
                if constexpr (WQ_PIN) {
                    d_wq_store_pin<32>(wq_base, slot, key, nonce, rm_val);
                } else {
                    wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                    wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                    wq_nm[slot] = make_uint2(nonce, rm_val);
                }
            }
        }
        w_cnt += n_add;
        if (w_cnt >= 32) {
            __syncwarp();
            d_eval_slot_r47<Q_MODE, EVAL_MODE, WQ_PIN, TKT_R6_TRIM, WQ_LANE_HOIST, M2M1_HOIST, LDG_FIRST>(lane, wq_base, wq_k0, wq_k1, wq_nm, lane_a16, lane_a8, M, m2m1, d_dig, d_hits, max_hits, k_one);
            w_cnt -= 32;
            __syncwarp();
            if (keep && slot >= 32) {
                const int s2 = slot - 32;
                if constexpr (WQ_PIN) {
                    d_wq_store_pin<32>(wq_base, s2, key, nonce, rm_val);
                } else {
                    wq_k0[s2] = make_uint4(key[0], key[1], key[2], key[3]);
                    wq_k1[s2] = make_uint4(key[4], key[5], key[6], key[7]);
                    wq_nm[s2] = make_uint2(nonce, rm_val);
                }
            }
            if constexpr (!Q32_NO_TAIL_SYNC) {
                __syncwarp();
            }
        }
    };
    if constexpr (Q_MODE == 2) {
        if constexpr (NO_MASK_BRA) {
            push_q32();
        } else {
            if (mask) push_q32();
        }
    } else {
        if (mask) {
            uint32_t lt_m;
            asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt_m));
            const int n_add = __popc(mask);
            if constexpr (WEVAL_UNIF) eval_acc += (uint32_t)n_add;
            const int pos = w_head + w_cnt + __popc(mask & lt_m);
            if (keep) {
                if constexpr (!WEVAL_UNIF) eval_acc++;
                const int slot = pos & 63;
                const uint32_t rm_val = DEFER_RM ? __byte_perm(in_b, in_a - in_b, 0x5410u) : in_a;
                if constexpr (WQ_PIN) {
                    d_wq_store_pin<QSL>(wq_base, slot, key, nonce, rm_val);
                } else {
                    wq_k0[slot] = make_uint4(key[0], key[1], key[2], key[3]);
                    wq_k1[slot] = make_uint4(key[4], key[5], key[6], key[7]);
                    wq_nm[slot] = make_uint2(nonce, rm_val);
                }
            }
            w_cnt += n_add;
            __syncwarp();
            if (w_cnt >= 32) {
                d_eval_slot_r47<Q_MODE, EVAL_MODE, WQ_PIN, TKT_R6_TRIM, WQ_LANE_HOIST, M2M1_HOIST, LDG_FIRST>((w_head + lane) & 63, wq_base, wq_k0, wq_k1, wq_nm, lane_a16, lane_a8, M, m2m1, d_dig, d_hits, max_hits, k_one);
                w_head = (w_head + 32) & 63;
                w_cnt -= 32;
                __syncwarp();
            }
        }
    }
}

template <int TPB, int ITERS, int MIN_BLKS, bool HDR_FOLD, int MODE_ILP, int Q_MODE, int TBL_U4, int CW_OPT, int EVAL_MODE, bool SBASE_IMAD, bool SUB_IMAD, bool WQ_PIN, bool WEVAL_UNIF, bool DEFER_RM, bool NONCE_INC, bool TKT_R6_TRIM, bool Q32_NO_TAIL_SYNC, bool WQ_LANE_HOIST, bool M2M1_HOIST, bool LDG_FIRST, bool NO_MASK_BRA, bool NO_LOOP_CTR>
__global__ void __launch_bounds__(TPB, MIN_BLKS) k_mine_tess_r47(
    uint32_t N, uint32_t M, uint32_t start_nonce,
    const uint16_t *__restrict__ d_aid_p1,
    const uint32_t *__restrict__ d_dig,
    uint32_t *__restrict__ d_eval_cnt,
    uint32_t *__restrict__ d_hits,
    uint32_t max_hits, uint32_t k_one, uint32_t k_mul)
{
    extern __shared__ uint4 s_mem16[];
    uint16_t *s_ap1  = reinterpret_cast<uint16_t*>(s_mem16);
    uint4    *s_wq16 = s_mem16 + TBL_U4;
    #pragma unroll 1
    for (uint32_t i = threadIdx.x; i < N; i += TPB) {
        const uint16_t v = d_aid_p1[i];
        s_ap1[i] = v ? (uint16_t)(v | 0x2000u) : (uint16_t)0u;
    }
    __syncthreads();

    uint32_t s_base = 0u;
    if constexpr (SBASE_IMAD) {
        s_base = (uint32_t)__cvta_generic_to_shared(s_ap1);
        asm("" : "+r"(s_base));
    }

    const uint32_t tid_global = blockIdx.x * TPB + threadIdx.x;
    const uint32_t stride = gridDim.x * TPB;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    constexpr int WQ_U4 = (Q_MODE >= 1) ? 80 : 160;
    constexpr int QSL   = (Q_MODE >= 1) ? 32 : 64;
    uint4 *wq_k0 = s_wq16 + warp * WQ_U4;
    uint4 *wq_k1 = wq_k0 + QSL;
    uint2 *wq_nm = reinterpret_cast<uint2*>(wq_k0 + 2 * QSL);
    uint32_t wq_base = 0u;
    if constexpr (WQ_PIN) {
        wq_base = (uint32_t)__cvta_generic_to_shared(wq_k0);
        asm("" : "+r"(wq_base));
    }
    uint32_t lane_a16 = 0u, lane_a8 = 0u;
    if constexpr (WQ_LANE_HOIST && Q_MODE == 2) {
        const uint32_t wq_b = WQ_PIN ? wq_base : (uint32_t)__cvta_generic_to_shared(wq_k0);
        lane_a16 = wq_b + (uint32_t)lane * 16u;
        lane_a8  = wq_b + 1024u + (uint32_t)lane * 8u;
        asm("" : "+r"(lane_a16), "+r"(lane_a8));
    }
    const uint32_t m2m1 = M2M1_HOIST ? (2u * M - 1u) : 0u;

    int w_head = 0, w_cnt = 0;
    uint32_t eval_acc = 0u;

    if constexpr (MODE_ILP == 1) {
        if constexpr (NO_LOOP_CTR) {
            const uint32_t stride2 = stride + stride;
            const uint32_t n_start = start_nonce + tid_global;
            const uint32_t n_end = n_start + (uint32_t)ITERS * stride;
            for (uint32_t n0 = n_start; n0 != n_end; n0 += stride2) {
                const uint32_t n1 = n0 + stride;
                uint32_t k0[8], k1[8];
                if constexpr (HDR_FOLD) { d_b3_header_key_fma_v5(n0, k0, k_one); d_b3_header_key_fma_v5(n1, k1, k_one); }
                else { d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one); d_b3_header_key_fma_v4(c_pre_v4, n1, k1, k_one); }
                uint32_t a0 = 0u, b0 = 0u, a1 = 0u, b1 = 0u;
                const bool keepa = d_chacha8_r47<CW_OPT, SBASE_IMAD, SUB_IMAD, DEFER_RM>(k0, N, s_ap1, s_base, a0, b0, k_one, k_mul);
                d_push_r47<Q_MODE, EVAL_MODE, WQ_PIN, WEVAL_UNIF, DEFER_RM, TKT_R6_TRIM, Q32_NO_TAIL_SYNC, WQ_LANE_HOIST, M2M1_HOIST, LDG_FIRST, NO_MASK_BRA>(keepa, n0, k0, a0, b0, lane, w_head, w_cnt, eval_acc, wq_base, wq_k0, wq_k1, wq_nm, lane_a16, lane_a8, M, m2m1, d_dig, d_hits, max_hits, k_one);
                const bool keepb = d_chacha8_r47<CW_OPT, SBASE_IMAD, SUB_IMAD, DEFER_RM>(k1, N, s_ap1, s_base, a1, b1, k_one, k_mul);
                d_push_r47<Q_MODE, EVAL_MODE, WQ_PIN, WEVAL_UNIF, DEFER_RM, TKT_R6_TRIM, Q32_NO_TAIL_SYNC, WQ_LANE_HOIST, M2M1_HOIST, LDG_FIRST, NO_MASK_BRA>(keepb, n1, k1, a1, b1, lane, w_head, w_cnt, eval_acc, wq_base, wq_k0, wq_k1, wq_nm, lane_a16, lane_a8, M, m2m1, d_dig, d_hits, max_hits, k_one);
            }
        } else {
            uint32_t n_run = start_nonce + tid_global;
            for (int it = 0; it < ITERS; it += 2) {
                const uint32_t n0 = NONCE_INC ? n_run : (start_nonce + tid_global + (uint32_t)it * stride);
                const uint32_t n1 = n0 + stride;
                if constexpr (NONCE_INC) n_run = n1 + stride;
                uint32_t k0[8], k1[8];
                if constexpr (HDR_FOLD) { d_b3_header_key_fma_v5(n0, k0, k_one); d_b3_header_key_fma_v5(n1, k1, k_one); }
                else { d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one); d_b3_header_key_fma_v4(c_pre_v4, n1, k1, k_one); }
                uint32_t a0 = 0u, b0 = 0u, a1 = 0u, b1 = 0u;
                const bool keepa = d_chacha8_r47<CW_OPT, SBASE_IMAD, SUB_IMAD, DEFER_RM>(k0, N, s_ap1, s_base, a0, b0, k_one, k_mul);
                d_push_r47<Q_MODE, EVAL_MODE, WQ_PIN, WEVAL_UNIF, DEFER_RM, TKT_R6_TRIM, Q32_NO_TAIL_SYNC, WQ_LANE_HOIST, M2M1_HOIST, LDG_FIRST, NO_MASK_BRA>(keepa, n0, k0, a0, b0, lane, w_head, w_cnt, eval_acc, wq_base, wq_k0, wq_k1, wq_nm, lane_a16, lane_a8, M, m2m1, d_dig, d_hits, max_hits, k_one);
                const bool keepb = d_chacha8_r47<CW_OPT, SBASE_IMAD, SUB_IMAD, DEFER_RM>(k1, N, s_ap1, s_base, a1, b1, k_one, k_mul);
                d_push_r47<Q_MODE, EVAL_MODE, WQ_PIN, WEVAL_UNIF, DEFER_RM, TKT_R6_TRIM, Q32_NO_TAIL_SYNC, WQ_LANE_HOIST, M2M1_HOIST, LDG_FIRST, NO_MASK_BRA>(keepb, n1, k1, a1, b1, lane, w_head, w_cnt, eval_acc, wq_base, wq_k0, wq_k1, wq_nm, lane_a16, lane_a8, M, m2m1, d_dig, d_hits, max_hits, k_one);
            }
        }
    } else if constexpr (MODE_ILP == 4) {
        const uint32_t stride2 = stride + stride;
        const uint32_t n_start = start_nonce + tid_global;
        const uint32_t n_end = n_start + (uint32_t)ITERS * stride;
        for (uint32_t n0 = n_start; n0 != n_end; n0 += stride2) {
            uint32_t k0[8], a0 = 0u, b0 = 0u;
            if constexpr (HDR_FOLD) d_b3_header_key_fma_v5(n0, k0, k_one); else d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one);
            const bool keepa = d_chacha8_r47<CW_OPT, SBASE_IMAD, SUB_IMAD, DEFER_RM>(k0, N, s_ap1, s_base, a0, b0, k_one, k_mul);
            d_push_r47<Q_MODE, EVAL_MODE, WQ_PIN, WEVAL_UNIF, DEFER_RM, TKT_R6_TRIM, Q32_NO_TAIL_SYNC, WQ_LANE_HOIST, M2M1_HOIST, LDG_FIRST, NO_MASK_BRA>(keepa, n0, k0, a0, b0, lane, w_head, w_cnt, eval_acc, wq_base, wq_k0, wq_k1, wq_nm, lane_a16, lane_a8, M, m2m1, d_dig, d_hits, max_hits, k_one);
            const uint32_t n1 = n0 + stride;
            uint32_t k1[8], a1 = 0u, b1 = 0u;
            if constexpr (HDR_FOLD) d_b3_header_key_fma_v5(n1, k1, k_one); else d_b3_header_key_fma_v4(c_pre_v4, n1, k1, k_one);
            const bool keepb = d_chacha8_r47<CW_OPT, SBASE_IMAD, SUB_IMAD, DEFER_RM>(k1, N, s_ap1, s_base, a1, b1, k_one, k_mul);
            d_push_r47<Q_MODE, EVAL_MODE, WQ_PIN, WEVAL_UNIF, DEFER_RM, TKT_R6_TRIM, Q32_NO_TAIL_SYNC, WQ_LANE_HOIST, M2M1_HOIST, LDG_FIRST, NO_MASK_BRA>(keepb, n1, k1, a1, b1, lane, w_head, w_cnt, eval_acc, wq_base, wq_k0, wq_k1, wq_nm, lane_a16, lane_a8, M, m2m1, d_dig, d_hits, max_hits, k_one);
        }
    } else {
        if constexpr (NO_LOOP_CTR) {
            const uint32_t n_start = start_nonce + tid_global;
            const uint32_t n_end = n_start + (uint32_t)ITERS * stride;
            for (uint32_t n0 = n_start; n0 != n_end; n0 += stride) {
                uint32_t k0[8];
                if constexpr (HDR_FOLD) d_b3_header_key_fma_v5(n0, k0, k_one);
                else d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one);
                uint32_t a0 = 0u, b0 = 0u;
                const bool keepa = d_chacha8_r47<CW_OPT, SBASE_IMAD, SUB_IMAD, DEFER_RM>(k0, N, s_ap1, s_base, a0, b0, k_one, k_mul);
                d_push_r47<Q_MODE, EVAL_MODE, WQ_PIN, WEVAL_UNIF, DEFER_RM, TKT_R6_TRIM, Q32_NO_TAIL_SYNC, WQ_LANE_HOIST, M2M1_HOIST, LDG_FIRST, NO_MASK_BRA>(keepa, n0, k0, a0, b0, lane, w_head, w_cnt, eval_acc, wq_base, wq_k0, wq_k1, wq_nm, lane_a16, lane_a8, M, m2m1, d_dig, d_hits, max_hits, k_one);
            }
        } else {
            uint32_t n_run = start_nonce + tid_global;
            for (int it = 0; it < ITERS; ++it) {
                const uint32_t n0 = NONCE_INC ? n_run : (start_nonce + tid_global + (uint32_t)it * stride);
                if constexpr (NONCE_INC) n_run += stride;
                uint32_t k0[8];
                if constexpr (HDR_FOLD) d_b3_header_key_fma_v5(n0, k0, k_one);
                else d_b3_header_key_fma_v4(c_pre_v4, n0, k0, k_one);
                uint32_t a0 = 0u, b0 = 0u;
                const bool keepa = d_chacha8_r47<CW_OPT, SBASE_IMAD, SUB_IMAD, DEFER_RM>(k0, N, s_ap1, s_base, a0, b0, k_one, k_mul);
                d_push_r47<Q_MODE, EVAL_MODE, WQ_PIN, WEVAL_UNIF, DEFER_RM, TKT_R6_TRIM, Q32_NO_TAIL_SYNC, WQ_LANE_HOIST, M2M1_HOIST, LDG_FIRST, NO_MASK_BRA>(keepa, n0, k0, a0, b0, lane, w_head, w_cnt, eval_acc, wq_base, wq_k0, wq_k1, wq_nm, lane_a16, lane_a8, M, m2m1, d_dig, d_hits, max_hits, k_one);
            }
        }
    }
    if constexpr (Q32_NO_TAIL_SYNC && Q_MODE == 2) __syncwarp();
    if (lane < w_cnt) {
        const int tail_slot = (Q_MODE >= 1) ? lane : ((w_head + lane) & 63);
        d_eval_slot_r47<Q_MODE, EVAL_MODE, WQ_PIN, TKT_R6_TRIM, WQ_LANE_HOIST, M2M1_HOIST, LDG_FIRST>(tail_slot, wq_base, wq_k0, wq_k1, wq_nm, lane_a16, lane_a8, M, m2m1, d_dig, d_hits, max_hits, k_one);
    }
    if constexpr (!WEVAL_UNIF) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) eval_acc += __shfl_xor_sync(0xFFFFFFFFu, eval_acc, off);
    }
    if (lane == 0 && eval_acc) atomicAdd(d_eval_cnt, eval_acc);
}

struct TessEngine {
    int gpu_id = 0;
    uint32_t N = 0;
    uint32_t act_words = 0;
    std::vector<uint8_t> vals; // N * 784
    std::vector<uint8_t> labs; // N
    uint32_t h_D0[8] = {0};

    // CPU staged model (protected by mu so background thread can prepare while Pearl runs)
    std::mutex mu;
    StagedModel staged;

    // Currently active GPU model (snapshot mutex protects background verifier thread)
    mutable std::mutex model_snap_mu;
    bool gpu_valid = false;
    uint8_t gpu_weights_hash[32] = {0};
    neb2_model gpu_model; // kept for CPU verification before submit!
    uint32_t gpu_M = 0;

    // Persistent GPU allocations (allocated ONCE at startup!)
    uint8_t  *d_ds_vals = nullptr;
    uint8_t  *d_ds_labs = nullptr;
    int8_t   *d_model_w = nullptr;
    uint32_t *d_active_cnt = nullptr;
    uint32_t *d_act_bits = nullptr;
    uint16_t *d_aid = nullptr;
    uint8_t  *d_act_bytes = nullptr;
    uint16_t *d_aid_p1 = nullptr;
    uint32_t *d_dig_buf = nullptr;
    uint32_t *d_single = nullptr;
    uint32_t *d_d5m = nullptr;
    int8_t   *d_l5d = nullptr;
    uint32_t *d_l5in_p4 = nullptr;
    uint32_t *d_cl6m = nullptr;
    int16_t  *d_cl6g = nullptr;
    uint32_t *d_pair = nullptr;
    PairJob  *d_q2 = nullptr;
    uint32_t *d_q2_cnt = nullptr;
    uint32_t *d_hits = nullptr;
    uint32_t *h_hits_pinned = nullptr;
    uint32_t *h_cnt_pinned = nullptr;
    uint32_t *d_eval_slot[2] = {nullptr, nullptr};
    uint32_t *d_hits_slot[2] = {nullptr, nullptr};
    uint32_t *h_cnt_slot[2]  = {nullptr, nullptr};
    uint32_t *h_hits_slot[2] = {nullptr, nullptr};
    uint32_t *h_abort_pinned = nullptr;
    volatile uint32_t *d_abort = nullptr;
    cudaEvent_t batch_done[2] = {nullptr, nullptr};
    cudaStream_t stream = nullptr;
    size_t l2_pin_cap = 0;
    size_t l2_max_win = 0;
    bool l2_pinned = false;
    enum ArchProfile { PROF_SM86_SCALAR = 0, PROF_SM89_VEC128 = 1, PROF_SM120_BLK384 = 2 };
    int sm_major = 0;
    int sm_minor = 0;
    int sm_count = 0;
    ArchProfile profile = PROF_SM86_SCALAR;
    uint32_t persist_blocks = 1;
    uint32_t active_tpb = 256;
    uint32_t active_iters = 512;
    size_t   active_wsmem = 36864u;
    int      active_max_blk = 2;
};

static uint32_t get_le32_host(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1]<<8) | ((uint32_t)p[2]<<16) | ((uint32_t)p[3]<<24);
}

struct DsCtx { const uint8_t *vals, *labs; };
static int ds_get_cb(void *ctx, uint32_t idx, uint8_t *x) {
    DsCtx *c = (DsCtx*)ctx;
    memcpy(x, c->vals + (size_t)idx * 784, 784);
    return (int)c->labs[idx];
}

TessEngine* tess_create(const char *dataset_path, int gpu_id) {
    TessEngine *e = new TessEngine();
    e->gpu_id = gpu_id;

    // Load Slot 1 (TESS) from NMDS dataset file
    FILE *f = fopen(dataset_path, "rb");
    if (!f) { perror(dataset_path); delete e; return nullptr; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf(sz);
    if ((long)fread(buf.data(), 1, sz, f) != sz) { fclose(f); delete e; return nullptr; }
    fclose(f);
    if (sz < 8 || memcmp(buf.data(), "NMDS", 4) != 0) {
        fprintf(stderr, "[TESS] Invalid NMDS file: %s\n", dataset_path);
        delete e; return nullptr;
    }
    uint32_t nds = get_le32_host(buf.data() + 4);
    if (nds < 2) { fprintf(stderr, "[TESS] Expected >= 2 datasets\n"); delete e; return nullptr; }

    size_t off = 8;
    for (uint32_t d = 0; d < 2; ++d) {
        uint32_t n = get_le32_host(buf.data() + off + 8);
        off += 12;
        if (d == 1) {
            e->N = n;
            e->act_words = (n + 31u) >> 5;
            e->vals.resize((size_t)n * 784);
            e->labs.resize(n);
            for (uint32_t i = 0; i < n; ++i) {
                memcpy(e->vals.data() + (size_t)i * 784, buf.data() + off + (size_t)i * 785, 784);
                e->labs[i] = buf[off + (size_t)i * 785 + 784];
            }
        }
        off += (size_t)n * 785;
    }
    if (e->N == 0 || e->N > MAX_N_TESS) {
        fprintf(stderr, "[TESS] Unexpected N=%u\n", e->N);
        delete e; return nullptr;
    }

    // Precompute constant D0 for KEP1
    const neb2_arch *A = neb2_arch_get(NEB2_KEP1);
    for (int l = 0; l < A->nlayers; ++l) {
        uint32_t base = 7919u * (uint32_t)(l + 1);
        for (int j = 0; j < A->l[l].nw; ++j) e->h_D0[j & 7] += (uint32_t)j + base;
    }

    // Initialize CUDA device & pre-allocate ALL VRAM ONCE (zero malloc during mining!)
    CK(cudaSetDevice(gpu_id));
    if (cudaSetDeviceFlags(cudaDeviceMapHost) != cudaSuccess) cudaGetLastError();
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, gpu_id));
    if (prop.persistingL2CacheMaxSize > 0) {
        size_t cap = std::min<size_t>((size_t)prop.persistingL2CacheMaxSize, 36ull * 1024ull * 1024ull);
        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, cap) == cudaSuccess) {
            e->l2_pin_cap = cap;
            e->l2_max_win = (size_t)prop.accessPolicyMaxWindowSize;
        } else {
            cudaGetLastError();
        }
    }
    int low_p = 0, high_p = 0;
    if (cudaDeviceGetStreamPriorityRange(&low_p, &high_p) == cudaSuccess && high_p != low_p) {
        CK(cudaStreamCreateWithPriority(&e->stream, cudaStreamNonBlocking, high_p));
    } else {
        cudaGetLastError();
        CK(cudaStreamCreate(&e->stream));
    }
    CK(cudaMalloc(&e->d_ds_vals,  (size_t)e->N * 784u));
    CK(cudaMalloc(&e->d_ds_labs,  (size_t)e->N));
    CK(cudaMalloc(&e->d_model_w,  26000));
    CK(cudaMalloc(&e->d_active_cnt, sizeof(uint32_t)));
    CK(cudaMemcpy(e->d_ds_vals, e->vals.data(), (size_t)e->N * 784u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(e->d_ds_labs, e->labs.data(), (size_t)e->N, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&e->d_act_bits, MAX_N_TESS / 8u));
    CK(cudaMalloc(&e->d_aid,      MAX_N_TESS * sizeof(uint16_t)));
    CK(cudaMalloc(&e->d_act_bytes, MAX_N_TESS));
    CK(cudaMalloc(&e->d_aid_p1,   MAX_N_TESS * sizeof(uint16_t)));
    CK(cudaMalloc(&e->d_dig_buf,  (size_t)((1ull + MAX_M_TESS + MAX_PAIRS_TESS) * 32ull)));
    e->d_single = e->d_dig_buf + 8u;
    e->d_pair   = e->d_dig_buf + (size_t)(1u + MAX_M_TESS) * 8u;
    CK(cudaMalloc(&e->d_d5m,      (size_t)MAX_M_TESS * sizeof(uint32_t)));
    CK(cudaMalloc(&e->d_l5d,      (size_t)MAX_M_TESS * 32u * sizeof(int8_t)));
    CK(cudaMalloc(&e->d_l5in_p4,  (size_t)MAX_M_TESS * 192u * sizeof(uint32_t)));
    CK(cudaMalloc(&e->d_cl6m,     (size_t)MAX_M_TESS * 45u * sizeof(uint32_t)));
    CK(cudaMalloc(&e->d_cl6g,     (size_t)MAX_M_TESS * 1424u * sizeof(int16_t)));
    CK(cudaMalloc(&e->d_q2,       (size_t)Q2_CAP_TESS * sizeof(PairJob)));
    CK(cudaMalloc(&e->d_q2_cnt,   sizeof(uint32_t)));
    CK(cudaMalloc(&e->d_hits,     (MAX_HITS_TESS + 1u) * sizeof(uint32_t)));
    CK(cudaMallocHost(&e->h_hits_pinned, (MAX_HITS_TESS + 1u) * sizeof(uint32_t)));
    CK(cudaMallocHost(&e->h_cnt_pinned,  sizeof(uint32_t)));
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
    for (int s = 0; s < 2; ++s) {
        CK(cudaMalloc(&e->d_eval_slot[s], sizeof(uint32_t)));
        CK(cudaMalloc(&e->d_hits_slot[s], (MAX_HITS_TESS + 1u) * sizeof(uint32_t)));
        CK(cudaMallocHost(&e->h_cnt_slot[s], sizeof(uint32_t)));
        CK(cudaMallocHost(&e->h_hits_slot[s], (MAX_HITS_TESS + 1u) * sizeof(uint32_t)));
        CK(cudaEventCreateWithFlags(&e->batch_done[s], cudaEventDisableTiming));
    }
    e->sm_major = prop.major;
    e->sm_minor = prop.minor;
    e->sm_count = prop.multiProcessorCount;
    const char *prof_name = "SM_V30_BASE";
    int max_blk = 2;
    if (prop.major == 8 && prop.minor == 9) {
        e->profile = TessEngine::PROF_SM89_VEC128;
        e->active_iters = 8192u;
        if (e->N <= 7168u) {
            e->active_tpb = 1024u;
            e->active_wsmem = (896u + 32u * 80u) * sizeof(uint4); // 55,296 B -> 1 blk/SM (1024 thr/SM, Q32V2)
            prof_name = "SM89_V30";
            auto kern = k_mine_tess_r45<1024, 8192, 1, true, 1, 2, 896, 2, 1, true, true, true, true, false, true, true, true, true, true>;
            if (cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 50) != cudaSuccess) cudaGetLastError();
            if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)e->active_wsmem) != cudaSuccess) cudaGetLastError();
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blk, kern, 1024, e->active_wsmem);
        } else {
            e->active_tpb = 384u;
            e->active_wsmem = (1024u + 12u * 160u) * sizeof(uint4); // 47,104 B fallback (N > 7168u)
            prof_name = "SM89_V30_FB";
            auto kern = k_mine_tess_r40<384, 8192, 2, true, 1, 0, 1024, 2, 1, true, true, true, true, false, true>;
            if (cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess) cudaGetLastError();
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blk, kern, 384, e->active_wsmem);
        }
    } else if (prop.major >= 10) {
        e->profile = TessEngine::PROF_SM120_BLK384;
        if (e->N <= 7168u) {
            e->active_tpb = 512u;
            e->active_iters = 4096u;
            e->active_wsmem = (896u + 16u * 80u) * sizeof(uint4); // 34,816 B -> 2 blk/SM (69,632 B)
            prof_name = "SM120_V30";
            auto kern = k_mine_tess_r45<512, 4096, 2, false, 0, 2, 896, 9, 2, true, true, false, false, false, false, true, true, true, true>;
            if (cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess) cudaGetLastError();
            if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)e->active_wsmem) != cudaSuccess) cudaGetLastError();
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blk, kern, 512, e->active_wsmem);
        } else {
            e->active_tpb = 384u;
            e->active_iters = 1024u;
            e->active_wsmem = (1024u + 12u * 160u) * sizeof(uint4); // 47,104 B
            prof_name = "SM120_V30_FB";
            auto kern = k_mine_tess_r29<384, 1024, 2, 3, false, true, false, 0, false>;
            if (cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess) cudaGetLastError();
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blk, kern, 384, e->active_wsmem);
        }
    } else {
        e->profile = TessEngine::PROF_SM86_SCALAR;
        e->active_tpb = 384u;
        e->active_wsmem = (1024u + 12u * 160u) * sizeof(uint4); // 47,104 B
        if (e->sm_major == 7) {
            e->active_iters = 8192u;
            if (e->N <= 7168u) {
                e->active_tpb = 768u;
                e->active_wsmem = (896u + 24u * 80u) * sizeof(uint4); // 45,056 B -> 1 blk/SM (768 thr/SM, Q32V2)
                prof_name = "SM75_V30";
                auto kern = k_mine_tess_r47<768, 8192, 1, true, 0, 2, 896, 10, 1, true, true, true, true, false, true, true, true, true, true, true, false, false>;
                if (cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess) cudaGetLastError();
                if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)e->active_wsmem) != cudaSuccess) cudaGetLastError();
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blk, kern, 768, e->active_wsmem);
            } else {
                prof_name = "SM75_V30_FB";
                auto kern = k_mine_tess_r37<384, 8192, 1, true, 0, 0, 1024, 5, 1>;
                if (cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess) cudaGetLastError();
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blk, kern, 384, e->active_wsmem);
            }
        } else {
            if (e->N <= 7168u) {
                e->active_tpb = 1024u;
                e->active_iters = 8192u;
                e->active_wsmem = (896u + 32u * 80u) * sizeof(uint4); // 55,296 B -> 1 blk/SM (1024 thr/SM, Q32V2)
                prof_name = "SM86_V30";
                auto kern = k_mine_tess_r47<1024, 8192, 1, true, 1, 2, 896, 1, 1, false, true, true, true, false, true, true, true, true, true, true, false, false>;
                if (cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 50) != cudaSuccess) cudaGetLastError();
                if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)e->active_wsmem) != cudaSuccess) cudaGetLastError();
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blk, kern, 1024, e->active_wsmem);
            } else {
                e->active_iters = 4096u;
                prof_name = "SM86_V30_FB";
                auto kern = k_mine_tess_r40<384, 4096, 2, true, 1, 0, 1024, 1, 1, false, true, false, true, false, true>;
                if (cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess) cudaGetLastError();
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blk, kern, 384, e->active_wsmem);
            }
        }
    }
    e->active_max_blk = std::max(1, max_blk);
    e->persist_blocks = (uint32_t)prop.multiProcessorCount * (uint32_t)e->active_max_blk;
    CK(cudaMemcpyToSymbol(c_D0, e->h_D0, 32));
    CK(cudaMemcpy(e->d_dig_buf, e->h_D0, 32, cudaMemcpyHostToDevice));

    printf("[NEB] Engine v3.0.0 ready: N=%u, VRAM=%.1f MB (MAX_M=%u) | GPU=%s SMs=%d sm_%d%d profile=%s blk/SM=%d grid=%u smem=%zuB L2=%.1f MB\n",
           e->N, (double)(MAX_PAIRS_TESS * 32ull + (size_t)Q2_CAP_TESS * sizeof(PairJob)) / (1024.0*1024.0), MAX_M_TESS,
           prop.name, prop.multiProcessorCount, e->sm_major, e->sm_minor, prof_name,
           e->active_max_blk, e->persist_blocks, e->active_wsmem,
           prop.l2CacheSize / (1024.0 * 1024.0));
    fflush(stdout);
    return e;
}


void tess_destroy(TessEngine *e) {
    if (!e) return;
    cudaSetDevice(e->gpu_id);
    cudaFree(e->d_ds_vals); cudaFree(e->d_ds_labs); cudaFree(e->d_model_w); cudaFree(e->d_active_cnt);
    cudaFree(e->d_act_bits); cudaFree(e->d_aid); cudaFree(e->d_act_bytes); cudaFree(e->d_aid_p1); cudaFree(e->d_dig_buf);
    cudaFree(e->d_d5m); cudaFree(e->d_l5d); cudaFree(e->d_l5in_p4);
    cudaFree(e->d_cl6m); cudaFree(e->d_cl6g);
    cudaFree(e->d_q2); cudaFree(e->d_q2_cnt); cudaFree(e->d_hits);
    cudaFreeHost(e->h_hits_pinned); cudaFreeHost(e->h_cnt_pinned);
    if (e->h_abort_pinned) cudaFreeHost(e->h_abort_pinned);
    for (int s = 0; s < 2; ++s) {
        if (e->d_eval_slot[s]) cudaFree(e->d_eval_slot[s]);
        if (e->d_hits_slot[s]) cudaFree(e->d_hits_slot[s]);
        if (e->h_cnt_slot[s])  cudaFreeHost(e->h_cnt_slot[s]);
        if (e->h_hits_slot[s]) cudaFreeHost(e->h_hits_slot[s]);
        if (e->batch_done[s])  cudaEventDestroy(e->batch_done[s]);
    }
    cudaStreamDestroy(e->stream);
    delete e;
}

double tess_prepare_model_cpu(
    TessEngine *e,
    const uint8_t packed_weights[13000],
    const uint8_t weights_hash[32],
    int nthreads,
    uint32_t *out_M,
    double *out_keep_k2_pct)
{
    auto t0 = std::chrono::steady_clock::now();
    const neb2_arch *A = neb2_arch_get(NEB2_KEP1);

    StagedModel tmp;
    memset(&tmp.model, 0, sizeof(tmp.model));
    tmp.model.arch = NEB2_KEP1;
    for (int j = 0; j < 13000; ++j) {
        uint8_t b = packed_weights[j];
        tmp.model.w[2 * j]     = (int8_t)(((b & 15) ^ 8) - 8);
        tmp.model.w[2 * j + 1] = (int8_t)((((b >> 4) & 15) ^ 8) - 8);
    }
    uint8_t wh[32], rh[32];
    neb2_model_hashes(&tmp.model, wh, rh);
    if (memcmp(wh, weights_hash, 32) != 0) {
        fprintf(stderr, "[TESS] ERROR: weights_hash mismatch!\n");
        return -1.0;
    }
    memcpy(tmp.weights_hash, weights_hash, 32);

    const uint32_t N = e->N;
    std::vector<uint8_t> is_nz(N, 0);
    std::vector<std::vector<int32_t>> all_g(N);
    std::vector<std::vector<int8_t>> all_fac(N);

    unsigned nthr = (nthreads > 0) ? (unsigned)nthreads : std::min(32u, std::max(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> ths;
    ths.reserve(nthr);
    for (unsigned t = 0; t < nthr; ++t) {
        ths.emplace_back([&, t]() {
            int32_t g[26000];
            int8_t fac[2 * 26000];
            for (uint32_t i = t; i < N; i += nthr) {
                neb2_sample_grad(&tmp.model, e->vals.data() + (size_t)i * 784, e->labs[i], g, fac);
                bool nz = false;
                for (int k = 0; k < 26000; ++k) if (g[k] != 0) { nz = true; break; }
                if (nz) {
                    is_nz[i] = 1;
                    all_g[i].assign(g, g + 26000);
                    all_fac[i].assign(fac, fac + 800);
                }
            }
        });
    }
    for (auto &th : ths) th.join();

    tmp.act_bits.assign(e->act_words, 0u);
    tmp.aid.assign(N, 0xFFFFu);
    uint32_t M = 0;
    for (uint32_t i = 0; i < N; ++i) if (is_nz[i]) M++;
    if (M > MAX_M_TESS) {
        fprintf(stderr, "[TESS] ERROR: M=%u exceeds MAX_M_TESS=%u\n", M, MAX_M_TESS);
        return -2.0;
    }
    tmp.single.reserve((size_t)M * 8u);
    tmp.d5m.reserve(M);
    tmp.l5d.reserve((size_t)M * 32u);
    tmp.l5in_p4.reserve((size_t)M * 192u);
    tmp.cl6m.reserve((size_t)M * 45u);
    tmp.cl6g.reserve((size_t)M * 1424u);

    uint32_t cur = 0;
    for (uint32_t i = 0; i < N; ++i) {
        if (!is_nz[i]) continue;
        tmp.act_bits[i >> 5] |= (1u << (i & 31u));
        tmp.aid[i] = (uint16_t)cur++;
        const int32_t *g = all_g[i].data();
        const int8_t *f = all_fac[i].data();
        uint32_t Ds[8] = {0};
        for (int l = 0; l < A->nlayers; ++l) {
            uint32_t base = 7919u * (uint32_t)(l + 1);
            int off = A->l[l].w_off;
            for (int j = 0; j < A->l[l].nw; ++j)
                Ds[j & 7] += (uint32_t)neb_clip256(g[off + j]) ^ ((uint32_t)j + base);
        }
        for (int k = 0; k < 8; ++k) tmp.single.push_back(Ds[k]);
        uint32_t dm = 0u;
        for (int o = 0; o < 32; ++o) { tmp.l5d.push_back(f[o]); if (f[o]) dm |= (1u << o); }
        tmp.d5m.push_back(dm);
        for (int grp = 0; grp < 6; ++grp) {
            for (int ln = 0; ln < 32; ++ln) {
                int qb = 32 + grp * 128 + ln;
                uint32_t p4 = ((uint32_t)(uint8_t)f[qb])
                            | ((uint32_t)(uint8_t)f[qb + 32] << 8)
                            | ((uint32_t)(uint8_t)f[qb + 64] << 16)
                            | ((uint32_t)(uint8_t)f[qb + 96] << 24);
                tmp.l5in_p4.push_back(p4);
            }
        }
        uint32_t cm[45] = {0};
        for (int c = 0; c < 1424; ++c) {
            int gidx = (c < 1360) ? c : (25936 + (c - 1360));
            int32_t gv = g[gidx];
            tmp.cl6g.push_back((int16_t)gv);
            if (gv != 0) cm[c >> 5] |= (1u << (c & 31));
        }
        for (int w = 0; w < 45; ++w) tmp.cl6m.push_back(cm[w]);
        std::vector<int32_t>().swap(all_g[i]);
        std::vector<int8_t>().swap(all_fac[i]);
    }

    double p = (double)M / (double)N;
    double q = 1.0 - p;
    double keep2 = (pow(q, 16) + 16.0 * p * pow(q, 15) + 120.0 * p * p * pow(q, 14)) * 100.0;
    tmp.M = M;
    tmp.keep_k2_pct = keep2;
    tmp.valid = true;

    {
        std::lock_guard<std::mutex> lk(e->mu);
        e->staged = std::move(tmp);
    }

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (out_M) *out_M = M;
    if (out_keep_k2_pct) *out_keep_k2_pct = keep2;
    return ms;
}

bool tess_has_staged_model(const TessEngine *e, const uint8_t weights_hash[32]) {
    std::lock_guard<std::mutex> lk(const_cast<TessEngine*>(e)->mu);
    return e->staged.valid && memcmp(e->staged.weights_hash, weights_hash, 32) == 0;
}

bool tess_has_gpu_model(const TessEngine *e, const uint8_t weights_hash[32]) {
    return e->gpu_valid && memcmp(e->gpu_weights_hash, weights_hash, 32) == 0;
}

static void tess_pin_dig_l2(TessEngine *e, uint32_t M) {
    if (!e || e->l2_pin_cap == 0 || e->l2_max_win == 0 || M == 0) return;
    size_t dig_bytes = (size_t)(1ull + M + ((uint64_t)M * (M - 1ull)) / 2ull) * 32ull;
    size_t pin_bytes = std::min(dig_bytes, std::min(e->l2_pin_cap, e->l2_max_win));
    if (pin_bytes == 0) return;
    cudaStreamAttrValue win{};
    win.accessPolicyWindow.base_ptr = e->d_dig_buf;
    win.accessPolicyWindow.num_bytes = pin_bytes;
    win.accessPolicyWindow.hitRatio = 1.0f;
    win.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    win.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    if (cudaStreamSetAttribute(e->stream, cudaStreamAttributeAccessPolicyWindow, &win) == cudaSuccess) {
        e->l2_pinned = true;
    } else {
        cudaGetLastError();
    }
}


double tess_build_model_gpu_direct(
    TessEngine *e,
    const uint8_t packed_weights[13000],
    const uint8_t weights_hash[32],
    uint32_t *out_M,
    double *out_keep_k2_pct)
{
    auto t0 = std::chrono::steady_clock::now();
    if (!e) return -1.0;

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
        fprintf(stderr, "[TESS] ERROR: weights_hash mismatch!\n");
        return -1.0;
    }

    if (e->gpu_valid && memcmp(e->gpu_weights_hash, weights_hash, 32) == 0) {
        double p = (double)e->gpu_M / (double)e->N;
        double q = 1.0 - p;
        double keep2 = (pow(q, 16) + 16.0 * p * pow(q, 15) + 120.0 * p * p * pow(q, 14)) * 100.0;
        if (out_M) *out_M = e->gpu_M;
        if (out_keep_k2_pct) *out_keep_k2_pct = keep2;
        return 0.0;
    }

    CK(cudaSetDevice(e->gpu_id));
    CK(cudaMemcpyAsync(e->d_model_w, mod.w, 26000, cudaMemcpyHostToDevice, e->stream));
    CK(cudaMemsetAsync(e->d_active_cnt, 0, sizeof(uint32_t), e->stream));
    CK(cudaMemsetAsync(e->d_act_bits, 0, e->act_words * 4u, e->stream));
    CK(cudaMemsetAsync(e->d_aid, 0xFF, (size_t)e->N * sizeof(uint16_t), e->stream));

    k_sample_grad_kep1<<<e->N, 256, 0, e->stream>>>(
        e->N, MAX_M_TESS, e->d_ds_vals, e->d_ds_labs, e->d_model_w,
        e->d_active_cnt, e->d_act_bits, e->d_aid, e->d_single,
        e->d_d5m, e->d_l5d, e->d_l5in_p4, e->d_cl6m, e->d_cl6g);

    uint32_t M = 0;
    CK(cudaMemcpyAsync(e->h_cnt_pinned, e->d_active_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream));
    CK(cudaStreamSynchronize(e->stream));
    M = *e->h_cnt_pinned;
    if (M == 0 || M > MAX_M_TESS) {
        fprintf(stderr, "[TESS] ERROR: GPU M=%u out of range (MAX_M=%u)\n", M, MAX_M_TESS);
        return -2.0;
    }

    dim3 bgrid((M + 7u) / 8u, M);
    k_build_d_pair<<<bgrid, 256, 0, e->stream>>>(
        M, e->d_single, e->d_d5m, e->d_l5d, e->d_l5in_p4, e->d_cl6m, e->d_cl6g, e->d_pair);
    k_build_lookup_tables<<<(e->N + 255u) / 256u, 256, 0, e->stream>>>(
        e->N, e->d_act_bits, e->d_aid, e->d_act_bytes, e->d_aid_p1);

    tess_pin_dig_l2(e, M);

    {
        std::lock_guard<std::mutex> lk(e->model_snap_mu);
        memcpy(e->gpu_weights_hash, weights_hash, 32);
        e->gpu_model = mod;
        e->gpu_M = M;
        e->gpu_valid = true;
    }

    double p = (double)M / (double)e->N;
    double q = 1.0 - p;
    double keep2 = (pow(q, 16) + 16.0 * p * pow(q, 15) + 120.0 * p * p * pow(q, 14)) * 100.0;
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (out_M) *out_M = M;
    if (out_keep_k2_pct) *out_keep_k2_pct = keep2;
    return ms;
}

double tess_upload_and_build_gpu(TessEngine *e) {
    auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(e->mu);
    if (!e->staged.valid) return -1.0;
    if (e->gpu_valid && memcmp(e->gpu_weights_hash, e->staged.weights_hash, 32) == 0) {
        return 0.0; // Already built on GPU!
    }

    CK(cudaSetDevice(e->gpu_id));
    const StagedModel &s = e->staged;
    CK(cudaMemcpyAsync(e->d_act_bits, s.act_bits.data(), s.act_bits.size() * 4, cudaMemcpyHostToDevice, e->stream));
    CK(cudaMemcpyAsync(e->d_aid,      s.aid.data(),      s.aid.size() * 2,      cudaMemcpyHostToDevice, e->stream));
    CK(cudaMemcpyAsync(e->d_single,   s.single.data(),   s.single.size() * 4,   cudaMemcpyHostToDevice, e->stream));
    CK(cudaMemcpyAsync(e->d_d5m,      s.d5m.data(),      s.d5m.size() * 4,      cudaMemcpyHostToDevice, e->stream));
    CK(cudaMemcpyAsync(e->d_l5d,      s.l5d.data(),      s.l5d.size(),          cudaMemcpyHostToDevice, e->stream));
    CK(cudaMemcpyAsync(e->d_l5in_p4,  s.l5in_p4.data(),  s.l5in_p4.size() * 4,  cudaMemcpyHostToDevice, e->stream));
    CK(cudaMemcpyAsync(e->d_cl6m,     s.cl6m.data(),     s.cl6m.size() * 4,     cudaMemcpyHostToDevice, e->stream));
    CK(cudaMemcpyAsync(e->d_cl6g,     s.cl6g.data(),     s.cl6g.size() * 2,     cudaMemcpyHostToDevice, e->stream));

    dim3 bgrid((s.M + 7u) / 8u, s.M);
    k_build_d_pair<<<bgrid, 256, 0, e->stream>>>(
        s.M, e->d_single, e->d_d5m, e->d_l5d, e->d_l5in_p4, e->d_cl6m, e->d_cl6g, e->d_pair);
    k_build_lookup_tables<<<(e->N + 255u) / 256u, 256, 0, e->stream>>>(
        e->N, e->d_act_bits, e->d_aid, e->d_act_bytes, e->d_aid_p1);

    tess_pin_dig_l2(e, s.M);

    {
        std::lock_guard<std::mutex> lk(e->model_snap_mu);
        memcpy(e->gpu_weights_hash, s.weights_hash, 32);
        e->gpu_model = s.model;
        e->gpu_M = s.M;
        e->gpu_valid = true;
    }

    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void tess_set_job(TessEngine *e, const uint8_t header80[80], const uint8_t target_le[32]) {
    uint32_t h0[20];
    for (int i = 0; i < 20; ++i) h0[i] = get_le32_host(header80 + 4 * i);
    B3HeaderPre pre;
    neb_b3_header_prepare(h0, pre);
    uint32_t bound[8];
    for (int i = 0; i < 8; ++i) bound[i] = get_le32_host(target_le + 4 * i);
    B3HeaderPreV4 prev4;
    prev4.m0 = pre.m0; prev4.m1 = pre.m1; prev4.m2 = pre.m2;
    prev4.v0_r0=pre.v0_r0; prev4.v4_r0=pre.v4_r0; prev4.v8_r0=pre.v8_r0; prev4.v12_r0=pre.v12_r0;
    prev4.v2_r0=pre.v2_r0; prev4.v6_r0=pre.v6_r0; prev4.v10_r0=pre.v10_r0; prev4.v14_r0=pre.v14_r0;
    prev4.v3_r0=pre.v3_r0; prev4.v7_r0=pre.v7_r0; prev4.v11_r0=pre.v11_r0; prev4.v15_r0=pre.v15_r0;
    {
        uint32_t v1=pre.v1_init, v5=pre.v5_init, v9=pre.v9_init, v13=pre.v13_init;
        v1 = v1 + v5 + pre.m2; v13 = neb_rotr32(v13 ^ v1, 16);
        v9 = v9 + v13;         v5  = neb_rotr32(v5 ^ v9, 12);
        prev4.v1_h0=v1; prev4.v5_h0=v5; prev4.v9_h0=v9; prev4.v13_h0=v13;
    }
    B3HeaderPreV5 prev5{};
    prev5.m0 = pre.m0; prev5.m1 = pre.m1; prev5.m2 = pre.m2;
    prev5.v0_r0=pre.v0_r0; prev5.v4_r0=pre.v4_r0; prev5.v6_r0=pre.v6_r0; prev5.v8_r0=pre.v8_r0; prev5.v12_r0=pre.v12_r0;
    {
        uint32_t v1=pre.v1_init, v5=pre.v5_init, v9=pre.v9_init, v13=pre.v13_init;
        v1 = v1 + v5 + pre.m2; v13 = neb_rotr32(v13 ^ v1, 16);
        v9 = v9 + v13;         v5  = neb_rotr32(v5 ^ v9, 12);
        prev5.v1_5_sum = v1 + v5;
        prev5.v5_h0 = v5; prev5.v9_h0 = v9; prev5.v13_h0 = v13;
    }
    prev5.v2_7_sum = pre.v2_r0 + pre.v7_r0;
    prev5.v7_r0    = pre.v7_r0;
    prev5.v10_r0   = pre.v10_r0;
    prev5.v3_4_sum = pre.v3_r0 + pre.v4_r0;
    prev5.v11_r0   = pre.v11_r0;
    prev5.v14_d3   = neb_rotr32(pre.v14_r0 ^ prev5.v3_4_sum, 16);
    prev5.v15_r0   = pre.v15_r0;
    if (e->profile == TessEngine::PROF_SM120_BLK384 && e->active_tpb == 512u) {
        CK(cudaMemcpyToSymbolAsync(c_pre_v4, &prev4, sizeof(B3HeaderPreV4), 0, cudaMemcpyHostToDevice, e->stream));
    } else {
        CK(cudaMemcpyToSymbolAsync(c_pre_v4, &prev4, sizeof(B3HeaderPreV4), 0, cudaMemcpyHostToDevice, e->stream));
        CK(cudaMemcpyToSymbolAsync(c_pre_v5, &prev5, sizeof(B3HeaderPreV5), 0, cudaMemcpyHostToDevice, e->stream));
        CK(cudaMemcpyToSymbolAsync(c_pre, &pre, sizeof(B3HeaderPre), 0, cudaMemcpyHostToDevice, e->stream));
    }
    CK(cudaMemcpyToSymbolAsync(c_bound, bound, 32, 0, cudaMemcpyHostToDevice, e->stream));
}

uint64_t tess_launch_batch_async(TessEngine *e, int slot, uint32_t start_nonce, uint32_t count) {
    if (!e || !e->gpu_valid) return 0;
    slot &= 1;
    const uint32_t unit = e->active_tpb * e->active_iters;
    const uint32_t k_one = 1u;
    uint32_t blocks = (count > 0u && count <= 4u * 1024u * 1024u)
        ? std::max(1u, std::min(e->persist_blocks, (count + unit - 1u) / unit))
        : e->persist_blocks;
    uint64_t actual_nonces = (uint64_t)blocks * (uint64_t)unit;

    CK(cudaMemsetAsync(e->d_hits_slot[slot], 0, sizeof(uint32_t), e->stream));
    CK(cudaMemsetAsync(e->d_eval_slot[slot], 0, sizeof(uint32_t), e->stream));
    switch (e->profile) {
    case TessEngine::PROF_SM89_VEC128:
        if (e->N <= 7168u) {
            k_mine_tess_r45<1024, 8192, 1, true, 1, 2, 896, 2, 1, true, true, true, true, false, true, true, true, true, true><<<blocks, 1024, e->active_wsmem, e->stream>>>(
                e->N, e->gpu_M, start_nonce, e->d_aid_p1,
                e->d_dig_buf, e->d_eval_slot[slot], e->d_hits_slot[slot], MAX_HITS_TESS, k_one, 4096u, e->d_abort);
        } else {
            k_mine_tess_r40<384, 8192, 2, true, 1, 0, 1024, 2, 1, true, true, true, true, false, true><<<blocks, 384, e->active_wsmem, e->stream>>>(
                e->N, e->gpu_M, start_nonce, e->d_aid_p1,
                e->d_dig_buf, e->d_eval_slot[slot], e->d_hits_slot[slot], MAX_HITS_TESS, k_one, 4096u);
        }
        break;
    case TessEngine::PROF_SM120_BLK384:
        if (e->active_tpb == 512u) {
            k_mine_tess_r45<512, 4096, 2, false, 0, 2, 896, 9, 2, true, true, false, false, false, false, true, true, true, true><<<blocks, 512, e->active_wsmem, e->stream>>>(
                e->N, e->gpu_M, start_nonce, e->d_aid_p1,
                e->d_dig_buf, e->d_eval_slot[slot], e->d_hits_slot[slot], MAX_HITS_TESS, k_one, 4096u, e->d_abort);
        } else {
            k_mine_tess_r29<384, 1024, 2, 3, false, true, false, 0, false><<<blocks, 384, e->active_wsmem, e->stream>>>(
                e->N, e->gpu_M, start_nonce, e->d_aid_p1,
                e->d_single, e->d_pair, e->d_eval_slot[slot], e->d_hits_slot[slot], MAX_HITS_TESS, k_one, 4096u);
        }
        break;
    case TessEngine::PROF_SM86_SCALAR:
    default:
        if (e->sm_major >= 8) {
            if (e->N <= 7168u) {
                k_mine_tess_r47<1024, 8192, 1, true, 1, 2, 896, 1, 1, false, true, true, true, false, true, true, true, true, true, true, false, false><<<blocks, 1024, e->active_wsmem, e->stream>>>(
                    e->N, e->gpu_M, start_nonce, e->d_aid_p1,
                    e->d_dig_buf, e->d_eval_slot[slot], e->d_hits_slot[slot], MAX_HITS_TESS, k_one, 4096u);
            } else {
                k_mine_tess_r40<384, 4096, 2, true, 1, 0, 1024, 1, 1, false, true, false, true, false, true><<<blocks, 384, e->active_wsmem, e->stream>>>(
                    e->N, e->gpu_M, start_nonce, e->d_aid_p1,
                    e->d_dig_buf, e->d_eval_slot[slot], e->d_hits_slot[slot], MAX_HITS_TESS, k_one, 4096u);
            }
        } else if (e->N <= 7168u) {
            k_mine_tess_r47<768, 8192, 1, true, 0, 2, 896, 10, 1, true, true, true, true, false, true, true, true, true, true, true, false, false><<<blocks, 768, e->active_wsmem, e->stream>>>(
                e->N, e->gpu_M, start_nonce, e->d_aid_p1,
                e->d_dig_buf, e->d_eval_slot[slot], e->d_hits_slot[slot], MAX_HITS_TESS, k_one, 4096u);
        } else {
            k_mine_tess_r37<384, 8192, 1, true, 0, 0, 1024, 5, 1><<<blocks, 384, e->active_wsmem, e->stream>>>(
                e->N, e->gpu_M, start_nonce, e->d_aid_p1,
                e->d_dig_buf, e->d_eval_slot[slot], e->d_hits_slot[slot], MAX_HITS_TESS, k_one, 4096u);
        }
        break;
    }
    CK(cudaMemcpyAsync(e->h_cnt_slot[slot], e->d_eval_slot[slot], sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream));
    CK(cudaMemcpyAsync(e->h_hits_slot[slot], e->d_hits_slot[slot], (MAX_HITS_TESS + 1u) * sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream));
    CK(cudaEventRecord(e->batch_done[slot], e->stream));
    return actual_nonces;
}

void tess_collect_batch(TessEngine *e, int slot, std::vector<uint32_t> &hits_out, uint64_t *out_eval_k2) {
    hits_out.clear();
    if (!e) { if (out_eval_k2) *out_eval_k2 = 0; return; }
    slot &= 1;
    CK(cudaEventSynchronize(e->batch_done[slot]));
    if (out_eval_k2) *out_eval_k2 = (uint64_t)(*e->h_cnt_slot[slot]);
    uint32_t nh = e->h_hits_slot[slot][0];
    if (nh > MAX_HITS_TESS) nh = MAX_HITS_TESS;
    if (nh > 0) hits_out.assign(e->h_hits_slot[slot] + 1, e->h_hits_slot[slot] + 1 + nh);
}

uint64_t tess_mine_batch(
    TessEngine *e,
    uint32_t start_nonce,
    uint32_t count,
    int mode,
    std::vector<uint32_t> &hits_out,
    uint64_t *out_eval_k2)
{
    hits_out.clear();
    if (!e->gpu_valid) { if (out_eval_k2) *out_eval_k2 = 0; return 0; }
    if (mode == 0) {
        uint64_t scanned = tess_launch_batch_async(e, 0, start_nonce, count);
        tess_collect_batch(e, 0, hits_out, out_eval_k2);
        return scanned;
    }

    // MODE 1: DECOUPLED Stage 1 + Stage 2
    constexpr uint32_t ITERS = 64u;
    constexpr uint32_t TPB = 256u;
    constexpr uint32_t UNIT = TPB * ITERS;
    uint32_t blocks = (count + UNIT - 1u) / UNIT;
    if (blocks == 0) blocks = 1;
    uint64_t actual_nonces = (uint64_t)blocks * (uint64_t)UNIT;
    size_t smem = (size_t)e->act_words * 4u;

    CK(cudaMemsetAsync(e->d_hits, 0, sizeof(uint32_t), e->stream));
    CK(cudaMemsetAsync(e->d_q2_cnt, 0, sizeof(uint32_t), e->stream));
    k_scan_decoupled_k2<ITERS><<<blocks, TPB, smem, e->stream>>>(
        e->N, start_nonce, e->d_act_bits, e->d_aid, e->d_q2, e->d_q2_cnt, Q2_CAP_TESS);
    CK(cudaMemcpyAsync(e->h_cnt_pinned, e->d_q2_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream));
    CK(cudaStreamSynchronize(e->stream));
    uint32_t n2 = *e->h_cnt_pinned;
    if (n2 > Q2_CAP_TESS) n2 = Q2_CAP_TESS;
    if (out_eval_k2) *out_eval_k2 = (uint64_t)n2;
    if (n2 > 0) {
        k_eval_k012_decoupled<<<(n2 + 255u) / 256u, 256, 0, e->stream>>>(
            e->gpu_M, e->d_q2, n2, e->d_single, e->d_pair, e->d_hits, MAX_HITS_TESS);
    }
    CK(cudaMemcpyAsync(e->h_hits_pinned, e->d_hits, (MAX_HITS_TESS + 1u) * sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream));
    CK(cudaStreamSynchronize(e->stream));

    uint32_t nh = *e->h_hits_pinned;
    if (nh > MAX_HITS_TESS) nh = MAX_HITS_TESS;
    if (nh > 0) hits_out.assign(e->h_hits_pinned + 1, e->h_hits_pinned + 1 + nh);
    return actual_nonces;
}


bool tess_verify_parity(TessEngine *e_cpu, TessEngine *e_gpu) {
    if (!e_cpu || !e_gpu || !e_cpu->staged.valid || !e_gpu->gpu_valid) return false;
    const uint32_t N = e_cpu->N;
    const uint32_t M = e_cpu->staged.M;
    if (N != e_gpu->N || M != e_gpu->gpu_M) {
        fprintf(stderr, "[PARITY ERR] N/M mismatch (%u/%u vs %u/%u)\n", N, M, e_gpu->N, e_gpu->gpu_M);
        return false;
    }
    std::vector<uint32_t> g_bits(e_cpu->act_words);
    std::vector<uint16_t> g_aid(N);
    std::vector<uint32_t> g_single((size_t)M * 8u);
    std::vector<uint32_t> g_d5m(M);
    std::vector<int8_t>   g_l5d((size_t)M * 32u);
    std::vector<uint32_t> g_l5in((size_t)M * 192u);
    std::vector<uint32_t> g_cl6m((size_t)M * 45u);
    std::vector<int16_t>  g_cl6g((size_t)M * 1424u);

    CK(cudaSetDevice(e_gpu->gpu_id));
    CK(cudaMemcpy(g_bits.data(),   e_gpu->d_act_bits, e_cpu->act_words * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_aid.data(),    e_gpu->d_aid,      N * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_single.data(), e_gpu->d_single,   (size_t)M * 8u * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_d5m.data(),    e_gpu->d_d5m,      M * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_l5d.data(),    e_gpu->d_l5d,      (size_t)M * 32u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_l5in.data(),   e_gpu->d_l5in_p4,  (size_t)M * 192u * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_cl6m.data(),   e_gpu->d_cl6m,     (size_t)M * 45u * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_cl6g.data(),   e_gpu->d_cl6g,     (size_t)M * 1424u * 2u, cudaMemcpyDeviceToHost));

    const auto &c = e_cpu->staged;
    if (g_bits != c.act_bits) {
        fprintf(stderr, "[PARITY ERR] act_bits mismatch!\n");
        return false;
    }
    uint32_t mismatches = 0;
    for (uint32_t sid = 0; sid < N; ++sid) {
        uint16_t ca = c.aid[sid], ga = g_aid[sid];
        if ((ca == 0xFFFFu) != (ga == 0xFFFFu)) { mismatches++; continue; }
        if (ca == 0xFFFFu) continue;
        if (memcmp(&c.single[(size_t)ca * 8u], &g_single[(size_t)ga * 8u], 32) != 0) mismatches++;
        if (c.d5m[ca] != g_d5m[ga]) mismatches++;
        if (memcmp(&c.l5d[(size_t)ca * 32u], &g_l5d[(size_t)ga * 32u], 32) != 0) mismatches++;
        if (memcmp(&c.l5in_p4[(size_t)ca * 192u], &g_l5in[(size_t)ga * 192u], 192 * 4) != 0) mismatches++;
        if (memcmp(&c.cl6m[(size_t)ca * 45u], &g_cl6m[(size_t)ga * 45u], 45 * 4) != 0) mismatches++;
        if (memcmp(&c.cl6g[(size_t)ca * 1424u], &g_cl6g[(size_t)ga * 1424u], 1424 * 2) != 0) mismatches++;
    }
    printf("[PARITY] CPU vs GPU-Direct across N=%u, M=%u samples: mismatches=%u\n", N, M, mismatches);
    fflush(stdout);
    return mismatches == 0;
}

void tess_set_abort(TessEngine *e, uint32_t v) {
    if (!e || !e->h_abort_pinned) return;
    *(volatile uint32_t *)e->h_abort_pinned = v;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void tess_gpu_sync(TessEngine *e) {
    if (!e) return;
    CK(cudaStreamSynchronize(e->stream));
    if (e->l2_pinned) {
        cudaStreamAttrValue win{};
        win.accessPolicyWindow.num_bytes = 0;
        if (cudaStreamSetAttribute(e->stream, cudaStreamAttributeAccessPolicyWindow, &win) != cudaSuccess) {
            cudaGetLastError();
        }
        cudaCtxResetPersistingL2Cache();
        e->l2_pinned = false;
    }
}

bool tess_verify_cpu(
    const TessEngine *e,
    const uint8_t header80[80],
    uint32_t nonce,
    const uint8_t target_le[32],
    uint8_t ticket_out[32])
{
    if (!e || !e->gpu_valid) return false;
    uint8_t h[80];
    memcpy(h, header80, 80);
    h[76] = (uint8_t)(nonce & 0xFFu);
    h[77] = (uint8_t)((nonce >> 8) & 0xFFu);
    h[78] = (uint8_t)((nonce >> 16) & 0xFFu);
    h[79] = (uint8_t)((nonce >> 24) & 0xFFu);
    uint8_t key[32], dig[32], tkt[32];
    blake3_hash(h, 80, key);

    DsCtx ctx{e->vals.data(), e->labs.data()};
    neb2_dataset ds{e->N, ds_get_cb, &ctx};
    int32_t g[26000];
    neb2_share_eval(&e->gpu_model, &ds, key, g, dig, tkt, nullptr, nullptr);
    if (ticket_out) memcpy(ticket_out, tkt, 32);

    for (int i = 31; i >= 0; --i) {
        if (tkt[i] != target_le[i]) return tkt[i] < target_le[i];
    }
    return true;
}

bool tess_verify_cpu_snapshot(
    TessEngine *e,
    const uint8_t weights_hash[32],
    const uint8_t header80[80],
    uint32_t nonce,
    const uint8_t target_le[32],
    uint8_t ticket_out[32])
{
    if (!e) return false;
    neb2_model mod_copy;
    {
        std::lock_guard<std::mutex> lk(e->model_snap_mu);
        if (!e->gpu_valid || memcmp(e->gpu_weights_hash, weights_hash, 32) != 0) return false;
        mod_copy = e->gpu_model;
    }
    uint8_t h[80];
    memcpy(h, header80, 80);
    h[76] = (uint8_t)(nonce & 0xFFu);
    h[77] = (uint8_t)((nonce >> 8) & 0xFFu);
    h[78] = (uint8_t)((nonce >> 16) & 0xFFu);
    h[79] = (uint8_t)((nonce >> 24) & 0xFFu);
    uint8_t key[32], dig[32], tkt[32];
    blake3_hash(h, 80, key);

    DsCtx ctx{e->vals.data(), e->labs.data()};
    neb2_dataset ds{e->N, ds_get_cb, &ctx};
    int32_t g[26000];
    neb2_share_eval(&mod_copy, &ds, key, g, dig, tkt, nullptr, nullptr);
    if (ticket_out) memcpy(ticket_out, tkt, 32);

    for (int i = 31; i >= 0; --i) {
        if (tkt[i] != target_le[i]) return tkt[i] < target_le[i];
    }
    return true;
}

int tess_self_test_and_bench(TessEngine *e, double bench_sec) {
    if (!e || !e->gpu_valid) return -1;
    uint8_t hdr[80];
    for (int i = 0; i < 80; ++i) hdr[i] = (uint8_t)(i * 37 + 13);

    uint8_t tgt[32];
    memset(tgt, 0xFF, 32);
    tgt[31] = 0x00; tgt[30] = 0x0F;
    tess_set_job(e, hdr, tgt);

    std::vector<uint32_t> hits;
    uint64_t eval_k2 = 0;
    tess_mine_batch(e, 0, 2u * 1024u * 1024u, 0, hits, &eval_k2);
    int ok = 0, bad = 0;
    for (uint32_t nn : hits) {
        uint8_t tkt[32];
        if (tess_verify_cpu(e, hdr, nn, tgt, tkt)) ok++;
        else bad++;
    }
    const char *prof_str = (e->profile == TessEngine::PROF_SM89_VEC128)
        ? ((e->N <= 7168u) ? "SM89_V30" : "SM89_V30_FB")
        : ((e->profile == TessEngine::PROF_SM120_BLK384)
            ? ((e->active_tpb == 512u) ? "SM120_V30" : "SM120_V30_FB")
            : ((e->sm_major == 7)
                ? ((e->N <= 7168u) ? "SM75_V30" : "SM75_V30_FB")
                : ((e->N <= 7168u) ? "SM86_V30" : "SM86_V30_FB")));
    printf("[SELF-TEST v3.0-sm%d%d (%s grid=%u)] hits=%zu ok=%d bad=%d (eval_k2=%llu)\n",
           e->sm_major, e->sm_minor, prof_str, e->persist_blocks,
           hits.size(), ok, bad, (unsigned long long)eval_k2);
    if (bad > 0 || ok == 0) return -2;

    // Sustained double-buffered async pipeline benchmark
    memset(tgt, 0x00, 32);
    tess_set_job(e, hdr, tgt);
    const uint32_t batch = 64u * 1024u * 1024u;
    tess_mine_batch(e, 0, batch, 0, hits, &eval_k2); // warmup

    auto t0 = std::chrono::steady_clock::now();
    uint64_t tot_scan = 0, tot_eval = 0;
    uint32_t nonce = 0;
    int cur = 0;
    uint64_t sc0 = tess_launch_batch_async(e, cur, nonce, batch);
    nonce += (uint32_t)sc0;

    while (true) {
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (dt >= bench_sec) {
            uint64_t ek = 0;
            tess_collect_batch(e, cur, hits, &ek);
            tot_scan += sc0;
            tot_eval += ek;
            dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("[BENCH v3.0-sm%d%d-ASYNC (%s grid=%u blk=%d)] %.2fs | scan=%.2f MH/s | EFFECTIVE k<=2 = %.2f MH/s (keep=%.2f%%)\n",
                   e->sm_major, e->sm_minor, prof_str, e->persist_blocks, e->active_max_blk,
                   dt, (double)tot_scan / dt / 1e6, (double)tot_eval / dt / 1e6,
                   100.0 * (double)tot_eval / (double)tot_scan);
            break;
        }
        int nxt = cur ^ 1;
        uint64_t sc_nxt = tess_launch_batch_async(e, nxt, nonce, batch);
        nonce += (uint32_t)sc_nxt;
        uint64_t ek = 0;
        tess_collect_batch(e, cur, hits, &ek);
        tot_scan += sc0;
        tot_eval += ek;
        sc0 = sc_nxt;
        cur = nxt;
    }
    fflush(stdout);
    return 0;
}
