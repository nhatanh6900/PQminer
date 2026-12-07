#pragma once
#include <stdint.h>

#ifdef __CUDACC__
#define HD __host__ __device__ __forceinline__
#else
#if defined(_MSC_VER) && !defined(__restrict__)
#define __restrict__ __restrict
#endif
#define HD static inline
#endif

// ============================================================================
// Shared exact primitives for NEB Inclusion-Exclusion C3 Miner (KEP1 mainnet)
// Bit-exact with SilasEigen/neb pow/ref/nebhash2.c + shares.c + blake3_min.c
// ============================================================================

static constexpr uint32_t NEB_IV_HOST[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};

HD uint32_t neb_rotl32(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }
HD uint32_t neb_rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

HD int32_t neb_clip256(int32_t v) { return v < -256 ? -256 : (v > 256 ? 256 : v); }

HD uint64_t neb_pair_idx(uint32_t a, uint32_t b, uint32_t M) {
    // Requires a <= b < M. Total entries = M*(M+1)/2 (includes diagonal a==b).
    return ((uint64_t)a * (uint64_t)(2u * M - a + 1u)) / 2ull + (uint64_t)(b - a);
}

HD void neb_g3(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t mx, uint32_t my) {
    a = a + b + mx; d = neb_rotr32(d ^ a, 16);
    c = c + d;      b = neb_rotr32(b ^ c, 12);
    a = a + b + my; d = neb_rotr32(d ^ a, 8);
    c = c + d;      b = neb_rotr32(b ^ c, 7);
}

HD void neb_g3_z0(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d) {
    a = a + b;      d = neb_rotr32(d ^ a, 16);
    c = c + d;      b = neb_rotr32(b ^ c, 12);
    a = a + b;      d = neb_rotr32(d ^ a, 8);
    c = c + d;      b = neb_rotr32(b ^ c, 7);
}

HD void neb_g3_zx(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t my) {
    a = a + b;      d = neb_rotr32(d ^ a, 16);
    c = c + d;      b = neb_rotr32(b ^ c, 12);
    a = a + b + my; d = neb_rotr32(d ^ a, 8);
    c = c + d;      b = neb_rotr32(b ^ c, 7);
}

HD void neb_g3_zy(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t mx) {
    a = a + b + mx; d = neb_rotr32(d ^ a, 16);
    c = c + d;      b = neb_rotr32(b ^ c, 12);
    a = a + b;      d = neb_rotr32(d ^ a, 8);
    c = c + d;      b = neb_rotr32(b ^ c, 7);
}

// General BLAKE3 single-block compression (used for 64-byte ticket = BLAKE3(D || key) and header b0)
HD void neb_b3_compress(const uint32_t cv[8], const uint32_t blk[16], uint32_t blen, uint32_t flags, uint32_t out[8]) {
    uint32_t m0=blk[0],  m1=blk[1],  m2=blk[2],  m3=blk[3],
             m4=blk[4],  m5=blk[5],  m6=blk[6],  m7=blk[7],
             m8=blk[8],  m9=blk[9],  m10=blk[10],m11=blk[11],
             m12=blk[12],m13=blk[13],m14=blk[14],m15=blk[15];
    uint32_t v0=cv[0], v1=cv[1], v2=cv[2], v3=cv[3],
             v4=cv[4], v5=cv[5], v6=cv[6], v7=cv[7],
             v8=0x6A09E667u, v9=0xBB67AE85u, v10=0x3C6EF372u, v11=0xA54FF53Au,
             v12=0u, v13=0u, v14=blen, v15=flags;
    #define B3_ROUND(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15) \
        neb_g3(v0,v4,v8,v12,  a0, a1);  neb_g3(v1,v5,v9,v13,  a2, a3); \
        neb_g3(v2,v6,v10,v14, a4, a5);  neb_g3(v3,v7,v11,v15, a6, a7); \
        neb_g3(v0,v5,v10,v15, a8, a9);  neb_g3(v1,v6,v11,v12, a10,a11); \
        neb_g3(v2,v7,v8,v13,  a12,a13); neb_g3(v3,v4,v9,v14,  a14,a15);
    B3_ROUND(m0,m1,m2,m3,m4,m5,m6,m7,m8,m9,m10,m11,m12,m13,m14,m15);
    B3_ROUND(m2,m6,m3,m10,m7,m0,m4,m13,m1,m11,m12,m5,m9,m14,m15,m8);
    B3_ROUND(m3,m4,m10,m12,m13,m2,m7,m14,m6,m5,m9,m0,m11,m15,m8,m1);
    B3_ROUND(m10,m7,m12,m9,m14,m3,m13,m15,m4,m0,m11,m2,m5,m8,m1,m6);
    B3_ROUND(m12,m13,m9,m11,m15,m10,m14,m8,m7,m2,m5,m3,m0,m1,m6,m4);
    B3_ROUND(m9,m14,m11,m5,m8,m12,m15,m1,m13,m3,m0,m10,m2,m6,m4,m7);
    B3_ROUND(m11,m15,m5,m0,m1,m9,m8,m6,m14,m10,m2,m12,m3,m4,m7,m13);
    #undef B3_ROUND
    out[0]=v0^v8; out[1]=v1^v9; out[2]=v2^v10; out[3]=v3^v11;
    out[4]=v4^v12;out[5]=v5^v13;out[6]=v6^v14; out[7]=v7^v15;
}

HD void neb_b3_compress_iv(const uint32_t blk[16], uint32_t blen, uint32_t flags, uint32_t out[8]) {
    const uint32_t iv[8] = {
        0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
        0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
    };
    neb_b3_compress(iv, blk, blen, flags, out);
}

// Precomputed state for rolling 80-byte NEB header:
// b0 = header[0..63] -> cv = b3_compress(IV, b0, 64, 1)
// b1 = [m0, m1, m2, nonce, 0,0,0,0, 0,0,0,0, 0,0,0,0], blen=16, flags=10 (2|8)
// Round 0 columns 0, 2, 3 depend ONLY on cv, m0, m1 (CONSTANT across all 2^32 nonces!)
struct B3HeaderPre {
    uint32_t m0, m1, m2;
    uint32_t v0_r0, v4_r0, v8_r0, v12_r0;   // col 0 after Round 0 col-step
    uint32_t v1_init, v5_init, v9_init, v13_init; // col 1 BEFORE Round 0 col-step
    uint32_t v2_r0, v6_r0, v10_r0, v14_r0;  // col 2 after Round 0 col-step
    uint32_t v3_r0, v7_r0, v11_r0, v15_r0;  // col 3 after Round 0 col-step
};

HD void neb_b3_header_prepare(const uint32_t h0[20], B3HeaderPre &pre) {
    uint32_t cv[8];
    neb_b3_compress_iv(h0, 64u, 1u, cv);
    pre.m0 = h0[16]; pre.m1 = h0[17]; pre.m2 = h0[18];
    uint32_t v0=cv[0], v4=cv[4], v8=0x6A09E667u, v12=0u;
    neb_g3(v0, v4, v8, v12, pre.m0, pre.m1);
    pre.v0_r0=v0; pre.v4_r0=v4; pre.v8_r0=v8; pre.v12_r0=v12;
    pre.v1_init=cv[1]; pre.v5_init=cv[5]; pre.v9_init=0xBB67AE85u; pre.v13_init=0u;
    uint32_t v2=cv[2], v6=cv[6], v10=0x3C6EF372u, v14=16u;
    neb_g3_z0(v2, v6, v10, v14);
    pre.v2_r0=v2; pre.v6_r0=v6; pre.v10_r0=v10; pre.v14_r0=v14;
    uint32_t v3=cv[3], v7=cv[7], v11=0xA54FF53Au, v15=10u;
    neb_g3_z0(v3, v7, v11, v15);
    pre.v3_r0=v3; pre.v7_r0=v7; pre.v11_r0=v11; pre.v15_r0=v15;
}

// Ultra-fast pre-rolled BLAKE3 tail for NEB 80-byte header (12/16 zero words eliminated!)
HD void neb_b3_header_key_fast(const B3HeaderPre &pre, uint32_t nonce, uint32_t key[8]) {
    uint32_t m0 = pre.m0, m1 = pre.m1, m2 = pre.m2, m3 = nonce;
    uint32_t v0=pre.v0_r0, v4=pre.v4_r0, v8=pre.v8_r0, v12=pre.v12_r0;
    uint32_t v1=pre.v1_init, v5=pre.v5_init, v9=pre.v9_init, v13=pre.v13_init;
    uint32_t v2=pre.v2_r0, v6=pre.v6_r0, v10=pre.v10_r0, v14=pre.v14_r0;
    uint32_t v3=pre.v3_r0, v7=pre.v7_r0, v11=pre.v11_r0, v15=pre.v15_r0;

    // Round 0: only col 1 + 4 zero-msg diagonals!
    neb_g3(v1, v5, v9, v13, m2, m3);
    neb_g3_z0(v0, v5, v10, v15); neb_g3_z0(v1, v6, v11, v12);
    neb_g3_z0(v2, v7, v8,  v13); neb_g3_z0(v3, v4, v9,  v14);

    // Round 1: m2,0 | m3,0 | 0,m0 | 0,0 | m1,0 | 0,0 | 0,0 | 0,0
    neb_g3_zy(v0,v4,v8,v12, m2); neb_g3_zy(v1,v5,v9,v13, m3);
    neb_g3_zx(v2,v6,v10,v14,m0); neb_g3_z0(v3,v7,v11,v15);
    neb_g3_zy(v0,v5,v10,v15,m1); neb_g3_z0(v1,v6,v11,v12);
    neb_g3_z0(v2,v7,v8,v13);     neb_g3_z0(v3,v4,v9,v14);

    // Round 2: m3,0 | 0,0 | 0,m2 | 0,0 | 0,0 | 0,m0 | 0,0 | 0,m1
    neb_g3_zy(v0,v4,v8,v12, m3); neb_g3_z0(v1,v5,v9,v13);
    neb_g3_zx(v2,v6,v10,v14,m2); neb_g3_z0(v3,v7,v11,v15);
    neb_g3_z0(v0,v5,v10,v15);    neb_g3_zx(v1,v6,v11,v12,m0);
    neb_g3_z0(v2,v7,v8,v13);     neb_g3_zx(v3,v4,v9,v14, m1);

    // Round 3: 0,0 | 0,0 | 0,m3 | 0,0 | 0,m0 | 0,m2 | 0,0 | m1,0
    neb_g3_z0(v0,v4,v8,v12);     neb_g3_z0(v1,v5,v9,v13);
    neb_g3_zx(v2,v6,v10,v14,m3); neb_g3_z0(v3,v7,v11,v15);
    neb_g3_zx(v0,v5,v10,v15,m0); neb_g3_zx(v1,v6,v11,v12,m2);
    neb_g3_z0(v2,v7,v8,v13);     neb_g3_zy(v3,v4,v9,v14, m1);

    // Round 4: 0,0 | 0,0 | 0,0 | 0,0 | 0,m2 | 0,m3 | m0,m1 | 0,0
    neb_g3_z0(v0,v4,v8,v12);     neb_g3_z0(v1,v5,v9,v13);
    neb_g3_z0(v2,v6,v10,v14);    neb_g3_z0(v3,v7,v11,v15);
    neb_g3_zx(v0,v5,v10,v15,m2); neb_g3_zx(v1,v6,v11,v12,m3);
    neb_g3(v2,v7,v8,v13, m0,m1); neb_g3_z0(v3,v4,v9,v14);

    // Round 5: 0,0 | 0,0 | 0,0 | 0,m1 | 0,m3 | m0,0 | m2,0 | 0,0
    neb_g3_z0(v0,v4,v8,v12);     neb_g3_z0(v1,v5,v9,v13);
    neb_g3_z0(v2,v6,v10,v14);    neb_g3_zx(v3,v7,v11,v15,m1);
    neb_g3_zx(v0,v5,v10,v15,m3); neb_g3_zy(v1,v6,v11,v12,m0);
    neb_g3_zy(v2,v7,v8,v13, m2); neb_g3_z0(v3,v4,v9,v14);

    // Round 6: 0,0 | 0,m0 | m1,0 | 0,0 | 0,0 | m2,0 | m3,0 | 0,0
    neb_g3_z0(v0,v4,v8,v12);     neb_g3_zx(v1,v5,v9,v13, m0);
    neb_g3_zy(v2,v6,v10,v14,m1); neb_g3_z0(v3,v7,v11,v15);
    neb_g3_z0(v0,v5,v10,v15);    neb_g3_zy(v1,v6,v11,v12,m2);
    neb_g3_zy(v2,v7,v8,v13, m3); neb_g3_z0(v3,v4,v9,v14);

    key[0]=v0^v8; key[1]=v1^v9; key[2]=v2^v10; key[3]=v3^v11;
    key[4]=v4^v12;key[5]=v5^v13;key[6]=v6^v14; key[7]=v7^v15;
}

HD void neb_chacha8_block0(const uint32_t k[8], uint32_t out[16]) {
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=0u, x13=0u, x14=0u, x15=0u;
    #define CQR(a,b,c,d) \
        a+=b; d=neb_rotl32(d^a,16); c+=d; b=neb_rotl32(b^c,12); \
        a+=b; d=neb_rotl32(d^a,8);  c+=d; b=neb_rotl32(b^c,7);
    for (int r = 0; r < 4; ++r) {
        CQR(x0,x4,x8,x12);  CQR(x1,x5,x9,x13);  CQR(x2,x6,x10,x14); CQR(x3,x7,x11,x15);
        CQR(x0,x5,x10,x15); CQR(x1,x6,x11,x12); CQR(x2,x7,x8,x13);  CQR(x3,x4,x9,x14);
    }
    #undef CQR
    out[0]=x0+0x61707865u; out[1]=x1+0x3320646eu; out[2]=x2+0x79622d32u; out[3]=x3+0x6b206574u;
    out[4]=x4+k[0]; out[5]=x5+k[1]; out[6]=x6+k[2]; out[7]=x7+k[3];
    out[8]=x8+k[4]; out[9]=x9+k[5]; out[10]=x10+k[6]; out[11]=x11+k[7];
    out[12]=x12; out[13]=x13; out[14]=x14; out[15]=x15;
}

// V2 Streaming Register-Light ChaCha8 + 1-bit Active Bitmap Filter:
// - Eliminates 16-word u[16] register array
// - Uses 1-bit bitmap (1.68 KB SMEM for Kepler -> 6 blocks/SM 100% occupancy!)
// - Early-breaks as soon as k > MODE_KMAX, returning active raw sample indices in r0..r2
template <int MODE_KMAX>
HD int neb_chacha8_filter_active(
    const uint32_t k[8], uint32_t N,
    const uint32_t *__restrict__ act_bits,
    uint32_t &r0, uint32_t &r1, uint32_t &r2)
{
    uint32_t x0=0x61707865u, x1=0x3320646eu, x2=0x79622d32u, x3=0x6b206574u;
    uint32_t x4=k[0], x5=k[1], x6=k[2], x7=k[3], x8=k[4], x9=k[5], x10=k[6], x11=k[7];
    uint32_t x12=0u, x13=0u, x14=0u, x15=0u;
    #define CQR(a,b,c,d) \
        a+=b; d=neb_rotl32(d^a,16); c+=d; b=neb_rotl32(b^c,12); \
        a+=b; d=neb_rotl32(d^a,8);  c+=d; b=neb_rotl32(b^c,7);
    // Round 0 col-step: x12..x15 are 0 so d^a == a
    #define CQR_Z(a,b,c,d) \
        a+=b; d=neb_rotl32(a,16);   c+=d; b=neb_rotl32(b^c,12); \
        a+=b; d=neb_rotl32(d^a,8);  c+=d; b=neb_rotl32(b^c,7);
    CQR_Z(x0,x4,x8,x12); CQR_Z(x1,x5,x9,x13); CQR_Z(x2,x6,x10,x14); CQR_Z(x3,x7,x11,x15);
    CQR(x0,x5,x10,x15);  CQR(x1,x6,x11,x12);  CQR(x2,x7,x8,x13);    CQR(x3,x4,x9,x14);
    for (int r = 1; r < 4; ++r) {
        CQR(x0,x4,x8,x12);  CQR(x1,x5,x9,x13);  CQR(x2,x6,x10,x14); CQR(x3,x7,x11,x15);
        CQR(x0,x5,x10,x15); CQR(x1,x6,x11,x12); CQR(x2,x7,x8,x13);  CQR(x3,x4,x9,x14);
    }
    #undef CQR
    #undef CQR_Z

    int cnt = 0;
    #define CHK_SAMP(uval) do { \
        const uint32_t _idx = (uint32_t)(((uint64_t)(uval) * (uint64_t)N) >> 32); \
        if ((act_bits[_idx >> 5] >> (_idx & 31u)) & 1u) { \
            if (cnt == 0) r0 = _idx; \
            else if (cnt == 1) r1 = _idx; \
            else if (cnt == 2) r2 = _idx; \
            cnt++; \
            if (cnt > MODE_KMAX) return cnt; \
        } \
    } while (0)

    CHK_SAMP(x0 + 0x61707865u); CHK_SAMP(x1 + 0x3320646eu);
    CHK_SAMP(x2 + 0x79622d32u); CHK_SAMP(x3 + 0x6b206574u);
    CHK_SAMP(x4 + k[0]);        CHK_SAMP(x5 + k[1]);
    CHK_SAMP(x6 + k[2]);        CHK_SAMP(x7 + k[3]);
    CHK_SAMP(x8 + k[4]);        CHK_SAMP(x9 + k[5]);
    CHK_SAMP(x10 + k[6]);       CHK_SAMP(x11 + k[7]);
    CHK_SAMP(x12);              CHK_SAMP(x13);
    CHK_SAMP(x14);              CHK_SAMP(x15);
    #undef CHK_SAMP
    return cnt;
}


// KEP1 compact Conv1-4 + L6 index map (total 1424 weights = 45 * 32 - 16):
// [0..39]    : L1 (f=0..39,  base=7919*1)
// [40..679]  : L2 (f=0..639, base=7919*2)
// [680..719] : L3 (f=0..39,  base=7919*3)
// [720..1359]: L4 (f=0..639, base=7919*4)
// [1360..1423]:L6 (f=0..63,  base=7919*6)
// Every layer has nw % 8 == 0, so compact index c ALWAYS has (c & 7) == (f & 7)!
HD uint32_t neb_conv_l6_kconst(int c) {
    if (c < 40)   return (uint32_t)c + 7919u * 1u;
    if (c < 680)  return (uint32_t)(c - 40) + 7919u * 2u;
    if (c < 720)  return (uint32_t)(c - 680) + 7919u * 3u;
    if (c < 1360) return (uint32_t)(c - 720) + 7919u * 4u;
    return (uint32_t)(c - 1360) + 7919u * 6u;
}
