#include "pearl_gpu.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace pearl {

using u32 = unsigned int;
using u64 = unsigned long long;
using i8  = signed char;

#define PQ_SIGNAL 64
#define PQ_SIGNAL_WORD (0x01010101u * (u32)(PQ_SIGNAL & 0xff))

#define B3_CHUNK_START 1u
#define B3_CHUNK_END   2u
#define B3_ROOT        8u
#define B3_KEYED       16u

#define MAX_CANDIDATES_DEV 64

struct DevCandidate {
    u32 row, col;
    u32 hash[8];
};

// -----------------------------------------------------------------------------
// Device BLAKE3 helpers (all architectures sm_75..sm_120a)
// -----------------------------------------------------------------------------
__device__ __forceinline__ u32 dev_rotr32(u32 x, u32 n) {
    return __funnelshift_r(x, x, n);
}

#define DEV_B3G(a, b, c, d, x, y)                   \
    a = a + b + (x); d = dev_rotr32(d ^ a, 16);     \
    c = c + d;       b = dev_rotr32(b ^ c, 12);     \
    a = a + b + (y); d = dev_rotr32(d ^ a, 8);      \
    c = c + d;       b = dev_rotr32(b ^ c, 7);

__device__ __forceinline__ void dev_b3_compress(const u32 cv[8], u32 m[16], u64 counter,
                                                u32 len, u32 flags, u32 out[8]) {
    u32 v0 = cv[0], v1 = cv[1], v2 = cv[2], v3 = cv[3], v4 = cv[4], v5 = cv[5], v6 = cv[6], v7 = cv[7];
    u32 v8 = 0x6A09E667u, v9 = 0xBB67AE85u, v10 = 0x3C6EF372u, v11 = 0xA54FF53Au;
    u32 v12 = (u32)counter, v13 = (u32)(counter >> 32), v14 = len, v15 = flags;
#pragma unroll
    for (int r = 0; r < 7; r++) {
        DEV_B3G(v0, v4, v8,  v12, m[0],  m[1]);
        DEV_B3G(v1, v5, v9,  v13, m[2],  m[3]);
        DEV_B3G(v2, v6, v10, v14, m[4],  m[5]);
        DEV_B3G(v3, v7, v11, v15, m[6],  m[7]);
        DEV_B3G(v0, v5, v10, v15, m[8],  m[9]);
        DEV_B3G(v1, v6, v11, v12, m[10], m[11]);
        DEV_B3G(v2, v7, v8,  v13, m[12], m[13]);
        DEV_B3G(v3, v4, v9,  v14, m[14], m[15]);
        if (r < 6) {
            u32 t0 = m[0], t1 = m[1], t2 = m[2], t3 = m[3], t4 = m[4], t5 = m[5], t6 = m[6], t7 = m[7];
            u32 t8 = m[8], t9 = m[9], t10 = m[10], t11 = m[11], t12 = m[12], t13 = m[13], t14 = m[14], t15 = m[15];
            m[0] = t2;  m[1] = t6;  m[2] = t3;  m[3] = t10; m[4] = t7;  m[5] = t0;  m[6] = t4;  m[7] = t13;
            m[8] = t1;  m[9] = t11; m[10] = t12; m[11] = t5; m[12] = t9; m[13] = t14; m[14] = t15; m[15] = t8;
        }
    }
    out[0] = v0 ^ v8;  out[1] = v1 ^ v9;  out[2] = v2 ^ v10; out[3] = v3 ^ v11;
    out[4] = v4 ^ v12; out[5] = v5 ^ v13; out[6] = v6 ^ v14; out[7] = v7 ^ v15;
}

__device__ __forceinline__ void dev_b3_keyed64(const u32 key[8], u32 m[16], u32 out[8]) {
    dev_b3_compress(key, m, 0, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT | B3_KEYED, out);
}

struct alignas(16) PearlPowArgs {
    u32 key[8];
    u32 bound7;
};

// 2x-unrolled rounds 0..5 (3 iters of 2 rounds) cuts message-perm MOVs in half,
// plus Round-7 pruning (skip G5 & G7 before checking (v7 ^ v15) > bound7).
__device__ __forceinline__ bool dev_b3_jackpot_early(const u32 key[8], u32 m[16], u32 bound7, u32 out[8]) {
    u32 v0 = key[0], v1 = key[1], v2 = key[2], v3 = key[3], v4 = key[4], v5 = key[5], v6 = key[6], v7 = key[7];
    u32 v8 = 0x6A09E667u, v9 = 0xBB67AE85u, v10 = 0x3C6EF372u, v11 = 0xA54FF53Au;
    u32 v12 = 0, v13 = 0, v14 = 64, v15 = B3_CHUNK_START | B3_CHUNK_END | B3_ROOT | B3_KEYED;
#pragma unroll 2
    for (int r = 0; r < 6; r++) {
        DEV_B3G(v0, v4, v8,  v12, m[0],  m[1]);
        DEV_B3G(v1, v5, v9,  v13, m[2],  m[3]);
        DEV_B3G(v2, v6, v10, v14, m[4],  m[5]);
        DEV_B3G(v3, v7, v11, v15, m[6],  m[7]);
        DEV_B3G(v0, v5, v10, v15, m[8],  m[9]);
        DEV_B3G(v1, v6, v11, v12, m[10], m[11]);
        DEV_B3G(v2, v7, v8,  v13, m[12], m[13]);
        DEV_B3G(v3, v4, v9,  v14, m[14], m[15]);
        u32 t0 = m[0], t1 = m[1], t2 = m[2], t3 = m[3], t4 = m[4], t5 = m[5], t6 = m[6], t7 = m[7];
        u32 t8 = m[8], t9 = m[9], t10 = m[10], t11 = m[11], t12 = m[12], t13 = m[13], t14 = m[14], t15 = m[15];
        m[0] = t2;  m[1] = t6;  m[2] = t3;  m[3] = t10; m[4] = t7;  m[5] = t0;  m[6] = t4;  m[7] = t13;
        m[8] = t1;  m[9] = t11; m[10] = t12; m[11] = t5; m[12] = t9; m[13] = t14; m[14] = t15; m[15] = t8;
    }
    // Round 7 (r == 6): compute G0..G4 + G6 first, prune early before G5 & G7
    DEV_B3G(v0, v4, v8,  v12, m[0],  m[1]);
    DEV_B3G(v1, v5, v9,  v13, m[2],  m[3]);
    DEV_B3G(v2, v6, v10, v14, m[4],  m[5]);
    DEV_B3G(v3, v7, v11, v15, m[6],  m[7]);
    DEV_B3G(v0, v5, v10, v15, m[8],  m[9]);
    DEV_B3G(v2, v7, v8,  v13, m[12], m[13]);
    if ((v7 ^ v15) > bound7) return false;
    DEV_B3G(v1, v6, v11, v12, m[10], m[11]);
    DEV_B3G(v3, v4, v9,  v14, m[14], m[15]);
    out[0] = v0 ^ v8;  out[1] = v1 ^ v9;  out[2] = v2 ^ v10; out[3] = v3 ^ v11;
    out[4] = v4 ^ v12; out[5] = v5 ^ v13; out[6] = v6 ^ v14; out[7] = v7 ^ v15;
    return true;
}

__device__ __forceinline__ void dev_jackpot_vals(u32 (&m)[16], u32 row, u32 col,
                                                 const u32 key[8], u32 bound7,
                                                 const u32 *__restrict__ bound,
                                                 u32 *__restrict__ cand_count,
                                                 DevCandidate *__restrict__ cands) {
    u32 h[8];
    if (!dev_b3_jackpot_early(key, m, bound7, h)) return;
    bool ok = true;
#pragma unroll
    for (int j = 7; j >= 0; j--) {
        u32 b = __ldg(bound + j);
        if (h[j] != b) { ok = h[j] < b; break; }
    }
    if (ok) {
        u32 slot = atomicAdd(cand_count, 1u);
        if (slot < MAX_CANDIDATES_DEV) {
            cands[slot].row = row;
            cands[slot].col = col;
#pragma unroll
            for (int j = 0; j < 8; j++) cands[slot].hash[j] = h[j];
        }
    }
}

__device__ __forceinline__ void dev_jackpot_one(u32 (&m)[16], u32 row, u32 col,
                                                const u32 *__restrict__ pow_key,
                                                const u32 *__restrict__ bound,
                                                u32 *__restrict__ cand_count,
                                                DevCandidate *__restrict__ cands) {
    u32 key[8];
#pragma unroll
    for (int j = 0; j < 8; j++) key[j] = __ldg(pow_key + j);
    dev_jackpot_vals(m, row, col, key, __ldg(bound + 7), bound, cand_count, cands);
}

// -----------------------------------------------------------------------------
// Common Merkle + Non-Negative (FILL=+64, SWAR) Noise kernels (all archs)
// -----------------------------------------------------------------------------
__global__ void k_b3_zero_chunk_cvs(const u32 *__restrict__ key, u64 start, u32 count, u32 *__restrict__ out,
                                    const int *__restrict__ d_abort, u32 *__restrict__ d_aborted_flag) {
    if (d_abort && __ldcg(d_abort)) {
        if (d_aborted_flag && threadIdx.x == 0) *d_aborted_flag = 1u;
        return;
    }
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    u32 cv[8];
#pragma unroll
    for (int j = 0; j < 8; j++) cv[j] = key[j];
    for (int b = 0; b < 16; b++) {
        u32 m[16];
#pragma unroll
        for (int j = 0; j < 16; j++) m[j] = PQ_SIGNAL_WORD;
        u32 flags = B3_KEYED | (b == 0 ? B3_CHUNK_START : 0u) | (b == 15 ? B3_CHUNK_END : 0u);
        dev_b3_compress(cv, m, start + i, 64, flags, cv);
    }
#pragma unroll
    for (int j = 0; j < 8; j++) out[(u64)i * 8 + j] = cv[j];
}

__global__ void k_b3_parents(const u32 *__restrict__ key, const u32 *__restrict__ in, u32 count, u32 *__restrict__ out,
                             const int *__restrict__ d_abort, u32 *__restrict__ d_aborted_flag) {
    if (d_abort && __ldcg(d_abort)) {
        if (d_aborted_flag && threadIdx.x == 0) *d_aborted_flag = 1u;
        return;
    }
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (count + 1) / 2) return;
    if (2 * i + 1 < count) {
        u32 cv[8], m[16];
#pragma unroll
        for (int j = 0; j < 8; j++) cv[j] = key[j];
#pragma unroll
        for (int j = 0; j < 16; j++) m[j] = in[16 * (u64)i + j];
        dev_b3_compress(cv, m, 0, 64, 4u | B3_KEYED, out + 8 * (u64)i);
    } else {
#pragma unroll
        for (int j = 0; j < 8; j++) out[8 * (u64)i + j] = in[16 * (u64)i + j];
    }
}

#define NF_ROWS 64
#define NF_THREADS 128
#define NF_USTRIDE 132

// Precompute pf[k] and ps[k] once per attempt (instead of repeating in every block).
__global__ void __launch_bounds__(NF_THREADS)
k_noise_prep_pfps(const u32 *__restrict__ seed, const u32 *__restrict__ label,
                  u32 k, unsigned char *__restrict__ d_pfps) {
    const u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 n_vec = k >> 3;
    if (tid >= n_vec) return;
    u32 key[8], lab[8], m[16], h[8];
#pragma unroll
    for (int j = 0; j < 8; j++) { key[j] = __ldg(seed + j); lab[j] = __ldg(label + j); }
#pragma unroll
    for (int j = 0; j < 8; j++) { m[j] = 0; m[8 + j] = lab[j]; }
    m[1] = 1u + tid;
    dev_b3_keyed64(key, m, h);
    u64 pfv = 0, psv = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const u64 first = static_cast<u64>(h[j] & 127u);
        const u64 sec   = first ^ static_cast<u64>(1u + __umulhi(127u, h[j]));
        pfv |= first << (8 * j);
        psv |= sec   << (8 * j);
    }
    reinterpret_cast<u64 *>(d_pfps)[tid] = pfv;
    reinterpret_cast<u64 *>(d_pfps + k)[tid] = psv;
}

// Pre-expand A' and B' using constant64 (0x40) + borrow-free SWAR (x1 | 0x40404040) - x2 in [1, 127].
// Every output element is strictly positive [1, 127], eliminating Tensor Core sign-bit toggling!
// Because logicalM = searchM + 1 puts the nonce in row `searchM`, rows [0, searchM) need no nonce patch.
__global__ void __launch_bounds__(NF_THREADS)
k_noise_fused(const u32 *__restrict__ seed, const u32 *__restrict__ label,
              const unsigned char *__restrict__ d_pfps,
              u32 rows, u32 k, i8 *__restrict__ out,
              const int *__restrict__ d_abort, u32 *__restrict__ d_aborted_flag) {
    if (d_abort && __ldcg(d_abort)) {
        if (d_aborted_flag && threadIdx.x == 0) *d_aborted_flag = 1u;
        return;
    }
    __shared__ __align__(16) unsigned char U[NF_ROWS * NF_USTRIDE];
    const u32 tid = threadIdx.x;
    u32 key[8], lab[8];
#pragma unroll
    for (int j = 0; j < 8; j++) { key[j] = __ldg(seed + j); lab[j] = __ldg(label + j); }

    const u32 row0 = blockIdx.x * NF_ROWS;
    for (u32 i = tid; i < NF_ROWS * 4; i += NF_THREADS) {
        const u32 r = i >> 2, q = i & 3;
        u32 m[16], h[8];
#pragma unroll
        for (int j = 0; j < 8; j++) { m[j] = 0; m[8 + j] = lab[j]; }
        m[0] = 1u + (row0 + r) * 4 + q;
        dev_b3_keyed64(key, m, h);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            *(u32 *)(U + r * NF_USTRIDE + q * 32 + j * 4) = h[j] & 0x3F3F3F3Fu;
        }
    }
    __syncthreads();

    const u32 lane = tid & 31, warp = tid >> 5;
    for (u32 rl = warp; rl < NF_ROWS; rl += NF_THREADS / 32) {
        const u32 row = row0 + rl;
        if (row >= rows) break;
        const unsigned char *u = U + rl * NF_USTRIDE;
        i8 *dst = out + (u64)row * k;
        for (u32 c0 = 16 * lane; c0 < k; c0 += 512) {
            const uint4 f4 = __ldg(reinterpret_cast<const uint4 *>(d_pfps + c0));
            const uint4 s4 = __ldg(reinterpret_cast<const uint4 *>(d_pfps + k + c0));
            const u32 fv[4] = {f4.x, f4.y, f4.z, f4.w}, sv[4] = {s4.x, s4.y, s4.z, s4.w};
            u32 w[4];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                u32 f = fv[e], s = sv[e];
                u32 p1 = (u32)u[f & 255u] | ((u32)u[(f >> 8) & 255u] << 8) |
                         ((u32)u[(f >> 16) & 255u] << 16) | ((u32)u[f >> 24] << 24);
                u32 p2 = (u32)u[s & 255u] | ((u32)u[(s >> 8) & 255u] << 8) |
                         ((u32)u[(s >> 16) & 255u] << 16) | ((u32)u[s >> 24] << 24);
                // Borrow-free SWAR 4-byte expansion (PQ_SIGNAL = 64 -> 0x40, output in [1, 127])
                w[e] = (p1 | 0x40404040u) - p2;
            }
            *(uint4 *)(dst + c0) = make_uint4(w[0], w[1], w[2], w[3]);
        }
    }
}

// -----------------------------------------------------------------------------
// Shared warp transcript helpers for sm_75 / sm_86 / sm_89 (Default16x16 tiles)
// -----------------------------------------------------------------------------
typedef u32 TrWarp[16][17];

__device__ __forceinline__ void scatter_store_chunk(u32 (&v)[16], u32 lane, TrWarp &tr, u32 c) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
        bool hi = lane & 16;
        u32 send = hi ? v[i] : v[i + 8], keep = hi ? v[i + 8] : v[i];
        v[i] = keep ^ __shfl_xor_sync(0xffffffffu, send, 16);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        bool hi = lane & 8;
        u32 send = hi ? v[i] : v[i + 4], keep = hi ? v[i + 4] : v[i];
        v[i] = keep ^ __shfl_xor_sync(0xffffffffu, send, 8);
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        bool hi = lane & 4;
        u32 send = hi ? v[i] : v[i + 2], keep = hi ? v[i + 2] : v[i];
        v[i] = keep ^ __shfl_xor_sync(0xffffffffu, send, 4);
    }
    {
        bool hi = lane & 2;
        u32 send = hi ? v[0] : v[1], keep = hi ? v[1] : v[0];
        v[0] = keep ^ __shfl_xor_sync(0xffffffffu, send, 2);
    }
    v[0] ^= __shfl_xor_sync(0xffffffffu, v[0], 1);
    if ((lane & 1) == 0) {
        u32 tile_id = (lane >> 1) & 15;
        u32 slot = c & 15;
        if (c < 16) {
            tr[tile_id][slot] = v[0];
        } else {
            u32 prev = tr[tile_id][slot];
            tr[tile_id][slot] = __funnelshift_l(prev, prev, 13) ^ v[0];
        }
    }
}

__device__ __forceinline__ void jackpot_tiles_cta(u32 tid, u32 warps, const TrWarp *tr, u32 bm, u32 bn,
                                                  const u32 *__restrict__ pow_key,
                                                  const u32 *__restrict__ bound,
                                                  u32 *__restrict__ cand_count,
                                                  DevCandidate *__restrict__ cands) {
    if (tid >= warps * 16) return;
    const u32 w = tid >> 4, tile = tid & 15;
    u32 m[16];
#pragma unroll
    for (int j = 0; j < 16; j++) m[j] = tr[w][tile][j];
    const u32 row = bm + (w >> 1) * 64 + (tile >> 2) * 16;
    const u32 col = bn + (w & 1) * 64 + (tile & 3) * 16;
    dev_jackpot_one(m, row, col, pow_key, bound, cand_count, cands);
}

// -----------------------------------------------------------------------------
// Backend 1: Blackwell sm_120a (k_pearl_gemm16_hop)
// Warp-specialized 384-thread CTA: WG0+WG1 (warps 0..7, 240 regs) IMMA consumers
// + WG2 (warps 8..11, 24 regs; warp 8 lane 0) async TMA producer + 2-slot tile ring
// Full 3-stage BK=64 zero-bubble TMA + m0/m1 in regs + s_tr[14] (100,608 B <= 101,376 B) -> 0 spill!
// -----------------------------------------------------------------------------
struct __align__(64) TmaDesc {
    u64 opaque[16];
};

#define G16_THREADS 384
#define G16_STAGES  3
#define G16_STR_WORDS 14
#define G15_BM 256
#define G15_BN 192
#define G15_A_BYTES (G15_BM * 64)
#define G15_STAGE_BYTES ((G15_BM + G15_BN) * 64)
#define G16_END 0xFFFFFFFFu

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ u32 smem_u32(const void *p) { return (u32)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void cp_async16(void *smem, const void *gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(smem)), "l"(gmem));
}

__device__ __forceinline__ void cp_async16_stream(void *smem, const void *gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(smem)), "l"(gmem));
}

__device__ __forceinline__ void ldmatrix_x4(u32 addr, u32 &r0, u32 &r1, u32 &r2, u32 &r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_s8_m16n8k32(int c[4], const u32 a[4], u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ u32 g7_swz(u32 row, u32 chunk) {
    return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4);
}
__device__ __forceinline__ void mbar_init(u32 addr, u32 count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(addr), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(u32 addr, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(addr), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(u32 addr) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(addr) : "memory");
}
template <int N>
__device__ __forceinline__ void wg_reg_alloc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
}
template <int N>
__device__ __forceinline__ void wg_reg_dealloc() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
}
template <int SLEEP_NS>
__device__ __forceinline__ void mbar_wait_fast(u32 addr, u32 parity) {
    if constexpr (SLEEP_NS == 0) {
        asm volatile(
            "{\n\t.reg .pred p;\n\t"
            "W_%=:\n\t"
            "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
            "@!p bra W_%=;\n\t}"
            :: "r"(addr), "r"(parity) : "memory");
    } else {
        asm volatile(
            "{\n\t.reg .pred p;\n\t"
            "W_%=:\n\t"
            "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n\t"
            "@!p bra W_%=;\n\t}"
            :: "r"(addr), "r"(parity), "n"(SLEEP_NS) : "memory");
    }
}
__device__ __forceinline__ void tma_load_2d_cta(u32 dst, const TmaDesc *map, int x, int y, u32 mbar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(dst), "l"(map), "r"(x), "r"(y), "r"(mbar) : "memory");
}
__device__ __forceinline__ u32 lop3_xor(u32 a, u32 b, u32 c) {
    u32 r;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
__device__ __forceinline__ void g16_fold_pj(int pj, const int (&acc)[4][12][4],
                                            u32 &p0, u32 &p1, u32 &p2, u32 &p3) {
    p0 = lop3_xor(p0, (u32)acc[0][2 * pj][0],     (u32)acc[0][2 * pj][1]);
    p1 = lop3_xor(p1, (u32)acc[1][2 * pj][0],     (u32)acc[1][2 * pj][1]);
    p2 = lop3_xor(p2, (u32)acc[2][2 * pj][0],     (u32)acc[2][2 * pj][1]);
    p3 = lop3_xor(p3, (u32)acc[3][2 * pj][0],     (u32)acc[3][2 * pj][1]);
    p0 = lop3_xor(p0, (u32)acc[0][2 * pj][2],     (u32)acc[0][2 * pj][3]);
    p1 = lop3_xor(p1, (u32)acc[1][2 * pj][2],     (u32)acc[1][2 * pj][3]);
    p2 = lop3_xor(p2, (u32)acc[2][2 * pj][2],     (u32)acc[2][2 * pj][3]);
    p3 = lop3_xor(p3, (u32)acc[3][2 * pj][2],     (u32)acc[3][2 * pj][3]);
    p0 = lop3_xor(p0, (u32)acc[0][2 * pj + 1][0], (u32)acc[0][2 * pj + 1][1]);
    p1 = lop3_xor(p1, (u32)acc[1][2 * pj + 1][0], (u32)acc[1][2 * pj + 1][1]);
    p2 = lop3_xor(p2, (u32)acc[2][2 * pj + 1][0], (u32)acc[2][2 * pj + 1][1]);
    p3 = lop3_xor(p3, (u32)acc[3][2 * pj + 1][0], (u32)acc[3][2 * pj + 1][1]);
    p0 = lop3_xor(p0, (u32)acc[0][2 * pj + 1][2], (u32)acc[0][2 * pj + 1][3]);
    p1 = lop3_xor(p1, (u32)acc[1][2 * pj + 1][2], (u32)acc[1][2 * pj + 1][3]);
    p2 = lop3_xor(p2, (u32)acc[2][2 * pj + 1][2], (u32)acc[2][2 * pj + 1][3]);
    p3 = lop3_xor(p3, (u32)acc[3][2 * pj + 1][2], (u32)acc[3][2 * pj + 1][3]);
}
__device__ __forceinline__ void g16_tr_commit(u32 word, u32 kp, u32 tid, u32 &m0, u32 &m1, u32 *s_tr) {
    const u32 slot = kp & 15u;
    if (slot == 0u)      m0 = (kp < 16u) ? word : (__funnelshift_l(m0, m0, 13) ^ word);
    else if (slot == 1u) m1 = (kp < 16u) ? word : (__funnelshift_l(m1, m1, 13) ^ word);
    else {
        u32 *sp = s_tr + ((slot - 2u) * 256u + tid);
        const u32 prev = (kp < 16u) ? 0u : *sp;
        *sp = (kp < 16u) ? word : (__funnelshift_l(prev, prev, 13) ^ word);
    }
}
// 3-stage BK=64 single-stage helper with zero stage-to-stage LDSM bubble!
// On odd stages (do_fold), folds acc and commits transcript word; prefetches NEXT stage at nj==5.
__device__ __forceinline__ u32 g16_stage_bk64(
    int (&acc)[4][12][4], u32 (&af)[4][4], u32 (&bf)[2][4],
    u32 a0_cur, u32 b0_cur, u32 a0_nxt, u32 b0_nxt,
    u32 empty_cur, u32 full_nxt, u32 phase_nxt,
    bool has_next, bool do_fold, u32 lane)
{
    const u32 a1_cur = a0_cur ^ 32u, b1_cur = b0_cur ^ 32u;
    // Slice 0: af[0..3] & bf[0] already loaded!
#pragma unroll
    for (int nj = 0; nj < 6; nj++) {
        const int cur = nj & 1, nxt = cur ^ 1;
        if (nj + 1 < 6) ldmatrix_x4(b0_cur + (nj + 1) * 1024, bf[nxt][0], bf[nxt][1], bf[nxt][2], bf[nxt][3]);
        else            ldmatrix_x4(b1_cur,                   bf[nxt][0], bf[nxt][1], bf[nxt][2], bf[nxt][3]);
#pragma unroll
        for (int mi = 0; mi < 4; mi++) {
            mma_s8_m16n8k32(acc[mi][2 * nj],     af[mi], bf[cur][0], bf[cur][1]);
            mma_s8_m16n8k32(acc[mi][2 * nj + 1], af[mi], bf[cur][2], bf[cur][3]);
            if (nj == 5) ldmatrix_x4(a1_cur + mi * 1024, af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
        }
    }
    // Slice 1: release empty_cur at nj==5 (after LDSM completes), wait full_nxt & prefetch next stage Slice 0.
    u32 p0 = 0, p1 = 0, p2 = 0, p3 = 0;
#pragma unroll
    for (int nj = 0; nj < 6; nj++) {
        const int cur = nj & 1, nxt = cur ^ 1;
        if (nj + 1 < 6) ldmatrix_x4(b1_cur + (nj + 1) * 1024, bf[nxt][0], bf[nxt][1], bf[nxt][2], bf[nxt][3]);
        if (nj == 5) {
            u32 dep;
            asm volatile("xor.b32 %0, %1, %1;" : "=r"(dep) : "r"(bf[1][0]) : "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive(empty_cur + dep);
            if (has_next) {
                mbar_wait_fast<0>(full_nxt, phase_nxt);
                ldmatrix_x4(b0_nxt, bf[nxt][0], bf[nxt][1], bf[nxt][2], bf[nxt][3]);
            }
        }
#pragma unroll
        for (int mi = 0; mi < 4; mi++) {
            mma_s8_m16n8k32(acc[mi][2 * nj],     af[mi], bf[cur][0], bf[cur][1]);
            mma_s8_m16n8k32(acc[mi][2 * nj + 1], af[mi], bf[cur][2], bf[cur][3]);
            if (nj == 5 && has_next) ldmatrix_x4(a0_nxt + mi * 1024, af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
        }
        if (do_fold && nj > 0) g16_fold_pj(nj - 1, acc, p0, p1, p2, p3);
    }
    if (do_fold) {
        g16_fold_pj(5, acc, p0, p1, p2, p3);
        return lop3_xor(p0, p1, p2) ^ p3;
    }
    return 0u;
}
#endif

template <int GEMM_K>
__global__ void __launch_bounds__(G16_THREADS, 1)
k_pearl_gemm16_hop(const __grid_constant__ TmaDesc tmA, const __grid_constant__ TmaDesc tmB,
                   u32 M, u32 N, u32 *__restrict__ ws,
                   PearlPowArgs pow_args, const u32 *__restrict__ bound,
                   u32 *__restrict__ cand_count, DevCandidate *__restrict__ cands,
                   const int *__restrict__ d_abort) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int K_STEPS = GEMM_K / 64;
    (void)ws;

    extern __shared__ __align__(128) i8 smem_raw[];
    const u32 base       = smem_u32(smem_raw);
    const u32 full_m     = base + G16_STAGES * G15_STAGE_BYTES; // 3 x 8B = 24B
    const u32 empty_m    = full_m + 24;                         // 3 x 8B = 24B
    const u32 tile_ready = full_m + 48;                         // 2 x 8B = 16B
    const u32 tile_free  = full_m + 64;                         // 2 x 8B = 16B
    volatile u32 *s_tile_q = reinterpret_cast<volatile u32 *>(smem_raw + G16_STAGES * G15_STAGE_BYTES + 128);
    u32 *s_tr              = reinterpret_cast<u32 *>(smem_raw + G16_STAGES * G15_STAGE_BYTES + 256);

    const u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const u32 mt = M / G15_BM, total = mt * (N / G15_BN);

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < G16_STAGES; s++) {
            mbar_init(full_m + s * 8u, 1);
            mbar_init(empty_m + s * 8u, 8);
        }
#pragma unroll
        for (int s = 0; s < 2; s++) {
            mbar_init(tile_ready + s * 8u, 1);
            mbar_init(tile_free + s * 8u, 8);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    if (warp >= 8) {
        // Producer warpgroup (WG2): deallocate pool regs so WG0+WG1 get 240 regs/thread.
        wg_reg_dealloc<24>();
        if (warp != 8 || lane != 0) return;

        const bool stop0 = (__ldcg(cand_count + 3) != 0u) || (d_abort && __ldcg(d_abort));
        u32 cur = (!stop0 && blockIdx.x < total) ? blockIdx.x : G16_END;
        u32 stg = 0, phase = 0, tslot = 0, nt = 0;
        bool wrapped = false;

        while (true) {
            if (tslot >= 2u) {
                mbar_wait_fast<40>(tile_free + 8u * (tslot & 1u), ((tslot >> 1) - 1u) & 1u);
            }
            s_tile_q[tslot & 1u] = cur;
            mbar_arrive(tile_ready + 8u * (tslot & 1u));
            tslot++;
            if (cur == G16_END) break;

            // Serpentine (row-snake) tile walk keeps edge rows of A' warm across column turns.
            const u32 c_idx = cur / mt;
            const u32 r_raw = cur - c_idx * mt;
            const u32 r_idx = (c_idx & 1u) ? (mt - 1u - r_raw) : r_raw;
            const int r_tile = static_cast<int>(r_idx * G15_BM);
            const int c_tile = static_cast<int>(c_idx * G15_BN);
#pragma unroll 1
            for (int ks = 0; ks < K_STEPS; ks++) {
                // Empty mbarrier lags TMA phase by 1 parity (phase ^ 1u) across all stages and tile turns.
                if (wrapped) mbar_wait_fast<40>(empty_m + stg * 8u, phase ^ 1u);
                const u32 f_mb = full_m + stg * 8u;
                const u32 s_off = base + stg * G15_STAGE_BYTES;
                mbar_expect_tx(f_mb, G15_STAGE_BYTES);
                tma_load_2d_cta(s_off,               &tmA, ks * 64, r_tile, f_mb);
                tma_load_2d_cta(s_off + G15_A_BYTES, &tmB, ks * 64, c_tile, f_mb);
                if (++stg == static_cast<u32>(G16_STAGES)) {
                    stg = 0u;
                    phase ^= 1u;
                    wrapped = true;
                }
            }

            nt++;
            if ((nt & 15u) == 0u && d_abort && __ldcg(d_abort)) {
                cur = G16_END;
            } else {
                const u32 cand = atomicAdd(cand_count + 1, 1u) + gridDim.x;
                cur = (cand < total) ? cand : G16_END;
            }
        }
    } else {
        // Consumer warpgroups (WG0 + WG1): warps 0..7 @ 240 regs/thread -> 0 B spill.
        wg_reg_alloc<240>();

        const u32 wm = warp >> 1, wn = warp & 1;
        const u32 a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
        const u32 a_chunk = lane >> 4;
        const u32 b_row = (lane & 7) + (lane >> 4) * 8;
        const u32 b_chunk = (lane >> 3) & 1;
        // Pin Stage-0 Slice-0 addresses; Slice-1 derives via ^ 32u (since chunk in {0, 1}).
        u32 a0_0 = base + g7_swz(wm * 64 + a_row, a_chunk);
        u32 b0_0 = base + G15_A_BYTES + g7_swz(wn * 96 + b_row, b_chunk);
        asm volatile("" : "+r"(a0_0), "+r"(b0_0));

        int acc[4][12][4];
        u32 af[4][4], bf[2][4];
        u32 stg = 0, phase = 0, tslot = 0, ntiles = 0;

        while (true) {
            mbar_wait_fast<0>(tile_ready + 8u * (tslot & 1u), (tslot >> 1) & 1u);
            const u32 cur = s_tile_q[tslot & 1u];
            __syncwarp();
            if (lane == 0) mbar_arrive(tile_free + 8u * (tslot & 1u));
            tslot++;
            if (cur == G16_END) break;

#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int jj = 0; jj < 12; jj++)
#pragma unroll
                    for (int q = 0; q < 4; q++) acc[i][jj][q] = 0;

            u32 m0 = 0, m1 = 0;

            // Cold prologue: wait first stage once per tile (overlaps tile+1 ks=0,1 during epilogue).
            u32 stg_off = stg * G15_STAGE_BYTES;
            mbar_wait_fast<0>(full_m + stg * 8u, phase);
#pragma unroll
            for (int mi = 0; mi < 4; mi++) {
                ldmatrix_x4(a0_0 + stg_off + mi * 1024, af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
            }
            ldmatrix_x4(b0_0 + stg_off, bf[0][0], bf[0][1], bf[0][2], bf[0][3]);

#pragma unroll 1
            for (int ks = 0; ks < K_STEPS; ks++) {
                const u32 nstg = (stg == 2u) ? 0u : (stg + 1u);
                const u32 nph  = (stg == 2u) ? (phase ^ 1u) : phase;
                const u32 nxt_off = (stg == 2u) ? 0u : (stg_off + G15_STAGE_BYTES);
                const bool has_next = (ks + 1 < K_STEPS);
                const bool do_fold  = ((ks & 1) == 1);

                const u32 word = g16_stage_bk64(acc, af, bf, a0_0 + stg_off, b0_0 + stg_off,
                                                a0_0 + nxt_off, b0_0 + nxt_off,
                                                empty_m + stg * 8u, full_m + nstg * 8u, nph,
                                                has_next, do_fold, lane);
                stg = nstg;
                phase = nph;
                stg_off = nxt_off;
                if (do_fold) {
                    g16_tr_commit(word, static_cast<u32>(ks >> 1), tid, m0, m1, s_tr);
                }
            }

            u32 m[16];
            m[0] = m0;
            m[1] = m1;
#pragma unroll
            for (int i = 0; i < G16_STR_WORDS; i++) m[2 + i] = s_tr[i * 256u + tid];

            const u32 c_idx = cur / mt;
            const u32 r_raw = cur - c_idx * mt;
            const u32 r_idx = (c_idx & 1u) ? (mt - 1u - r_raw) : r_raw;
            const u32 row = r_idx * G15_BM + wm * 64 + (lane >> 2);
            const u32 col = c_idx * G15_BN + wn * 96 + 2 * (lane & 3);
            dev_jackpot_vals(m, row, col, pow_args.key, pow_args.bound7, bound, cand_count, cands);
            ntiles++;
        }

        if (tid == 0 && ntiles > 0) {
            atomicAdd(cand_count + 2, ntiles);
        }
    }
#endif
}

// -----------------------------------------------------------------------------
// Backend 2: Ampere / Ada sm_86 / sm_89 (pearl_gemm_sm80_hop)
// Persistent CTA 128x128, 4 warps, 2-stage cp.async + IMMA m16n8k32 + d_abort!
// -----------------------------------------------------------------------------
#define BK80 64
#define SROW80 80

template <int GEMM_K>
__global__ void __launch_bounds__(128, 2)
k_pearl_gemm_sm80_hop(const i8 *__restrict__ A, const i8 *__restrict__ B, u32 M, u32 N,
                      const u32 *__restrict__ pow_key, const u32 *__restrict__ bound,
                      u32 *__restrict__ cand_count, DevCandidate *__restrict__ cands,
                      const int *__restrict__ d_abort) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ __align__(16) i8 sA[2][128 * SROW80];
    __shared__ __align__(16) i8 sB[2][128 * SROW80];
    __shared__ TrWarp tr[4];
    __shared__ u32 s_tile;

    const u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const u32 warpRowA = (warp >> 1) * 64, warpRowB = (warp & 1) * 64;
    const u32 a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const u32 a_chunk = lane >> 4;
    const u32 b_row = (lane & 7) + (lane >> 4) * 8;
    const u32 b_chunk = (lane >> 3) & 1;

    const u32 mt = M / 128, nt = N / 128, total = mt * nt;
    const int KT = GEMM_K / BK80;
    auto addr = [](u32 row, u32 ch) -> u32 { return row * SROW80 + ch * 16; };

    u32 ntiles = 0;
    while (true) {
        if (tid == 0) {
            bool stop_now = (__ldcg(cand_count + 3) != 0u) || (d_abort && __ldcg(d_abort));
            s_tile = stop_now ? total : atomicAdd(cand_count + 1, 1u);
        }
        __syncthreads();
        const u32 tile = s_tile;
        if (tile >= total) break;

        const u32 bm = (tile % mt) * 128;
        const u32 bn = (tile / mt) * 128;
        const i8 *gA = A + (u64)bm * GEMM_K;
        const i8 *gB = B + (u64)bn * GEMM_K;

        auto load = [&](int stage, int kt) {
#pragma unroll
            for (int it = 0; it < 4; it++) {
                u32 idx = tid + it * 128;
                u32 row = idx >> 2, ch = idx & 3;
                cp_async16(&sA[stage][addr(row, ch)], gA + (u64)row * GEMM_K + kt * BK80 + ch * 16);
                cp_async16_stream(&sB[stage][addr(row, ch)], gB + (u64)row * GEMM_K + kt * BK80 + ch * 16);
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };

        int acc[4][8][4];
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 8; j++)
#pragma unroll
                for (int q = 0; q < 4; q++) acc[i][j][q] = 0;

        load(0, 0);
        for (int kt = 0; kt < KT; kt++) {
            int cur = kt & 1;
            if (kt + 1 < KT) {
                load(cur ^ 1, kt + 1);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();

            u32 sA_base = smem_u32(sA[cur]);
            u32 sB_base = smem_u32(sB[cur]);
#pragma unroll
            for (int kk = 0; kk < BK80 / 32; kk++) {
                u32 af[4][4];
#pragma unroll
                for (int mi = 0; mi < 4; mi++) {
                    ldmatrix_x4(sA_base + addr(warpRowA + mi * 16 + a_row, kk * 2 + a_chunk),
                                af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
                }
#pragma unroll
                for (int nj = 0; nj < 4; nj++) {
                    u32 b0, b1, b2, b3;
                    ldmatrix_x4(sB_base + addr(warpRowB + nj * 16 + b_row, kk * 2 + b_chunk), b0, b1, b2, b3);
#pragma unroll
                    for (int mi = 0; mi < 4; mi++) {
                        mma_s8_m16n8k32(acc[mi][2 * nj],     af[mi], b0, b1);
                        mma_s8_m16n8k32(acc[mi][2 * nj + 1], af[mi], b2, b3);
                    }
                }
            }
            __syncthreads();

            if (kt & 1) {
                u32 v[16];
#pragma unroll
                for (int ti = 0; ti < 4; ti++) {
#pragma unroll
                    for (int tj = 0; tj < 4; tj++) {
                        u32 x = 0;
#pragma unroll
                        for (int q = 0; q < 4; q++) {
                            x ^= (u32)acc[ti][2 * tj][q] ^ (u32)acc[ti][2 * tj + 1][q];
                        }
                        v[ti * 4 + tj] = x;
                    }
                }
                scatter_store_chunk(v, lane, tr[warp], (u32)(kt >> 1));
            }
        }
        __syncthreads();
        jackpot_tiles_cta(tid, 4, tr, bm, bn, pow_key, bound, cand_count, cands);
        __syncthreads();
        ntiles++;
    }
    if (tid == 0 && ntiles > 0) {
        atomicAdd(cand_count + 2, ntiles);
    }
#endif
}

// -----------------------------------------------------------------------------
// Backend 3: Turing sm_75 (pearl_gemm_sm75_hop)
// Persistent CTA 128x128, 4 warps, 24.8 KB smem => 2 CTAs/SM on 64 KB Turing!
// -----------------------------------------------------------------------------
#define BK75 64
#define SROW75 80

template <int GEMM_K>
__global__ void __launch_bounds__(128, 2)
k_pearl_gemm_sm75_hop(const i8 *__restrict__ A, const i8 *__restrict__ B, u32 M, u32 N,
                      const u32 *__restrict__ pow_key, const u32 *__restrict__ bound,
                      u32 *__restrict__ cand_count, DevCandidate *__restrict__ cands,
                      const int *__restrict__ d_abort) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    __shared__ __align__(16) i8 sA[128 * SROW75];
    __shared__ __align__(16) i8 sB[128 * SROW75];
    __shared__ TrWarp tr[4];
    __shared__ u32 s_tile;

    const u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const u32 warpRowA = (warp >> 1) * 64, warpRowB = (warp & 1) * 64;
    const u32 grp = lane >> 2;
    const u32 tid_g = lane & 3;

    const u32 mt = M / 128, nt = N / 128, total = mt * nt;
    const int KT = GEMM_K / BK75;

    u32 ntiles = 0;
    while (true) {
        if (tid == 0) {
            bool stop_now = (__ldcg(cand_count + 3) != 0u) || (d_abort && __ldcg(d_abort));
            s_tile = stop_now ? total : atomicAdd(cand_count + 1, 1u);
        }
        __syncthreads();
        const u32 tile = s_tile;
        if (tile >= total) break;

        const u32 bm = (tile % mt) * 128;
        const u32 bn = (tile / mt) * 128;
        const i8 *gA = A + (u64)bm * GEMM_K;
        const i8 *gB = B + (u64)bn * GEMM_K;

        auto load_stage = [&](int kt) {
#pragma unroll
            for (int it = 0; it < 4; it++) {
                u32 idx = tid + it * 128;
                u32 row = idx >> 2, ch = idx & 3;
                uint4 va = *(const uint4 *)(gA + (u64)row * GEMM_K + kt * BK75 + ch * 16);
                uint4 vb = *(const uint4 *)(gB + (u64)row * GEMM_K + kt * BK75 + ch * 16);
                *(uint4 *)(&sA[row * SROW75 + ch * 16]) = va;
                *(uint4 *)(&sB[row * SROW75 + ch * 16]) = vb;
            }
        };

        int acc[8][8][2];
#pragma unroll
        for (int i = 0; i < 8; i++)
#pragma unroll
            for (int j = 0; j < 8; j++) { acc[i][j][0] = 0; acc[i][j][1] = 0; }

        for (int kt = 0; kt < KT; kt++) {
            load_stage(kt);
            __syncthreads();

#pragma unroll
            for (int kk = 0; kk < BK75 / 16; kk++) {
                u32 k_off = kk * 16 + tid_g * 4;
                u32 af[8];
#pragma unroll
                for (int mi = 0; mi < 8; mi++) {
                    af[mi] = *(const u32 *)(&sA[(warpRowA + mi * 8 + grp) * SROW75 + k_off]);
                }
#pragma unroll
                for (int nj = 0; nj < 8; nj++) {
                    u32 bf = *(const u32 *)(&sB[(warpRowB + nj * 8 + grp) * SROW75 + k_off]);
#pragma unroll
                    for (int mi = 0; mi < 8; mi++) {
                        asm volatile(
                            "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                            : "+r"(acc[mi][nj][0]), "+r"(acc[mi][nj][1])
                            : "r"(af[mi]), "r"(bf));
                    }
                }
            }
            __syncthreads();

            if (kt & 1) {
                u32 v[16];
#pragma unroll
                for (int ti = 0; ti < 4; ti++) {
#pragma unroll
                    for (int tj = 0; tj < 4; tj++) {
                        u32 x = (u32)acc[2 * ti][2 * tj][0]     ^ (u32)acc[2 * ti][2 * tj][1] ^
                                (u32)acc[2 * ti][2 * tj + 1][0] ^ (u32)acc[2 * ti][2 * tj + 1][1] ^
                                (u32)acc[2 * ti + 1][2 * tj][0] ^ (u32)acc[2 * ti + 1][2 * tj][1] ^
                                (u32)acc[2 * ti + 1][2 * tj + 1][0] ^ (u32)acc[2 * ti + 1][2 * tj + 1][1];
                        v[ti * 4 + tj] = x;
                    }
                }
                scatter_store_chunk(v, lane, tr[warp], (u32)(kt >> 1));
            }
        }
        __syncthreads();
        jackpot_tiles_cta(tid, 4, tr, bm, bn, pow_key, bound, cand_count, cands);
        __syncthreads();
        ntiles++;
    }
    if (tid == 0 && ntiles > 0) {
        atomicAdd(cand_count + 2, ntiles);
    }
#endif
}

// -----------------------------------------------------------------------------
// Host CUDA error helper & TMA descriptor builder
// -----------------------------------------------------------------------------
static void cuda_check(cudaError_t err, const char *what) {
    if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << what << ": " << cudaGetErrorString(err) << " (" << static_cast<int>(err) << ")";
        throw std::runtime_error(oss.str());
    }
}

using CuTensorMapEncodeTiledFn = CUresult (*)(
    CUtensorMap *tensorMap,
    CUtensorMapDataType tensorDataType,
    cuuint32_t tensorRank,
    void *globalAddress,
    const cuuint64_t *globalDim,
    const cuuint64_t *globalStrides,
    const cuuint32_t *boxDim,
    const cuuint32_t *elementStrides,
    CUtensorMapInterleave interleave,
    CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2Promotion,
    CUtensorMapFloatOOBfill oobFill);

static CuTensorMapEncodeTiledFn load_tma_encode_fn() {
    static CuTensorMapEncodeTiledFn fn = nullptr;
    if (fn) return fn;
    void *ptr = nullptr;
    cudaDriverEntryPointQueryResult qres{};
    cudaError_t err = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &qres);
    if (err == cudaSuccess && ptr) {
        fn = reinterpret_cast<CuTensorMapEncodeTiledFn>(ptr);
        return fn;
    }
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (lib) {
        fn = reinterpret_cast<CuTensorMapEncodeTiledFn>(dlsym(lib, "cuTensorMapEncodeTiled"));
    }
    if (!fn) throw std::runtime_error("failed to resolve cuTensorMapEncodeTiled from CUDA driver");
    return fn;
}

static TmaDesc make_tma_2d(void *dev_ptr, uint64_t rows, uint64_t cols,
                           uint32_t box_rows, uint32_t box_cols,
                           CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2_prom) {
    auto encode = load_tma_encode_fn();
    TmaDesc desc{};
    cuuint64_t dims[2] = {cols, rows};
    cuuint64_t strides[1] = {cols};
    cuuint32_t box[2] = {box_cols, box_rows};
    cuuint32_t elem[2] = {1, 1};
    CUresult r = encode(reinterpret_cast<CUtensorMap *>(&desc),
                        CU_TENSOR_MAP_DATA_TYPE_UINT8,
                        2, dev_ptr, dims, strides, box, elem,
                        CU_TENSOR_MAP_INTERLEAVE_NONE,
                        swizzle,
                        l2_prom,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) {
        std::ostringstream oss;
        oss << "cuTensorMapEncodeTiled failed with CUresult=" << static_cast<int>(r);
        throw std::runtime_error(oss.str());
    }
    return desc;
}

// -----------------------------------------------------------------------------
// GPU enumeration & profile resolution
// -----------------------------------------------------------------------------
const char *backend_name(KernelBackend b) {
    switch (b) {
        case KernelBackend::SM120_TMA_G16: return "sm120-tma-g16";
        case KernelBackend::SM80_CPASYNC:  return "sm80-cpasync";
        case KernelBackend::SM75_TURING:   return "sm75-turing-imma";
    }
    return "unknown";
}

std::vector<GpuInfo> enumerate_gpus() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) return {};
    std::vector<GpuInfo> list;
    list.reserve(count);
    for (int i = 0; i < count; i++) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, i) != cudaSuccess) continue;
        GpuInfo info;
        info.ordinal = i;
        info.name = p.name;
        info.sm_major = p.major;
        info.sm_minor = p.minor;
        info.sm_count = p.multiProcessorCount;
        info.l2_bytes = static_cast<size_t>(p.l2CacheSize);
        info.l2_persist_max_bytes = static_cast<size_t>(p.persistingL2CacheMaxSize);
        info.total_mem_bytes = p.totalGlobalMem;
        char bus[32];
        std::snprintf(bus, sizeof(bus), "%04x:%02x:%02x.0", p.pciDomainID, p.pciBusID, p.pciDeviceID);
        info.pci_bus_id = bus;
        list.push_back(std::move(info));
    }
    return list;
}

GpuProfile resolve_gpu_profile(const GpuInfo &info, int opt_k, int opt_m, int opt_n, int force_backend) {
    GpuProfile prof;
    if (force_backend >= 0 && force_backend <= 2) {
        prof.backend = static_cast<KernelBackend>(force_backend);
    } else if (info.sm_major >= 12) {
        prof.backend = KernelBackend::SM120_TMA_G16;
    } else if (info.sm_major >= 8) {
        prof.backend = KernelBackend::SM80_CPASYNC;
    } else {
        prof.backend = KernelBackend::SM75_TURING;
    }

    if (prof.backend == KernelBackend::SM120_TMA_G16) {
        if (info.name.find("5070 Ti") != std::string::npos || info.l2_bytes >= (48u << 20)) {
            prof.k = 4096;
            prof.m = 7680;   // searchM=7680 (logicalM=7681), A'=30MB LRU-hot in 48MB L2 + 70*1200 exact waves!
            prof.n = 537600;
            prof.source = "builtin-5070ti/bigL2";
        } else {
            prof.k = 2048;
            prof.m = 9216;
            prof.n = 130560;
            prof.source = "builtin-5060/32MB";
        }
    } else if (prof.backend == KernelBackend::SM80_CPASYNC) {
        prof.k = 2048;
        prof.m = (info.l2_bytes >= (24u << 20)) ? 8192 : 2048;
        prof.n = 65536;
        prof.source = "builtin-sm8x";
    } else {
        prof.k = 2048;
        prof.m = 2048;
        prof.n = 32768;
        prof.source = "builtin-sm75";
    }

    if (opt_k > 0) {
        if (opt_k != 2048 && opt_k != 4096 && opt_k != 8192 && opt_k != 16384) {
            throw std::runtime_error("supported --k values are 2048, 4096, 8192, or 16384");
        }
        prof.k = opt_k;
        prof.source += "+cli-k";
    }
    if (opt_m > 0) { prof.m = opt_m; prof.source += "+cli-m"; }
    if (opt_n > 0) { prof.n = opt_n; prof.source += "+cli-n"; }

    int m_align = (prof.backend == KernelBackend::SM120_TMA_G16) ? G15_BM : 128;
    int n_align = (prof.backend == KernelBackend::SM120_TMA_G16) ? G15_BN : 128;
    if (prof.m < m_align) prof.m = m_align;
    if (prof.n < n_align) prof.n = n_align;
    prof.m = (prof.m / m_align) * m_align;
    prof.n = (prof.n / n_align) * n_align;

    if (info.total_mem_bytes > 0) {
        size_t need = static_cast<size_t>(prof.m) * prof.k + static_cast<size_t>(prof.n) * prof.k + (512ull << 20);
        while (need > info.total_mem_bytes * 7 / 10 && prof.n > n_align * 4) {
            prof.n = ((prof.n / 2) / n_align) * n_align;
            need = static_cast<size_t>(prof.m) * prof.k + static_cast<size_t>(prof.n) * prof.k + (512ull << 20);
            prof.source += "+vram-clamp";
        }
    }
    return prof;
}

// -----------------------------------------------------------------------------
// PearlGpu implementation (TMA + FILL=+64 non-negative + logicalM = searchM + 1)
// -----------------------------------------------------------------------------
struct PearlGpu::Impl {
    int device_id = 0;
    cudaStream_t compute_stream = nullptr;
    cudaStream_t prep_stream = nullptr;

    volatile int *h_abort = nullptr;
    int *d_abort = nullptr;

    i8 *d_a_prime[2] = {nullptr, nullptr};
    i8 *d_b_prime = nullptr;
    unsigned char *d_pfps = nullptr;
    u32 *d_ws16 = nullptr;
    size_t ws16_bytes = 0;

    u32 *d_tree_b = nullptr;
    size_t tree_b_bytes = 0;
    std::vector<size_t> tree_b_offs;

    u32 *d_tree_a = nullptr;
    size_t tree_a_bytes = 0;

    TmaDesc tmA[2]{};
    TmaDesc tmB{};
    bool has_tma = false;

    size_t l2_window_bytes = 0;

    struct Slot {
        u32 *d_small = nullptr;
        u32 *h_small = nullptr;
        DevCandidate *d_cands = nullptr;
        DevCandidate *h_cands = nullptr;
        cudaEvent_t prep_done = nullptr;
        cudaEvent_t done = nullptr;
        std::chrono::steady_clock::time_point launched_at{};
        bool busy = false;
    };
    Slot slots[2];
    uint64_t launches = 0;
    std::chrono::steady_clock::time_point last_collect_at{};
    bool has_last_collect = false;

    u32 *d_job_small = nullptr;
    u32 *h_job_small = nullptr;

    static constexpr size_t G16_SMEM_BYTES =
        G16_STAGES * (G15_BM + G15_BN) * 64 + 256 + G16_STR_WORDS * 256 * sizeof(u32);
    static_assert(G16_SMEM_BYTES <= 101376, "sm_120a dynamic smem limit exceeded");
};

template <typename KernelFn>
static void configure_g16_smem(KernelFn fn, size_t smem_bytes, const char *tag) {
    cuda_check(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(smem_bytes)), tag);
    cuda_check(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100), tag);
}

PearlGpu::PearlGpu(int device_id, const GpuProfile &prof, bool blocking_sync, int l2_persist_mode)
    : impl_(std::make_unique<Impl>()), prof_(prof), blocking_sync_(blocking_sync) {
    impl_->device_id = device_id;
    cuda_check(cudaSetDevice(device_id), "cudaSetDevice");

    unsigned int dev_flags = cudaDeviceMapHost | (blocking_sync ? cudaDeviceScheduleBlockingSync : cudaDeviceScheduleSpin);
    cudaError_t ferr = cudaSetDeviceFlags(dev_flags);
    if (ferr != cudaSuccess && ferr != cudaErrorSetOnActiveProcess) {
        cuda_check(ferr, "cudaSetDeviceFlags");
    }
    cudaGetLastError();

    auto gpus = enumerate_gpus();
    bool found = false;
    for (const auto &g : gpus) {
        if (g.ordinal == device_id) { info_ = g; found = true; break; }
    }
    if (!found) throw std::runtime_error("CUDA device not found");

    if (prof_.backend == KernelBackend::SM120_TMA_G16) {
        config_ = PearlConfig::per_thread_8x24(static_cast<uint32_t>(prof_.k));
    } else {
        config_ = PearlConfig::default_16x16(static_cast<uint32_t>(prof_.k));
    }

    int least_pri = 0, greatest_pri = 0;
    cudaDeviceGetStreamPriorityRange(&least_pri, &greatest_pri);
    cuda_check(cudaStreamCreateWithPriority(&impl_->compute_stream, cudaStreamNonBlocking, greatest_pri),
               "cudaStreamCreateWithPriority(compute)");
    cuda_check(cudaStreamCreateWithPriority(&impl_->prep_stream, cudaStreamNonBlocking, least_pri),
               "cudaStreamCreateWithPriority(prep)");

    cuda_check(cudaHostAlloc(reinterpret_cast<void **>(const_cast<int **>(&impl_->h_abort)),
                             sizeof(int), cudaHostAllocMapped), "cudaHostAlloc(h_abort)");
    *impl_->h_abort = 0;
    cuda_check(cudaHostGetDevicePointer(&impl_->d_abort,
                                        const_cast<int *>(impl_->h_abort), 0), "cudaHostGetDevicePointer(d_abort)");

    size_t bytes_a = static_cast<size_t>(search_m()) * static_cast<size_t>(prof_.k);
    size_t bytes_b = static_cast<size_t>(prof_.n) * static_cast<size_t>(prof_.k);
    cuda_check(cudaMalloc(&impl_->d_a_prime[0], bytes_a), "cudaMalloc(A'[0])");
    bool l2_allows_dbl_a = (info_.l2_bytes > 0) && ((bytes_a * 2 + (6u << 20)) <= info_.l2_bytes);
    if (l2_allows_dbl_a && cudaMalloc(&impl_->d_a_prime[1], bytes_a) == cudaSuccess) {
        double_buffered_a_ = true;
    } else {
        cudaGetLastError();
        impl_->d_a_prime[1] = impl_->d_a_prime[0];
        double_buffered_a_ = false;
    }
    cuda_check(cudaMalloc(&impl_->d_b_prime, bytes_b), "cudaMalloc(B')");
    cuda_check(cudaMalloc(&impl_->d_pfps, 2 * 16384), "cudaMalloc(pfps)");

    const bool enable_l2_persist = (l2_persist_mode < 0)
        ? !(prof_.backend == KernelBackend::SM120_TMA_G16 && info_.l2_bytes >= (48u << 20))
        : (l2_persist_mode > 0);
    if (enable_l2_persist && info_.sm_major >= 8 && info_.l2_persist_max_bytes > 0) {
        size_t persist_bytes = std::min(bytes_a, info_.l2_persist_max_bytes);
        size_t cap = (info_.l2_bytes * 3) / 4;
        if (cap > 0) persist_bytes = std::min(persist_bytes, cap);
        int max_win = 0;
        if (cudaDeviceGetAttribute(&max_win, cudaDevAttrMaxAccessPolicyWindowSize, device_id) == cudaSuccess &&
            max_win > 0) {
            persist_bytes = std::min(persist_bytes, static_cast<size_t>(max_win));
        } else {
            cudaGetLastError();
        }
        if (persist_bytes >= (1u << 20)) {
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_bytes) == cudaSuccess) {
                l2_persist_bytes_ = persist_bytes;
                impl_->l2_window_bytes = persist_bytes;
                if (!double_buffered_a_) {
                    cudaStreamAttrValue attr{};
                    attr.accessPolicyWindow.base_ptr = impl_->d_a_prime[0];
                    attr.accessPolicyWindow.num_bytes = impl_->l2_window_bytes;
                    attr.accessPolicyWindow.hitRatio = 1.0f;
                    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
                    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
                    if (cudaStreamSetAttribute(impl_->compute_stream,
                                               cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
                        cudaGetLastError();
                    }
                }
            } else {
                cudaGetLastError();
            }
        }
    }

    if (prof_.backend == KernelBackend::SM120_TMA_G16) {
        switch (prof_.k) {
            case 2048:  configure_g16_smem(k_pearl_gemm16_hop<2048>,  Impl::G16_SMEM_BYTES, "smem g16_2048");  break;
            case 4096:  configure_g16_smem(k_pearl_gemm16_hop<4096>,  Impl::G16_SMEM_BYTES, "smem g16_4096");  break;
            case 8192:  configure_g16_smem(k_pearl_gemm16_hop<8192>,  Impl::G16_SMEM_BYTES, "smem g16_8192");  break;
            case 16384: configure_g16_smem(k_pearl_gemm16_hop<16384>, Impl::G16_SMEM_BYTES, "smem g16_16384"); break;
            default: throw std::runtime_error("unsupported k");
        }
        impl_->tmA[0] = make_tma_2d(impl_->d_a_prime[0], search_m(), prof_.k, G15_BM, 64,
                                    CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
        impl_->tmA[1] = make_tma_2d(impl_->d_a_prime[1], search_m(), prof_.k, G15_BM, 64,
                                    CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
        impl_->tmB    = make_tma_2d(impl_->d_b_prime, prof_.n, prof_.k, G15_BN, 64,
                                    CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
        impl_->has_tma = true;
    }

    cuda_check(cudaMalloc(&impl_->d_job_small, 64 * sizeof(u32)), "cudaMalloc(job_small)");
    cuda_check(cudaHostAlloc(&impl_->h_job_small, 64 * sizeof(u32), cudaHostAllocDefault), "cudaHostAlloc(job_small)");

    for (int i = 0; i < 2; i++) {
        auto &s = impl_->slots[i];
        cuda_check(cudaMalloc(&s.d_small, 64 * sizeof(u32)), "cudaMalloc(slot.d_small)");
        cuda_check(cudaHostAlloc(&s.h_small, 64 * sizeof(u32), cudaHostAllocDefault), "cudaHostAlloc(slot.h_small)");
        cuda_check(cudaMalloc(&s.d_cands, MAX_CANDIDATES * sizeof(DevCandidate)), "cudaMalloc(slot.d_cands)");
        cuda_check(cudaHostAlloc(&s.h_cands, MAX_CANDIDATES * sizeof(DevCandidate), cudaHostAllocDefault),
                   "cudaHostAlloc(slot.h_cands)");
        cuda_check(cudaEventCreateWithFlags(&s.prep_done, cudaEventDisableTiming), "cudaEventCreate(prep_done)");
        cuda_check(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming), "cudaEventCreate(done)");
        s.busy = false;
    }
}

PearlGpu::~PearlGpu() {
    if (!impl_) return;
    cudaSetDevice(impl_->device_id);
    if (impl_->h_abort) {
        *impl_->h_abort = 1;
        __sync_synchronize();
    }
    if (impl_->prep_stream) cudaStreamSynchronize(impl_->prep_stream);
    if (impl_->compute_stream) cudaStreamSynchronize(impl_->compute_stream);

    if (impl_->l2_window_bytes > 0 && impl_->compute_stream) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0;
        cudaStreamSetAttribute(impl_->compute_stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        cudaCtxResetPersistingL2Cache();
    }

    for (int i = 0; i < 2; i++) {
        auto &s = impl_->slots[i];
        if (s.prep_done) cudaEventDestroy(s.prep_done);
        if (s.done) cudaEventDestroy(s.done);
        if (s.d_small) cudaFree(s.d_small);
        if (s.h_small) cudaFreeHost(s.h_small);
        if (s.d_cands) cudaFree(s.d_cands);
        if (s.h_cands) cudaFreeHost(s.h_cands);
    }
    if (impl_->d_job_small) cudaFree(impl_->d_job_small);
    if (impl_->h_job_small) cudaFreeHost(impl_->h_job_small);
    if (impl_->d_tree_b) cudaFree(impl_->d_tree_b);
    if (impl_->d_tree_a) cudaFree(impl_->d_tree_a);
    if (impl_->d_ws16) cudaFree(impl_->d_ws16);
    if (impl_->d_pfps) cudaFree(impl_->d_pfps);
    if (impl_->d_a_prime[1] && impl_->d_a_prime[1] != impl_->d_a_prime[0]) cudaFree(impl_->d_a_prime[1]);
    if (impl_->d_a_prime[0]) cudaFree(impl_->d_a_prime[0]);
    if (impl_->d_b_prime) cudaFree(impl_->d_b_prime);
    if (impl_->h_abort) cudaFreeHost(const_cast<int *>(impl_->h_abort));
    if (impl_->prep_stream) cudaStreamDestroy(impl_->prep_stream);
    if (impl_->compute_stream) cudaStreamDestroy(impl_->compute_stream);
}

uint64_t PearlGpu::macs_per_cta_tile() const {
    if (prof_.backend == KernelBackend::SM120_TMA_G16) {
        return static_cast<uint64_t>(G15_BM) * static_cast<uint64_t>(G15_BN) * static_cast<uint64_t>(prof_.k);
    }
    return 128ull * 128ull * static_cast<uint64_t>(prof_.k);
}

void PearlGpu::set_abort(bool abort_flag) {
    if (!impl_ || !impl_->h_abort) return;
    *impl_->h_abort = abort_flag ? 1 : 0;
    __sync_synchronize();
}

bool PearlGpu::is_abort_set() const {
    return (impl_ && impl_->h_abort) ? (*impl_->h_abort != 0) : false;
}

void PearlGpu::drain_stream() {
    cuda_check(cudaSetDevice(impl_->device_id), "cudaSetDevice");
    cuda_check(cudaStreamSynchronize(impl_->prep_stream), "cudaStreamSynchronize(prep)");
    cuda_check(cudaStreamSynchronize(impl_->compute_stream), "cudaStreamSynchronize(compute)");
    impl_->slots[0].busy = false;
    impl_->slots[1].busy = false;
}

bool PearlGpu::build_zero_tree_gpu(const std::array<uint8_t, 32> &key, int count,
                                   bool is_b_tree, int max_download_nodes) {
    if (is_abort_set()) return false;
    cuda_check(cudaSetDevice(impl_->device_id), "cudaSetDevice");
    b3_key_words(key.data(), impl_->h_job_small);
    impl_->h_job_small[16] = 0u;
    cuda_check(cudaMemcpyAsync(impl_->d_job_small, impl_->h_job_small, 32,
                               cudaMemcpyHostToDevice, impl_->prep_stream), "upload tree key");
    cuda_check(cudaMemcpyAsync(impl_->d_job_small + 16, impl_->h_job_small + 16, sizeof(u32),
                               cudaMemcpyHostToDevice, impl_->prep_stream), "reset job abort flag");

    std::vector<int> sizes = {count};
    while (sizes.back() > 2) sizes.push_back((sizes.back() + 1) / 2);

    size_t total_nodes = 0;
    for (int s : sizes) total_nodes += static_cast<size_t>(s);
    size_t total_bytes = total_nodes * 32;

    u32 *&dev_buf = is_b_tree ? impl_->d_tree_b : impl_->d_tree_a;
    size_t &buf_bytes = is_b_tree ? impl_->tree_b_bytes : impl_->tree_a_bytes;
    if (!dev_buf || buf_bytes < total_bytes) {
        if (dev_buf) cudaFree(dev_buf);
        cuda_check(cudaMalloc(&dev_buf, total_bytes), "cudaMalloc(tree)");
        buf_bytes = total_bytes;
    }

    std::vector<size_t> word_offs(sizes.size());
    word_offs[0] = 0;
    for (size_t l = 1; l < sizes.size(); l++) {
        word_offs[l] = word_offs[l - 1] + static_cast<size_t>(sizes[l - 1]) * 8;
    }

    k_b3_zero_chunk_cvs<<<(count + 127) / 128, 128, 0, impl_->prep_stream>>>(
        impl_->d_job_small, 0ULL, static_cast<u32>(count), dev_buf + word_offs[0],
        impl_->d_abort, impl_->d_job_small + 16);
    for (size_t l = 1; l < sizes.size(); l++) {
        k_b3_parents<<<(sizes[l] + 127) / 128, 128, 0, impl_->prep_stream>>>(
            impl_->d_job_small, dev_buf + word_offs[l - 1],
            static_cast<u32>(sizes[l - 1]), dev_buf + word_offs[l],
            impl_->d_abort, impl_->d_job_small + 16);
    }
    cuda_check(cudaMemcpyAsync(impl_->h_job_small + 16, impl_->d_job_small + 16, sizeof(u32),
                               cudaMemcpyDeviceToHost, impl_->prep_stream), "read tree abort flag");
    cuda_check(cudaStreamSynchronize(impl_->prep_stream), "sync(zero_tree)");
    if (impl_->h_job_small[16] != 0u || is_abort_set()) {
        return false;
    }

    std::vector<std::vector<uint32_t>> levels(sizes.size());
    for (size_t l = 0; l < sizes.size(); l++) {
        if (sizes[l] > max_download_nodes) continue;
        if (is_abort_set()) return false;
        levels[l].resize(static_cast<size_t>(sizes[l]) * 8);
        cuda_check(cudaMemcpy(levels[l].data(), dev_buf + word_offs[l],
                              levels[l].size() * sizeof(u32), cudaMemcpyDeviceToHost), "download tree level");
    }

    auto make_signal_chunk = []() {
        return std::vector<uint8_t>(B3_CHUNK_LEN, static_cast<uint8_t>(SIGNAL));
    };

    if (is_b_tree) {
        impl_->tree_b_offs = word_offs;
        int dev_id = impl_->device_id;
        u32 *tree_ptr = impl_->d_tree_b;
        auto offs_copy = word_offs;
        tree_b_.init_from_layers(
            key, std::move(levels), count,
            [make_signal_chunk](int64_t) { return make_signal_chunk(); },
            [dev_id, tree_ptr, offs_copy](int level, int64_t idx) {
                cudaSetDevice(dev_id);
                std::array<uint32_t, 8> nd{};
                cuda_check(cudaMemcpy(nd.data(), tree_ptr + offs_copy[level] + static_cast<size_t>(idx) * 8,
                                      32, cudaMemcpyDeviceToHost), "fetch tree_b node");
                return nd;
            });
    } else {
        auto *nonce_ptr = &cur_nonce_bytes_;
        int64_t nonce_leaf = (static_cast<int64_t>(search_m()) * prof_.k) / static_cast<int64_t>(B3_CHUNK_LEN);
        tree_a_.init_from_layers(
            key, std::move(levels), count,
            [make_signal_chunk, nonce_ptr, nonce_leaf](int64_t idx) {
                auto c = make_signal_chunk();
                if (idx == nonce_leaf) std::memcpy(c.data(), nonce_ptr->data(), 8);
                return c;
            },
            nullptr);
    }
    return true;
}

void PearlGpu::generate_noised_gpu(const std::array<uint8_t, 32> &seed,
                                   const std::array<uint8_t, 32> &label,
                                   int rows, bool is_a, void *stream_ptr) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    b3_key_words(seed.data(), impl_->h_job_small);
    b3_key_words(label.data(), impl_->h_job_small + 8);
    impl_->h_job_small[16] = 0u;
    cuda_check(cudaMemcpyAsync(impl_->d_job_small, impl_->h_job_small, 17 * sizeof(u32),
                               cudaMemcpyHostToDevice, st), "upload noise seed/label");
    i8 *out = is_a ? impl_->d_a_prime[0] : impl_->d_b_prime;
    u32 prep_grid = static_cast<u32>(((prof_.k >> 3) + NF_THREADS - 1) / NF_THREADS);
    k_noise_prep_pfps<<<prep_grid, NF_THREADS, 0, st>>>(
        impl_->d_job_small, impl_->d_job_small + 8, static_cast<u32>(prof_.k), impl_->d_pfps);
    u32 grid = static_cast<u32>((rows + NF_ROWS - 1) / NF_ROWS);
    k_noise_fused<<<grid, NF_THREADS, 0, st>>>(
        impl_->d_job_small, impl_->d_job_small + 8, impl_->d_pfps, static_cast<u32>(rows),
        static_cast<u32>(prof_.k), out, impl_->d_abort, impl_->d_job_small + 16);
}

bool PearlGpu::set_job(const uint8_t header76[76], uint64_t job_seq) {
    cuda_check(cudaSetDevice(impl_->device_id), "cudaSetDevice");
    drain_stream();
    has_job_ = false;
    impl_->has_last_collect = false;
    if (is_abort_set()) return false;

    job_key_ = PearlPow::job_key(header76, config_);
    int chunks_a = static_cast<int>((static_cast<int64_t>(logical_m()) * prof_.k) / B3_CHUNK_LEN);
    int chunks_b = static_cast<int>((static_cast<int64_t>(prof_.n) * prof_.k) / B3_CHUNK_LEN);

    if (!build_zero_tree_gpu(job_key_, chunks_b, true, 4096)) return false;
    if (!build_zero_tree_gpu(job_key_, chunks_a, false, INT32_MAX)) return false;

    std::array<uint8_t, 32> zero_ha{};
    auto [b_seed, _unused] = PearlPow::commitments(job_key_, zero_ha, tree_b_.root(),
                                                   static_cast<uint32_t>(logical_m()),
                                                   static_cast<uint32_t>(prof_.n), true);
    b_seed_ = b_seed;

    generate_noised_gpu(b_seed_, PearlPow::label_b(), prof_.n, false, impl_->prep_stream);
    cuda_check(cudaMemcpyAsync(impl_->h_job_small + 16, impl_->d_job_small + 16, sizeof(u32),
                               cudaMemcpyDeviceToHost, impl_->prep_stream), "read B noise abort flag");
    cuda_check(cudaStreamSynchronize(impl_->prep_stream), "sync(set_job B noise)");
    if (impl_->h_job_small[16] != 0u || is_abort_set()) {
        return false;
    }

    current_job_seq_ = job_seq;
    has_job_ = true;
    return true;
}

std::array<uint8_t, 32> PearlGpu::set_tree_nonce(const std::array<uint8_t, 8> &nb) {
    cur_nonce_bytes_ = nb;
    int64_t nonce_leaf = (static_cast<int64_t>(search_m()) * prof_.k) / static_cast<int64_t>(B3_CHUNK_LEN);
    std::vector<uint8_t> c_nonce(B3_CHUNK_LEN, static_cast<uint8_t>(SIGNAL));
    std::memcpy(c_nonce.data(), nb.data(), 8);
    uint32_t kw[8], cv[8];
    b3_key_words(job_key_.data(), kw);
    b3_chunk_cv(kw, B3_KEYED_HASH, c_nonce.data(), c_nonce.size(),
                static_cast<uint64_t>(nonce_leaf), false, cv);
    tree_a_.update_leaf(nonce_leaf, cv);
    return PearlPow::commitments(job_key_, tree_a_.root(), tree_b_.root(),
                                 static_cast<uint32_t>(logical_m()),
                                 static_cast<uint32_t>(prof_.n), true).second;
}

PendingAttempt PearlGpu::launch_pipelined(uint64_t nonce, const U256 &bound) {
    if (!has_job_) throw std::runtime_error("set_job must be called before launch");
    cuda_check(cudaSetDevice(impl_->device_id), "cudaSetDevice");

    int si = static_cast<int>(impl_->launches & 1);
    auto &slot = impl_->slots[si];
    if (slot.busy) throw std::runtime_error("collect pending attempt before reusing slot");
    impl_->launches++;

    auto nb = nonce_bytes(nonce);
    auto a_seed = set_tree_nonce(nb);

    b3_key_words(a_seed.data(), slot.h_small);
    b3_key_words(PearlPow::label_a().data(), slot.h_small + 8);
    for (int i = 0; i < 8; i++) slot.h_small[16 + i] = bound.w[i];
    slot.h_small[24] = 0;
    slot.h_small[25] = 0;
    slot.h_small[26] = 0;
    slot.h_small[27] = 0;

    cudaStream_t prep_st = double_buffered_a_ ? impl_->prep_stream : impl_->compute_stream;
    cuda_check(cudaMemcpyAsync(slot.d_small, slot.h_small, 28 * sizeof(u32),
                               cudaMemcpyHostToDevice, prep_st), "upload slot params");

    u32 prep_grid = static_cast<u32>(((prof_.k >> 3) + NF_THREADS - 1) / NF_THREADS);
    k_noise_prep_pfps<<<prep_grid, NF_THREADS, 0, prep_st>>>(
        slot.d_small, slot.d_small + 8, static_cast<u32>(prof_.k), impl_->d_pfps);
    u32 nf_grid = static_cast<u32>((search_m() + NF_ROWS - 1) / NF_ROWS);
    i8 *a_buf = impl_->d_a_prime[si];
    k_noise_fused<<<nf_grid, NF_THREADS, 0, prep_st>>>(
        slot.d_small, slot.d_small + 8, impl_->d_pfps, static_cast<u32>(search_m()),
        static_cast<u32>(prof_.k), a_buf, nullptr, nullptr);

    if (double_buffered_a_) {
        cuda_check(cudaEventRecord(slot.prep_done, prep_st), "cudaEventRecord(prep_done)");
        cuda_check(cudaStreamWaitEvent(impl_->compute_stream, slot.prep_done, 0),
                   "cudaStreamWaitEvent(compute->prep)");
    }

    if (double_buffered_a_ && impl_->l2_window_bytes > 0) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr = a_buf;
        attr.accessPolicyWindow.num_bytes = impl_->l2_window_bytes;
        attr.accessPolicyWindow.hitRatio = 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        if (cudaStreamSetAttribute(impl_->compute_stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
            cudaGetLastError();
        }
    }

    slot.launched_at = std::chrono::steady_clock::now();

    if (prof_.backend == KernelBackend::SM120_TMA_G16) {
        PearlPowArgs pow_args{};
        for (int i = 0; i < 8; i++) pow_args.key[i] = slot.h_small[i];
        pow_args.bound7 = slot.h_small[23];
        auto launch16 = [&](auto k_tag) {
            constexpr int KK = decltype(k_tag)::value;
            k_pearl_gemm16_hop<KK><<<info_.sm_count, G16_THREADS, Impl::G16_SMEM_BYTES, impl_->compute_stream>>>(
                impl_->tmA[si], impl_->tmB, static_cast<u32>(search_m()), static_cast<u32>(prof_.n),
                impl_->d_ws16, pow_args, slot.d_small + 16, slot.d_small + 24, slot.d_cands, impl_->d_abort);
        };
        switch (prof_.k) {
            case 2048:  launch16(std::integral_constant<int, 2048>{});  break;
            case 4096:  launch16(std::integral_constant<int, 4096>{});  break;
            case 8192:  launch16(std::integral_constant<int, 8192>{});  break;
            case 16384: launch16(std::integral_constant<int, 16384>{}); break;
            default: throw std::runtime_error("unsupported k");
        }
    } else if (prof_.backend == KernelBackend::SM80_CPASYNC) {
        int grid = info_.sm_count * 2;
        auto launch80 = [&](auto k_tag) {
            constexpr int KK = decltype(k_tag)::value;
            k_pearl_gemm_sm80_hop<KK><<<grid, 128, 0, impl_->compute_stream>>>(
                a_buf, impl_->d_b_prime, static_cast<u32>(search_m()), static_cast<u32>(prof_.n),
                slot.d_small, slot.d_small + 16, slot.d_small + 24, slot.d_cands, impl_->d_abort);
        };
        switch (prof_.k) {
            case 2048:  launch80(std::integral_constant<int, 2048>{});  break;
            case 4096:  launch80(std::integral_constant<int, 4096>{});  break;
            case 8192:  launch80(std::integral_constant<int, 8192>{});  break;
            case 16384: launch80(std::integral_constant<int, 16384>{}); break;
            default: throw std::runtime_error("unsupported k");
        }
    } else {
        int grid = info_.sm_count * 2;
        auto launch75 = [&](auto k_tag) {
            constexpr int KK = decltype(k_tag)::value;
            k_pearl_gemm_sm75_hop<KK><<<grid, 128, 0, impl_->compute_stream>>>(
                a_buf, impl_->d_b_prime, static_cast<u32>(search_m()), static_cast<u32>(prof_.n),
                slot.d_small, slot.d_small + 16, slot.d_small + 24, slot.d_cands, impl_->d_abort);
        };
        switch (prof_.k) {
            case 2048:  launch75(std::integral_constant<int, 2048>{});  break;
            case 4096:  launch75(std::integral_constant<int, 4096>{});  break;
            case 8192:  launch75(std::integral_constant<int, 8192>{});  break;
            case 16384: launch75(std::integral_constant<int, 16384>{}); break;
            default: throw std::runtime_error("unsupported k");
        }
    }

    cuda_check(cudaGetLastError(), "gemm kernel launch");
    cuda_check(cudaMemcpyAsync(slot.h_small + 24, slot.d_small + 24, 4 * sizeof(u32),
                               cudaMemcpyDeviceToHost, impl_->compute_stream), "read counters");
    cuda_check(cudaEventRecord(slot.done, impl_->compute_stream), "cudaEventRecord(done)");
    slot.busy = true;

    PendingAttempt p;
    p.slot_index = si;
    p.nonce = nonce;
    p.a_seed = a_seed;
    p.job_seq = current_job_seq_;
    return p;
}

AttemptResult PearlGpu::collect_pipelined(const PendingAttempt &p) {
    cuda_check(cudaSetDevice(impl_->device_id), "cudaSetDevice");
    auto &slot = impl_->slots[p.slot_index];

    auto start_t = (impl_->has_last_collect && impl_->last_collect_at > slot.launched_at)
                       ? impl_->last_collect_at
                       : slot.launched_at;

    if (blocking_sync_) {
        cuda_check(cudaEventSynchronize(slot.done), "cudaEventSynchronize(done)");
    } else {
        while (cudaEventQuery(slot.done) == cudaErrorNotReady) {
            if (is_abort_set() || ema_attempt_us_ < 3000.0) {
                std::this_thread::yield();
                continue;
            }
            double elapsed_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start_t).count();
            double rem_us = ema_attempt_us_ - elapsed_us - 1500.0;
            if (rem_us > 1000.0) {
                std::this_thread::sleep_for(std::chrono::microseconds(
                    static_cast<int64_t>(std::min(rem_us * 0.5, 2000.0))));
            } else {
                std::this_thread::yield();
            }
        }
    }
    auto done_t = std::chrono::steady_clock::now();
    double dur_us = std::chrono::duration<double, std::micro>(done_t - start_t).count();
    impl_->last_collect_at = done_t;
    impl_->has_last_collect = true;

    u32 *counters = slot.h_small + 24;

    AttemptResult res;
    res.nonce = p.nonce;
    res.a_seed = p.a_seed;
    res.tiles_done = counters[2];
    res.macs_done = static_cast<uint64_t>(res.tiles_done) * macs_per_cta_tile();
    uint32_t expected_tiles = static_cast<uint32_t>(
        (prof_.backend == KernelBackend::SM120_TMA_G16)
            ? ((prof_.m / G15_BM) * (prof_.n / G15_BN))
            : ((prof_.m / 128) * (prof_.n / 128)));
    res.aborted = (res.tiles_done < expected_tiles) || (counters[3] != 0u);
    if (!res.aborted && dur_us > 500.0) {
        ema_attempt_us_ = (ema_attempt_us_ <= 0.0) ? dur_us : (0.8 * ema_attempt_us_ + 0.2 * dur_us);
    }

    u32 n_cands = std::min<u32>(counters[0], MAX_CANDIDATES);
    res.overflow = (counters[0] > MAX_CANDIDATES) ? (counters[0] - MAX_CANDIDATES) : 0;
    if (n_cands > 0) {
        cuda_check(cudaMemcpyAsync(slot.h_cands, slot.d_cands, n_cands * sizeof(DevCandidate),
                                   cudaMemcpyDeviceToHost, impl_->prep_stream), "read candidates");
        cuda_check(cudaStreamSynchronize(impl_->prep_stream), "sync candidates");
        res.candidates.reserve(n_cands);
        for (u32 i = 0; i < n_cands; i++) {
            GpuCandidate c{};
            c.row = slot.h_cands[i].row;
            c.col = slot.h_cands[i].col;
            std::memcpy(c.hash, slot.h_cands[i].hash, sizeof(c.hash));
            res.candidates.push_back(c);
        }
    }
    slot.busy = false;
    return res;
}

AttemptResult PearlGpu::run_attempt(uint64_t nonce, const U256 &bound) {
    auto p = launch_pipelined(nonce, bound);
    return collect_pipelined(p);
}

PlainProof PearlGpu::build_proof(const AttemptResult &attempt, uint32_t tile_row, uint32_t tile_col) {
    auto saved = cur_nonce_bytes_;
    set_tree_nonce(nonce_bytes(attempt.nonce));

    auto r_rel = config_.rows_pattern.to_list();
    auto c_rel = config_.cols_pattern.to_list();
    std::vector<int64_t> a_rows, b_rows;
    a_rows.reserve(r_rel.size());
    b_rows.reserve(c_rel.size());
    for (uint32_t r : r_rel) a_rows.push_back(static_cast<int64_t>(tile_row) + r);
    for (uint32_t c : c_rel) b_rows.push_back(static_cast<int64_t>(tile_col) + c);

    PlainProof p;
    p.m = logical_m();
    p.n = prof_.n;
    p.k = prof_.k;
    p.noise_rank = config_.rank;
    p.a = tree_a_.prove(MerkleTree::leaf_indices_for_rows(a_rows, prof_.k));
    p.a_rows = std::move(a_rows);
    p.bt = tree_b_.prove(MerkleTree::leaf_indices_for_rows(b_rows, prof_.k));
    p.bt_rows = std::move(b_rows);

    set_tree_nonce(saved);
    return p;
}

bool PearlGpu::run_gpu_parity_test(int device_id, int force_backend, std::string &report, int test_k) {
    try {
        auto gpus = enumerate_gpus();
        if (device_id < 0 || device_id >= static_cast<int>(gpus.size())) {
            report = "no CUDA GPU available";
            return false;
        }
        GpuProfile prof = resolve_gpu_profile(gpus[device_id], test_k, 512, 384, force_backend);
        if (prof.backend != KernelBackend::SM120_TMA_G16) {
            prof.m = 256;
            prof.n = 256;
        }
        PearlGpu gpu(device_id, prof);

        uint8_t header[76];
        for (int i = 0; i < 76; i++) header[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFF);

        gpu.set_abort(true);
        if (gpu.set_job(header, 0) || gpu.has_job()) {
            report = "set_job() failed to abort when d_abort=1";
            return false;
        }
        gpu.set_abort(false);
        if (!gpu.set_job(header, 1) || !gpu.has_job()) {
            report = "set_job() failed after clearing d_abort";
            return false;
        }

        // Impossible-target calibration gate: must produce 0 candidates & 0 overflow
        auto zero_res = gpu.run_attempt(0x123456788ull, U256::zero());
        if (zero_res.aborted || !zero_res.candidates.empty() || zero_res.overflow != 0) {
            std::ostringstream oss;
            oss << "backend=" << backend_name(prof.backend)
                << " impossible-target gate failed: cands=" << zero_res.candidates.size()
                << " overflow=" << zero_res.overflow;
            report = oss.str();
            return false;
        }

        int scale_bits = 0;
        uint64_t scale = static_cast<uint64_t>(gpu.config().h()) *
                         static_cast<uint64_t>(gpu.config().w()) *
                         static_cast<uint64_t>(prof.k);
        while ((1ull << scale_bits) < scale && scale_bits < 60) scale_bits++;
        U256 easy_target = U256::max_val().shr(scale_bits + 6);
        U256 target_compact = easy_target.compact_round_down();
        U256 bound = PearlPow::bound(target_compact, gpu.config());

        auto res = gpu.run_attempt(0x123456789ull, bound);
        if (res.candidates.empty()) {
            easy_target = U256::max_val().shr(scale_bits + 4);
            target_compact = easy_target.compact_round_down();
            bound = PearlPow::bound(target_compact, gpu.config());
            res = gpu.run_attempt(0x123456789ull, bound);
        }
        if (res.candidates.empty()) {
            report = "GPU produced 0 candidates even at easy target";
            return false;
        }

        int verified = 0;
        for (const auto &c : res.candidates) {
            PlainProof proof = gpu.build_proof(res, c.row, c.col);
            if (proof.m != gpu.logical_m()) {
                report = "proof.m != logical_m()";
                return false;
            }
            std::string err = verify_plain_proof(header, proof, target_compact, true);
            if (!err.empty()) {
                std::ostringstream oss;
                oss << "backend=" << backend_name(prof.backend)
                    << " tile (" << c.row << "," << c.col << ") FAILED CPU verify: " << err;
                report = oss.str();
                return false;
            }
            verified++;
            if (verified >= 4) break;
        }

        gpu.set_abort(true);
        auto aborted_res = gpu.run_attempt(0x12345678Aull, bound);
        gpu.set_abort(false);
        if (!aborted_res.aborted || aborted_res.tiles_done != 0) {
            std::ostringstream oss;
            oss << "backend=" << backend_name(prof.backend)
                << " immediate d_abort failed: tiles_done=" << aborted_res.tiles_done;
            report = oss.str();
            return false;
        }

        std::ostringstream oss;
        oss << "PASS backend=" << backend_name(prof.backend)
            << " (" << gpu.search_m() << "+1 x " << prof.n << " x " << prof.k << ")"
            << " verified=" << verified << "/" << res.candidates.size()
            << " cands, tiles_done=" << res.tiles_done
            << ", immediate_abort=OK(0 tiles)";
        report = oss.str();
        return true;
    } catch (const std::exception &ex) {
        report = std::string("EXCEPTION: ") + ex.what();
        return false;
    }
}

} // namespace pearl
