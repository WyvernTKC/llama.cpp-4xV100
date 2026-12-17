#pragma once

#include "common.cuh"
#include "fattn-common.cuh"

// Flash attention prefill on Volta tensor cores (mma.m8n8k4) for FLASH_ATTN_EXT at head sizes 128 and 256 with
// grouped-query attention: F32 Q, F16 K/V, an F16 mask broadcast over the heads, F32 dst, no sinks/softcap/ALiBi.
//
// Adapted from https://github.com/drcain1/ninfer-volta (Apache License 2.0),
// src/ops/softmax_attention/dense/causal_cache/volta/prefill.cuh (volta_prefill::prefill_kernel). Its NOTICE
// (third_party/volta/NOTICE) says: Volta kernels adapted from https://github.com/geoffwatts/ninfer-v100 (Apache
// License 2.0), whose Volta MMA fragment addressing originates in llama.cpp (Copyright (c) 2023-2024 The ggml
// authors, MIT License); flash attention adaptations imported from Infernix, including FP32 PV accumulation; native
// full-width Volta prefill MMA fragment math adapted from ninfer-all (Apache License 2.0).
// Changed here to take ggml's operands: F32 Q at any strides (no Hadamard rotation), F16 K/V straight from the cache,
// the mask tensor and the KV ranges of ggml_flash_attn_ext_set_kv_ranges instead of token positions, any GQA group
// size, F32 output, head size 128 as well as 256.
//
// A block owns 128 rows of one K/V head, row = token*G + (q head within the group): 128/G tokens of all G q heads that
// share the K/V head, so each K/V tile is read once for the whole group. Eight warps own 16 rows each: KQ in 2x2
// m8n8k4 tiles of 8 rows x 32 keys, VKQ for 16 rows x D dims in D/2 f32 registers. Q stays in shared memory (64 KiB
// at D 256) and 64 keys of K, then of V, share one tile (32 KiB at D 256), so one block runs per SM at D 256. Q/K/V
// use XOR swizzles for conflict-free 16-byte shared loads, P goes from the KQ accumulators into the A fragments of VKQ
// by warp shuffles, and the next K/V tile is prefetched through registers (Volta has no cp.async).
//
// Masking: per tile each warp reads its tokens' mask over the 64 keys (one 16-byte load per lane per 4 tokens) and
// votes: all 0 -> the unmasked path, all -inf -> the warp skips the tile, else the mask is added to each score. Tiles
// past the end or inside the hole of the KV ranges are skipped by the whole block. With the positions of
// ggml_flash_attn_ext_set_mask_pos the mask is the position pack of fattn_mask_pos_pack: a lane reads the positions of
// its 8 keys and the window of its token instead, the votes and the mask values are the same.

namespace fattn_volta_prefill {

constexpr int WARPS   = 8;
constexpr int ROWS    = WARPS * 16; // rows of a block
constexpr int BC      = 64;         // keys of a K/V tile
constexpr int THREADS = WARPS * 32;
// shared memory of a block at head size D: the Q rows + one K/V tile
template <int D> constexpr int smem_bytes = (ROWS * D + BC * D) * 2;
static_assert(smem_bytes<256> == 96 * 1024, "Q tile + one K/V tile in the 96 KiB of a Volta block");
// At D 128 (203 registers, 48 KiB) one block per SM is still the fastest: compiled for two blocks per SM (128
//     registers) it spills ~350 bytes and is ~30% slower than one.

struct params {
    const char * q;
    const char * k;
    const char * v;
    const char * mask;
    const int  * ranges; // the KV ranges of the mask rows (ggml_flash_attn_ext_set_kv_ranges) or nullptr
    float      * dst;
    int n_q, n_kv, n_head;
    int n_mask_rows, n_mask_seq; // mask->ne[1], mask->ne[3]
    int64_t q_nb1, q_nb2, q_nb3; // bytes
    int64_t k_nb1, k_nb2, k_nb3;
    int64_t v_nb1, v_nb2, v_nb3;
    int64_t m_nb1, m_nb3;
    float scale;
};

static __device__ __forceinline__ float exp2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

static __device__ __forceinline__ uint32_t smem_u32(const void * ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

static __device__ __forceinline__ uint4 lds128(uint32_t addr) {
    uint4 r;
    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(addr));
    return r;
}

static __device__ __forceinline__ uint2 lds64(uint32_t addr) {
    uint2 r;
    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(addr));
    return r;
}

static __device__ __forceinline__ void sts128(uint32_t addr, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

static __device__ __forceinline__ int swiz_k8(int r, int col8) {
    return col8 ^ ((r & 3) | ((r >> 1) & 4));
}

template <bool RowB>
static __device__ __forceinline__ void hmma(float (&c)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
#ifdef VOLTA_MMA_AVAILABLE
    if constexpr (RowB) {
        asm("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
            : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
    } else {
        asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
            : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
    }
#else
    GGML_UNUSED(c); GGML_UNUSED(a0); GGML_UNUSED(a1); GGML_UNUSED(b0); GGML_UNUSED(b1);
    NO_DEVICE_CODE;
#endif // VOLTA_MMA_AVAILABLE
}

// D = head size of Q/K/V, G = q heads per K/V head
// MP: the mask is a position pack (fattn_mask_pos_pack), m_nb3 its stride
template <int D, int G, bool MP>
static __global__ void __launch_bounds__(THREADS, 1) flash_attn_ext_volta_prefill(const params p) {
#ifdef VOLTA_MMA_AVAILABLE
    static_assert(D == 128 || D == 256, "head size");
    constexpr int NI    = D / 64; // 16-byte loads per thread per K/V row, b steps of the KQ loop, V segments of 128 B
    constexpr int NT    = D / 32; // VKQ n-tiles of 32 dims
    constexpr float LOG2E = 1.4426950408889634f;
    // the tokens the 16 rows of a warp (starting at a multiple of 16) can span, and the rounds of 16-byte mask loads
    //     (4 tokens each) covering them
    constexpr int WARP_TOKENS = 16 % G == 0 ? 16 / G : (16 + G - 1) / G + 1;
    constexpr int MASK_ROUNDS = (WARP_TOKENS + 3) / 4;
    constexpr uint32_t NINF2  = 0xFC00FC00u; // two f16 -inf

    extern __shared__ __align__(16) unsigned char smem_volta_prefill[];
    half * qs_h            = reinterpret_cast<half *>(smem_volta_prefill);
    const uint32_t qs_base = smem_u32(smem_volta_prefill);
    const uint32_t ks_base = qs_base + ROWS * D * 2; // after the Q rows, one tile shared by K and V

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kvh  = blockIdx.y;
    const int seq  = blockIdx.z;
    const int rows = p.n_q * G;
    // the longest causal rows first
    const int row0 = (gridDim.x - 1 - blockIdx.x) * ROWS;

    const char * Q    = p.q + seq * p.q_nb3;
    const char * K    = p.k + seq * p.k_nb3 + kvh * p.k_nb2;
    const char * V    = p.v + seq * p.v_nb3 + kvh * p.v_nb2;
    const int    mseq = seq % p.n_mask_seq;
    const char * mask = p.mask + mseq * p.m_nb3;
    float      * out  = p.dst + int64_t(seq) * p.n_q * p.n_head * D;

    // Each warp stages its own 16 query rows, scaled, into XOR-swizzled FP16 shared memory.
    for (int i = 0; i < 16; ++i) {
        const int r    = warp * 16 + i;
        const int row  = row0 + r;
        const bool live = row < rows;
        const float * qr = reinterpret_cast<const float *>(Q + int64_t(row / G) * p.q_nb1 + int64_t(kvh * G + row % G) * p.q_nb2);
#pragma unroll
        for (int j = 0; j < D / 32; ++j) {
            const float x  = live ? qr[lane + 32 * j] * p.scale : 0.0f;
            const int col8 = (lane >> 3) + 4 * j;
            qs_h[r * D + swiz_k8(r & 7, col8) * 8 + (lane & 7)] = __float2half_rn(x);
        }
    }

    // The keys the block's tokens can see: the largest end and the common hole of their KV ranges.
    int kv_end  = p.n_kv;
    int hole_lo = 0;
    int hole_hi = 0;
    if (p.ranges) {
        const int t0 = row0 / G;
        const int t1 = (min(row0 + ROWS, rows) - 1) / G;
        ggml_cuda_fattn_tile_range(p.ranges, mseq, t0, t1 - t0 + 1, p.n_mask_rows, p.n_kv, kv_end, hole_lo, hole_hi);
    }
    const auto skip_hole = [&](const int k) { return k >= hole_lo && k < hole_hi ? hole_hi : k; };

    // The tokens of this warp's rows, for its mask votes.
    const int wrow0 = row0 + warp * 16;
    const int wtok0 = wrow0 / G;
    const int wntok = wrow0 < rows ? (min(wrow0 + 16, rows) - 1) / G - wtok0 + 1 : 0;

    const int qp       = (lane >> 2) & 3;
    const int hh       = lane >> 4;
    const int t        = lane & 3;
    const int a_row    = t + 4 * hh;
    const int lane_row = (lane & 1) + 4 * hh;
    const int base_row = row0 + warp * 16 + lane_row;

    const uint32_t qr0_base   = qs_base + (warp * 16 + a_row) * D * 2;
    const uint32_t q_swiz_xor = static_cast<uint32_t>((a_row & 3) | ((a_row >> 1) & 4)) * 16u;
    const int k_local         = qp * 8 + t + 4 * hh;
    const uint32_t k0_base    = ks_base + k_local * D * 2;
    const uint32_t k_swiz_xor = static_cast<uint32_t>((k_local & 3) | ((k_local >> 1) & 4)) * 16u;

    const int v_sub          = (2 * qp + hh) ^ (t & 1);
    const int v_flip         = (t & 2) ? 8 : 0;
    const uint32_t v_base_ev = ks_base + (t * D + (v_sub + v_flip) * 4) * 2;
    const uint32_t v_base_od = ks_base + (t * D + (v_sub + (8 - v_flip)) * 4) * 2;

    float m_a[2] = {-INFINITY, -INFINITY};
    float m_b[2] = {-INFINITY, -INFINITY};
    float l_a[2] = {0.f, 0.f};
    float l_b[2] = {0.f, 0.f};
    float acc[2][NT][8];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[m][n][i] = 0.f;

    const int load_r = tid >> 3;
    const int load_c = tid & 7;

    // rows it*32 + load_r of the tile at k0: 8 threads x NI x 16 bytes per row
    const auto load_half = [&](const char * base, const int64_t nb1, int k0, int it, uint4 (&dst)[NI]) {
        const uint4 * ptr = reinterpret_cast<const uint4 *>(base + int64_t(k0 + it * 32 + load_r) * nb1);
#pragma unroll
        for (int i = 0; i < NI; ++i) dst[i] = __ldg(ptr + i * 8 + load_c);
    };
    const auto store_k_half = [&](int it, const uint4 (&src)[NI]) {
        const int r            = it * 32 + load_r;
        const uint32_t row_adr = ks_base + r * D * 2;
        const uint32_t sw      = static_cast<uint32_t>((r & 3) | ((r >> 1) & 4)) * 16u;
#pragma unroll
        for (int i = 0; i < NI; ++i) sts128(row_adr + ((static_cast<uint32_t>(i * 8 + load_c) * 16u) ^ sw), src[i]);
    };
    const auto store_v_half = [&](int it, const uint4 (&src)[NI]) {
        const int r            = it * 32 + load_r;
        const uint32_t row_adr = ks_base + r * D * 2;
        const uint32_t sw_u4   = (r & 2) ? 64u : 0u;
        const bool odd_r       = (r & 1) != 0;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const uint32_t c0 = static_cast<uint32_t>(i * 8 + load_c) * 16u;
            const uint4 v     = src[i];
            const uint4 vs    = odd_r ? make_uint4(v.z, v.w, v.x, v.y) : v;
            sts128(row_adr + (c0 ^ sw_u4), vs);
        }
    };

    uint4 buf0[NI], buf1[NI];
    int k0 = skip_hole(0);
    if (k0 < kv_end) {
        load_half(K, p.k_nb1, k0, 0, buf0);
        load_half(K, p.k_nb1, k0, 1, buf1);
    }

    for (; k0 < kv_end; k0 = skip_hole(k0 + BC)) {
        // This warp's mask over the tile, 8 keys of one token per lane: all 0 or all -inf?
        bool zero = true;
        bool ninf = true;
#pragma unroll
        for (int rnd = 0; rnd < MASK_ROUNDS; ++rnd) {
            const int tl = 4 * rnd + (lane >> 3);
            if (MP && tl < wntok) {
                const int  * kv = reinterpret_cast<const int *>(mask);
                const int2   w  = __ldg(reinterpret_cast<const int2 *>(kv + p.n_kv) + wtok0 + tl);
                const int4   c0 = __ldg(reinterpret_cast<const int4 *>(kv + k0) + 2 * (lane & 7) + 0);
                const int4   c1 = __ldg(reinterpret_cast<const int4 *>(kv + k0) + 2 * (lane & 7) + 1);
                const int    c[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const bool seen = c[e] >= w.x && c[e] <= w.y;
                    zero = zero && seen;
                    ninf = ninf && !seen;
                }
            } else if (tl < wntok) {
                const uint4 m4 = __ldg(reinterpret_cast<const uint4 *>(mask + int64_t(wtok0 + tl) * p.m_nb1) + (k0 >> 3) + (lane & 7));
                zero = zero && ((m4.x | m4.y | m4.z | m4.w) & 0x7FFF7FFFu) == 0;
                ninf = ninf && m4.x == NINF2 && m4.y == NINF2 && m4.z == NINF2 && m4.w == NINF2;
            }
        }

        store_k_half(0, buf0);
        store_k_half(1, buf1);
        __syncthreads();
        load_half(V, p.v_nb1, k0, 0, buf0);
        load_half(V, p.v_nb1, k0, 1, buf1);

        const bool tile_zero = __all_sync(0xFFFFFFFFu, zero);
        const bool tile_skip = __all_sync(0xFFFFFFFFu, ninf);

        unsigned p_reg[2][2][4];
        if (!tile_skip) {
            float s[2][2][8];
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int pi = 0; pi < 2; ++pi)
#pragma unroll
                    for (int i = 0; i < 8; ++i) s[m][pi][i] = 0.f;

            // S = Q K^T: constant-stride addressing over sub=0..7, b=0..NI-1 (+0/+128/+256/+384).
#pragma unroll 2
            for (int sub = 0; sub < 8; ++sub) {
                const uint32_t q_off = (static_cast<uint32_t>(sub) * 16u) ^ q_swiz_xor;
                const uint32_t k_off = (static_cast<uint32_t>(sub) * 16u) ^ k_swiz_xor;
                const uint32_t qa0   = qr0_base + q_off;
                const uint32_t qa1   = qr0_base + 8 * D * 2 + q_off;
                const uint32_t ka0   = k0_base + k_off;
                const uint32_t ka1   = k0_base + 32 * D * 2 + k_off;
#pragma unroll
                for (int b = 0; b < NI; ++b) {
                    const uint32_t d = static_cast<uint32_t>(b) * 128u;
                    const uint4 q0   = lds128(qa0 + d);
                    const uint4 q1   = lds128(qa1 + d);
                    const uint4 k0v  = lds128(ka0 + d);
                    const uint4 k1v  = lds128(ka1 + d);
                    hmma<false>(s[0][0], q0.x, q0.y, k0v.x, k0v.y);
                    hmma<false>(s[1][0], q1.x, q1.y, k0v.x, k0v.y);
                    hmma<false>(s[0][1], q0.x, q0.y, k1v.x, k1v.y);
                    hmma<false>(s[1][1], q1.x, q1.y, k1v.x, k1v.y);

                    hmma<false>(s[0][0], q0.z, q0.w, k0v.z, k0v.w);
                    hmma<false>(s[1][0], q1.z, q1.w, k0v.z, k0v.w);
                    hmma<false>(s[0][1], q0.z, q0.w, k1v.z, k1v.w);
                    hmma<false>(s[1][1], q1.z, q1.w, k1v.z, k1v.w);
                }
            }

            if (tile_zero) {
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    float bm_a = -INFINITY, bm_b = -INFINITY;
#pragma unroll
                    for (int pi = 0; pi < 2; ++pi)
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            if (i & 2)
                                bm_b = fmaxf(bm_b, s[m][pi][i]);
                            else
                                bm_a = fmaxf(bm_a, s[m][pi][i]);
#pragma unroll
                    for (int mask_x = 2; mask_x <= 8; mask_x <<= 1) {
                        bm_a = fmaxf(bm_a, __shfl_xor_sync(0xFFFFFFFFu, bm_a, mask_x));
                        bm_b = fmaxf(bm_b, __shfl_xor_sync(0xFFFFFFFFu, bm_b, mask_x));
                    }
                    bm_a *= LOG2E;
                    bm_b *= LOG2E;
                    const float nm_a    = fmaxf(m_a[m], bm_a);
                    const float nm_b    = fmaxf(m_b[m], bm_b);
                    const float alpha_a = m_a[m] == -INFINITY ? 0.f : exp2_approx(m_a[m] - nm_a);
                    const float alpha_b = m_b[m] == -INFINITY ? 0.f : exp2_approx(m_b[m] - nm_b);
                    float bl_a = 0.f, bl_b = 0.f;
#pragma unroll
                    for (int pi = 0; pi < 2; ++pi) {
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            const int i        = g * 2;
                            const bool upper   = (g & 1) != 0;
                            const float neg_nm = upper ? -nm_b : -nm_a;
                            const float p0     = exp2_approx(fmaf(s[m][pi][i], LOG2E, neg_nm));
                            const float p1     = exp2_approx(fmaf(s[m][pi][i + 1], LOG2E, neg_nm));
                            if (upper)
                                bl_b += p0 + p1;
                            else
                                bl_a += p0 + p1;
                            const half2 h2  = __floats2half2_rn(p0, p1);
                            p_reg[m][pi][g] = *reinterpret_cast<const unsigned *>(&h2);
                        }
                    }
#pragma unroll
                    for (int mask_x = 2; mask_x <= 8; mask_x <<= 1) {
                        bl_a += __shfl_xor_sync(0xFFFFFFFFu, bl_a, mask_x);
                        bl_b += __shfl_xor_sync(0xFFFFFFFFu, bl_b, mask_x);
                    }
                    l_a[m] = l_a[m] * alpha_a + bl_a;
                    l_b[m] = l_b[m] * alpha_b + bl_b;
                    m_a[m] = nm_a;
                    m_b[m] = nm_b;
#pragma unroll
                    for (int n = 0; n < NT; ++n)
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[m][n][i] *= (i & 2) ? alpha_b : alpha_a;
                }
            } else {
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const int ra = base_row + m * 8;
                    const int rb = ra + 2;
                    // rows past the queries read the last mask row and are masked out below
                    const int    ta  = min(ra, rows - 1) / G;
                    const int    tb  = min(rb, rows - 1) / G;
                    const half * mra = reinterpret_cast<const half *>(mask + int64_t(ta) * p.m_nb1);
                    const half * mrb = reinterpret_cast<const half *>(mask + int64_t(tb) * p.m_nb1);
                    const int  * kv  = reinterpret_cast<const int *>(mask);
                    int2 wa = make_int2(0, 0);
                    int2 wb = make_int2(0, 0);
                    if (MP) {
                        wa = __ldg(reinterpret_cast<const int2 *>(kv + p.n_kv) + ta);
                        wb = __ldg(reinterpret_cast<const int2 *>(kv + p.n_kv) + tb);
                    }
                    float bm_a = -INFINITY, bm_b = -INFINITY;
#pragma unroll
                    for (int pi = 0; pi < 2; ++pi)
#pragma unroll
                        for (int i = 0; i < 8; i += 2) {
                            const int ky     = k0 + pi * 32 + qp * 8 + (i & 4) + (lane & 2);
                            const bool upper = (i & 2) != 0;
                            const bool live  = (upper ? rb : ra) < rows;
                            float2 mv;
                            if (MP) {
                                const int2 c = __ldg(reinterpret_cast<const int2 *>(kv + ky));
                                const int2 w = upper ? wb : wa;
                                mv.x = c.x >= w.x && c.x <= w.y ? 0.0f : -INFINITY;
                                mv.y = c.y >= w.x && c.y <= w.y ? 0.0f : -INFINITY;
                            } else {
                                mv = __half22float2(__ldg(reinterpret_cast<const half2 *>((upper ? mrb : mra) + ky)));
                            }
                            s[m][pi][i]     = live ? (s[m][pi][i]     + mv.x) * LOG2E : -INFINITY;
                            s[m][pi][i + 1] = live ? (s[m][pi][i + 1] + mv.y) * LOG2E : -INFINITY;
                            if (upper) {
                                bm_b = fmaxf(bm_b, fmaxf(s[m][pi][i], s[m][pi][i + 1]));
                            } else {
                                bm_a = fmaxf(bm_a, fmaxf(s[m][pi][i], s[m][pi][i + 1]));
                            }
                        }
#pragma unroll
                    for (int mask_x = 2; mask_x <= 8; mask_x <<= 1) {
                        bm_a = fmaxf(bm_a, __shfl_xor_sync(0xFFFFFFFFu, bm_a, mask_x));
                        bm_b = fmaxf(bm_b, __shfl_xor_sync(0xFFFFFFFFu, bm_b, mask_x));
                    }
                    const float nm_a    = fmaxf(m_a[m], bm_a);
                    const float nm_b    = fmaxf(m_b[m], bm_b);
                    const float alpha_a = m_a[m] == -INFINITY ? 0.f : exp2_approx(m_a[m] - nm_a);
                    const float alpha_b = m_b[m] == -INFINITY ? 0.f : exp2_approx(m_b[m] - nm_b);
                    float bl_a = 0.f, bl_b = 0.f;
#pragma unroll
                    for (int pi = 0; pi < 2; ++pi) {
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            const int i      = g * 2;
                            const bool upper = (g & 1) != 0;
                            const float nm   = upper ? nm_b : nm_a;
                            const float p0   = (nm > -INFINITY && s[m][pi][i] > -INFINITY) ? exp2_approx(s[m][pi][i] - nm) : 0.f;
                            const float p1   = (nm > -INFINITY && s[m][pi][i + 1] > -INFINITY) ? exp2_approx(s[m][pi][i + 1] - nm) : 0.f;
                            if (upper)
                                bl_b += p0 + p1;
                            else
                                bl_a += p0 + p1;
                            const half2 h2  = __floats2half2_rn(p0, p1);
                            p_reg[m][pi][g] = *reinterpret_cast<const unsigned *>(&h2);
                        }
                    }
#pragma unroll
                    for (int mask_x = 2; mask_x <= 8; mask_x <<= 1) {
                        bl_a += __shfl_xor_sync(0xFFFFFFFFu, bl_a, mask_x);
                        bl_b += __shfl_xor_sync(0xFFFFFFFFu, bl_b, mask_x);
                    }
                    l_a[m] = l_a[m] * alpha_a + bl_a;
                    l_b[m] = l_b[m] * alpha_b + bl_b;
                    m_a[m] = nm_a;
                    m_b[m] = nm_b;
#pragma unroll
                    for (int n = 0; n < NT; ++n)
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[m][n][i] *= (i & 2) ? alpha_b : alpha_a;
                }
            }
        }

        const int k_next = skip_hole(k0 + BC);
        __syncthreads();
        store_v_half(0, buf0);
        store_v_half(1, buf1);
        __syncthreads();
        if (k_next < kv_end) {
            load_half(K, p.k_nb1, k_next, 0, buf0);
            load_half(K, p.k_nb1, k_next, 1, buf1);
        }

        if (!tile_skip) {
#pragma unroll
            for (int pi = 0; pi < 2; ++pi) {
#pragma unroll 2
                for (int step = 0; step < 8; ++step) {
                    const int src_x  = (lane & 0x11) | ((step >> 1) << 2);
                    const int src_y  = src_x | 2;
                    const int lo_idx = (step & 1) ? 2 : 0;
                    const int hi_idx = lo_idx + 1;

                    const unsigned x0l = __shfl_sync(0xFFFFFFFFu, p_reg[0][pi][lo_idx], src_x);
                    const unsigned x0h = __shfl_sync(0xFFFFFFFFu, p_reg[0][pi][hi_idx], src_x);
                    const unsigned y0l = __shfl_sync(0xFFFFFFFFu, p_reg[0][pi][lo_idx], src_y);
                    const unsigned y0h = __shfl_sync(0xFFFFFFFFu, p_reg[0][pi][hi_idx], src_y);
                    const unsigned p0x = (lane & 2) ? x0h : x0l;
                    const unsigned p0y = (lane & 2) ? y0h : y0l;

                    const unsigned x1l = __shfl_sync(0xFFFFFFFFu, p_reg[1][pi][lo_idx], src_x);
                    const unsigned x1h = __shfl_sync(0xFFFFFFFFu, p_reg[1][pi][hi_idx], src_x);
                    const unsigned y1l = __shfl_sync(0xFFFFFFFFu, p_reg[1][pi][lo_idx], src_y);
                    const unsigned y1h = __shfl_sync(0xFFFFFFFFu, p_reg[1][pi][hi_idx], src_y);
                    const unsigned p1x = (lane & 2) ? x1h : x1l;
                    const unsigned p1y = (lane & 2) ? y1h : y1l;

                    const uint32_t row_off = static_cast<uint32_t>((pi * 32 + 4 * step) * D * 2);
                    const uint32_t ve      = v_base_ev + row_off;
                    const uint32_t vo      = v_base_od + row_off;

                    // n-tiles 2j (even) and 2j+1 (odd) in the 128-byte segment j of the V rows, the next pair loaded
                    //     while the current one multiplies
                    uint2 va = lds64(ve + 0);
                    uint2 vb = lds64(vo + 0);
#pragma unroll
                    for (int j = 0; j < NI; ++j) {
                        hmma<true>(acc[0][2 * j], p0x, p0y, va.x, va.y);
                        hmma<true>(acc[1][2 * j], p1x, p1y, va.x, va.y);
                        if (j + 1 < NI) {
                            va = lds64(ve + (j + 1) * 128);
                        }
                        hmma<true>(acc[0][2 * j + 1], p0x, p0y, vb.x, vb.y);
                        hmma<true>(acc[1][2 * j + 1], p1x, p1y, vb.x, vb.y);
                        if (j + 1 < NI) {
                            vb = lds64(vo + (j + 1) * 128);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // dst [D, n_head, n_q, n_seq]: rows with no visible key (sum 0) get 0
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const float inv_a = l_a[m] > 0.f ? 1.f / l_a[m] : 0.f;
        const float inv_b = l_b[m] > 0.f ? 1.f / l_b[m] : 0.f;
        const int ra      = base_row + m * 8;
        const int rb      = ra + 2;
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const int row = (i & 2) ? rb : ra;
                if (row >= rows) {
                    continue;
                }
                const int d     = 32 * n + 8 * qp + (i & 4) + (lane & 2);
                const float inv = (i & 2) ? inv_b : inv_a;
                float * o = out + (int64_t(row / G) * p.n_head + kvh * G + row % G) * D + d;
                *reinterpret_cast<float2 *>(o) = make_float2(acc[m][n][i] * inv, acc[m][n][i + 1] * inv);
            }
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif // VOLTA_MMA_AVAILABLE
}

template <int D, int G, bool MP>
static void launch(const params & p, int n_head_kv, int n_seq, cudaStream_t stream) {
    const int id = ggml_cuda_get_device();
    static bool smem_raised[GGML_CUDA_MAX_DEVICES] = {false};
    if (!smem_raised[id]) {
        CUDA_CHECK(cudaFuncSetAttribute(flash_attn_ext_volta_prefill<D, G, MP>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<D>));
        smem_raised[id] = true;
    }
    const dim3 grid((p.n_q * G + ROWS - 1) / ROWS, n_head_kv, n_seq);
    flash_attn_ext_volta_prefill<D, G, MP><<<grid, THREADS, smem_bytes<D>, stream>>>(p);
}

template <int D, bool MP>
static void launch_group(const params & p, int G, int n_head_kv, int n_seq, cudaStream_t stream) {
    switch (G) {
        case  2: launch<D,  2, MP>(p, n_head_kv, n_seq, stream); break;
        case  4: launch<D,  4, MP>(p, n_head_kv, n_seq, stream); break;
        case  6: launch<D,  6, MP>(p, n_head_kv, n_seq, stream); break;
        case  8: launch<D,  8, MP>(p, n_head_kv, n_seq, stream); break;
        case 16: launch<D, 16, MP>(p, n_head_kv, n_seq, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

static bool group_supported(const int64_t g) {
    return g == 2 || g == 4 || g == 6 || g == 8 || g == 16;
}

static bool head_size_supported(const int64_t d) {
    return d == 128 || d == 256;
}

} // namespace fattn_volta_prefill

// FLASH_ATTN_EXT cases the kernel above takes: Volta, head size 128 or 256, F32 Q, F16 K/V, an F16 mask broadcast over the
// heads (KV ranges allowed), no sinks/softcap/ALiBi/kv_rows/chunk lists/relative positions/LSE/sparse n_kv_max, a GQA
// group of 2/4/6/8/16, the KV length a multiple of FATTN_KQ_STRIDE, 16-byte aligned rows, and at least one block per
// SM (fewer rows x many keys are faster in the stream-k kernels). GGML_CUDA_FATTN_VOLTA_PREFILL=0 turns it off.
static bool ggml_cuda_fattn_volta_prefill_applies(const int cc, const int nsm, const ggml_tensor * dst) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_FATTN_VOLTA_PREFILL");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled || !volta_mma_available(cc)) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    // src[4] sinks, src[5] kv_rows, src[6] KV ranges (fine), src[7] chunk list, src[8]/src[9] relative positions (the
    //   positions of ggml_flash_attn_ext_set_mask_pos come here as the mask they stand for, see ggml_cuda_flash_attn_ext)
    if (!mask || dst->src[4] || dst->src[5] || dst->src[7] || dst->src[8] || ggml_flash_attn_ext_has_bias(dst)) {
        return false;
    }
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    // op_params[4] n_kv_max (sparse), [6] chunked mask, [7] LSE row
    if (max_bias != 0.0f || logit_softcap != 0.0f || ggml_get_op_params_i32(dst, 4) != 0 ||
            ggml_get_op_params_i32(dst, 6) != 0 || ggml_get_op_params_i32(dst, 7) != 0) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || mask->type != GGML_TYPE_F16) {
        return false;
    }
    if (!fattn_volta_prefill::head_size_supported(Q->ne[0]) || K->ne[0] != Q->ne[0] || V->ne[0] != Q->ne[0]) {
        return false;
    }
    if (K->ne[2] == 0 || Q->ne[2] % K->ne[2] != 0 || K->ne[2] != V->ne[2] || K->ne[1] != V->ne[1] ||
            !fattn_volta_prefill::group_supported(Q->ne[2] / K->ne[2])) {
        return false;
    }
    if (K->ne[3] != Q->ne[3] || V->ne[3] != Q->ne[3] || mask->ne[2] != 1 || Q->ne[3] % mask->ne[3] != 0 ||
            mask->ne[0] != K->ne[1] || mask->ne[1] < Q->ne[1]) {
        return false;
    }
    if (K->ne[1] == 0 || K->ne[1] % FATTN_KQ_STRIDE != 0 || K->ne[1] > INT_MAX ||
            Q->ne[1] * (Q->ne[2] / K->ne[2]) > INT_MAX || mask->ne[1] > INT_MAX) {
        return false;
    }
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if ((uintptr_t) t->data % 16 != 0 || t->nb[0] != ggml_type_size(t->type)) {
            return false;
        }
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false;
            }
        }
    }
    const int64_t G      = Q->ne[2] / K->ne[2];
    const int64_t blocks = (Q->ne[1] * G + fattn_volta_prefill::ROWS - 1) / fattn_volta_prefill::ROWS * K->ne[2] * Q->ne[3];
    return blocks >= nsm;
}

static void ggml_cuda_flash_attn_ext_volta_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q      = dst->src[0];
    const ggml_tensor * K      = dst->src[1];
    const ggml_tensor * V      = dst->src[2];
    const ggml_tensor * mask   = dst->src[3];
    const ggml_tensor * ranges = dst->src[6];

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    fattn_volta_prefill::params p;
    p.q           = (const char *) Q->data;
    p.k           = (const char *) K->data;
    p.v           = (const char *) V->data;
    p.mask        = (const char *) mask->data;
    p.ranges      = ranges ? (const int *) ranges->data : nullptr;
    p.dst         = (float *) dst->data;
    p.n_q         = Q->ne[1];
    p.n_kv        = K->ne[1];
    p.n_head      = Q->ne[2];
    p.n_mask_rows = mask->ne[1];
    p.n_mask_seq  = mask->ne[3];
    p.q_nb1 = Q->nb[1]; p.q_nb2 = Q->nb[2]; p.q_nb3 = Q->nb[3];
    p.k_nb1 = K->nb[1]; p.k_nb2 = K->nb[2]; p.k_nb3 = K->nb[3];
    p.v_nb1 = V->nb[1]; p.v_nb2 = V->nb[2]; p.v_nb3 = V->nb[3];
    p.m_nb1 = mask->nb[1]; p.m_nb3 = mask->nb[3];
    p.scale = scale;

    const int n_head_kv = K->ne[2];
    const int n_seq     = Q->ne[3];
    cudaStream_t stream = ctx.stream();
    const int G         = Q->ne[2] / K->ne[2];
    const bool mp       = ggml_flash_attn_ext_has_mask_pos(dst);
    switch (Q->ne[0]) {
        case 128: mp ? fattn_volta_prefill::launch_group<128, true>(p, G, n_head_kv, n_seq, stream) :
                       fattn_volta_prefill::launch_group<128, false>(p, G, n_head_kv, n_seq, stream); break;
        case 256: mp ? fattn_volta_prefill::launch_group<256, true>(p, G, n_head_kv, n_seq, stream) :
                       fattn_volta_prefill::launch_group<256, false>(p, G, n_head_kv, n_seq, stream); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}
