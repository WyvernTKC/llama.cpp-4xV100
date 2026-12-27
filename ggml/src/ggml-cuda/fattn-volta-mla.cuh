#pragma once

#include "common.cuh"
#include "fattn-common.cuh"
#include "common-reduce.cuh"
#include "block-sync.cuh"
#include "fattn.cuh"

// One token of MLA's absorbed attention on Volta tensor cores (mma.m8n8k4): K rows of 576 values (the 512-dim latent
// and the 64-dim rope part) in F16 or q8_0, V the first 512 dims of the same rows, a multiple of 8 Q heads on a K/V head.
// LongCat-Next and Hy4.1 under -sm tensor have this per device: 8 or 16 of their 32 or 64 heads on the one latent head. The tile kernel does the same work
// on the FP16 FMA units at ~13% of their peak (compute/latency bound), well above the time to read the cache.
//
// A block of 8 warps takes the 8 heads and walks 32-cell tiles of its share of the cells; the shares of the parallel
// blocks are merged by the blocks themselves once all of them are stored, or by flash_attn_combine_results (launch_fattn).
// Per tile:
//   1. The tile (32 x 576 halves) is stored to shared memory; the loads of the next tile are issued right after and
//      land in registers while this one is computed (Volta has no cp.async). A q8_0 cache is converted to F16 on the
//      way to shared memory, each value q*d rounded once (bitwise the conversion of the cache to F16).
//   2. S = Q K^T (8 heads x 32 cells): warp w takes 72 of the 576 dims (64 of the latent, 8 of the rope part); quad
//      pair q takes half of them (q & 1) for 16 of the cells (q >> 1), in two rounds of 8, and keeps its Q fragments in
//      registers. The two halves are summed with a shuffle, the 8 warps in shared memory. Scores are F32.
//   3. Online softmax: warp w takes head w, a lane a cell. P (F16) and the rescale factor of each head go to shared
//      memory.
//   4. O += P V (8 heads x 512 dims, F32 accumulators): warp w owns dims 64w .. 64w + 63, 16 per quad pair.
// Two blocks of 8 warps fit an SM (shared memory, 128 registers a thread).
//
// mma.m8n8k4 fragments (quad pair = (lane % 16) / 4 does its own 8x8x4 product), as in fattn-volta-nomask.cuh:
//   A .row (8 x 4):  row (lane / 16) * 4 + lane % 4, k 0..3.
//   B .col (4 x 8):  column (lane / 16) * 4 + lane % 4, k 0..3.
//   B .row (4 x 8):  row lane % 4, columns (lane / 16) * 4 + 0..3.
//   C f32 (8 x 8):   element i: row (lane / 16) * 4 + lane % 2 + (i & 2), column (lane & 2) + (i & 4) + (i & 1).

namespace fattn_volta_mla {

constexpr int DKQ     = 576;
constexpr int DV      = 512;
constexpr int NH      = 8;                     // Q heads per block, the M of the MMAs
constexpr int NC      = 32;                    // cells per tile
constexpr int NW      = 8;                     // warps per block
constexpr int THREADS = NW*32;
constexpr int PITCH   = DKQ + 8;               // halves per shared K row: 4 banks apart, conflict-free fragment loads
constexpr int PIECES  = DKQ/8;                 // 16-byte pieces of a K row
constexpr int CHUNKS  = NC*PIECES/THREADS;     // pieces of a tile per thread
constexpr int SPITCH  = NC + 2;                // floats per (head, warp) row of the partial scores: conflict-free stores
constexpr int PPITCH  = NC + 8;                // halves per row of P
constexpr int MAX_SPLIT = NC*PITCH*(int) sizeof(half)/(NW*(int) sizeof(float2)); // shares of a merge: their state in place of a tile
static_assert(NC*PIECES % THREADS == 0, "tile pieces must split evenly");

struct params {
    const char * Q;
    const char * K;
    const char * mask;
    const char * sinks;
    const int  * KV_max;
    const int  * KV_rows;
    const int  * KV_ranges;
    float      * parts;     // [stream][head][share][DV], or the output with one share
    float2     * meta;      // [stream][head][share]
    float      * out;       // merged: the output, with its q8_1 copy if q8 is not nullptr
    block_q8_1 * q8;
    unsigned int * flags;
    float   scale;
    int     n_head;
    int     n_stream;
    int     n_kv;
    int     n_kv_head;
    int     mask_ne1;
    int     mask_ne3;
    int64_t q_nb2;
    int64_t q_nb3;
    int64_t k_nb1;
    int64_t k_nb2;
    int64_t k_nb3;
    int64_t mask_nb3;
};

#ifdef VOLTA_MMA_AVAILABLE
static __device__ __forceinline__ void mma_row_col(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void mma_row_row(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ uint32_t pack_half2(const float lo, const float hi) {
    const half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t *>(&h);
}
#endif // VOLTA_MMA_AVAILABLE

// merge: the output from the shares of all blocks, which are resident at once
template <ggml_type type_K, bool merge>
static __device__ __forceinline__ void block(const params & a) {
#ifdef VOLTA_MMA_AVAILABLE
    __shared__ __align__(16) half  tile_k[NC*PITCH];
    __shared__ __align__(16) float s_part[NW*NH*SPITCH];
    __shared__ __align__(16) half  p_tile[NH*PPITCH];
    __shared__ float alpha_s[NH];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp*32 + lane;
    const int qp   = (lane % 16) / 4; // quad pair
    const int t    = lane % 4;
    const int hi   = lane / 16;

    // a block takes NH Q heads of one K/V head
    const int gqa_ratio    = a.n_head / a.n_kv_head;
    const int ntiles_z_gqa = gqa_ratio / NH;
    const int sequence     = blockIdx.z / (a.n_kv_head*ntiles_z_gqa);
    const int z_KV         = blockIdx.z / ntiles_z_gqa - sequence*a.n_kv_head;
    const int zt_gqa       = blockIdx.z % ntiles_z_gqa;
    const int head0        = z_KV*gqa_ratio + zt_gqa*NH;

    const char * K_rows = a.K + a.k_nb3*sequence + a.k_nb2*z_KV;
    const half * maskh  = (const half *) (a.mask + a.mask_nb3*(sequence % a.mask_ne3)); // one token: mask row 0, one mask head

    ggml_cuda_pdl_sync();

    // Q as A fragments, scaled, F16: head t + 4*hi of the block, the 9 k-steps of this quad pair's half kh of the
    //     warp's dims (8 of the latent at 64*warp + 32*kh, 1 of the rope part at DV + 8*warp + 4*kh)
    const int kh   = qp & 1;
    const int d_lt = 64*warp + 32*kh;
    const int d_rp = DV + 8*warp + 4*kh;
    // the loads of Q and of the first tile go out before the wait for any of them and for the range
    float4 qv[9];
    {
        const float * Qh = (const float *) (a.Q + a.q_nb3*sequence + a.q_nb2*(head0 + t + 4*hi));
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            qv[j] = *(const float4 *) (Qh + (j < 8 ? d_lt + 4*j : d_rp));
        }
    }

    // thread tid loads row tid/8 of a tile, pieces of 8 values tid%8 + 8*i: one base address, constant offsets, and the
    //     8 threads of a row read (and store) 128 contiguous bytes per piece in F16
    // q8_0: piece tid%8 + 8*i is the quarter tid%4 of block 2*i + (tid%8)/4 of the row. The rows (612 bytes) and the
    //     block pairs (68) start 4-byte aligned, the odd block of a pair at 2 mod 4, so a piece is 4 aligned words:
    //     three from 12 bytes that hold its 8 quants (at byte 2 of them in an even block, 4 in an odd one) and the word
    //     holding d (its low half in an even block, high in an odd one). The 3 + 1 words stay in the 16 bytes of stage.
    static_assert(THREADS == 8*NC && CHUNKS*8 == PIECES, "one row per 8 threads");
    static_assert(type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_Q8_0, "bad type_K");
    static_assert(DKQ % QK8_0 == 0 && sizeof(block_q8_0) == 34, "bad q8_0 row");
    uint4 stage[CHUNKS];
    const int    ld_row = tid / 8;
    const int    ld_col = (tid % 8)*8; // halves
    half * const st_ptr = tile_k + ld_row*PITCH + ld_col;
    const int      q_odd = (tid % 8) / 4;
    const int      q_off = 32*q_odd + 8*(tid % 4);         // bytes: the first of the 3 quant words, block pair 0
    const uint32_t sel_q = q_odd ? 0x7654 : 0x5432;        // the 8 quants out of the 3 words, 4 by 4
    const uint32_t sel_d = q_odd ? 0x3232 : 0x1010;        // d twice out of its word
    const auto load_tile = [&](const int k0) {
        const int    k   = k0 + ld_row;
        const char * row = K_rows + int64_t(a.KV_rows ? a.KV_rows[k] : k)*a.k_nb1;
        if constexpr (type_K == GGML_TYPE_F16) {
            const uint4 * src = (const uint4 *) (row + ld_col*sizeof(half));
#pragma unroll
            for (int i = 0; i < CHUNKS; ++i) {
                stage[i] = src[8*i];
            }
        } else {
            const uint32_t * src_q = (const uint32_t *) (row + q_off);
            const uint32_t * src_d = (const uint32_t *) (row + 32*q_odd);
#pragma unroll
            for (int i = 0; i < CHUNKS; ++i) {
                stage[i] = make_uint4(src_q[17*i], src_q[17*i + 1], src_q[17*i + 2], src_d[17*i]);
            }
        }
    };
    const auto store_tile = [&]() {
#pragma unroll
        for (int i = 0; i < CHUNKS; ++i) {
            if constexpr (type_K == GGML_TYPE_F16) {
                *(uint4 *) (st_ptr + 64*i) = stage[i];
            } else {
                // 0x6400 | u is exactly 1024 + u in FP16: subtracting 1024 + 128 is exact, the product rounds once
                const uint32_t q[2] = {
                    __byte_perm(stage[i].x, stage[i].y, sel_q) ^ 0x80808080,
                    __byte_perm(stage[i].y, stage[i].z, sel_q) ^ 0x80808080,
                };
                const uint32_t dd   = __byte_perm(stage[i].w, 0, sel_d);
                const half2    d2   = *(const half2 *) &dd;
                const half2    bias = make_half2(1152.0f, 1152.0f);
                uint4 out;
                uint32_t * outp = (uint32_t *) &out;
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const uint32_t lo  = __byte_perm(q[l], 0x64646464, 0x5140);
                    const uint32_t hi  = __byte_perm(q[l], 0x64646464, 0x7362);
                    const half2    vlo = __hmul2(__hsub2(*(const half2 *) &lo, bias), d2);
                    const half2    vhi = __hmul2(__hsub2(*(const half2 *) &hi, bias), d2);
                    outp[2*l + 0] = *(const uint32_t *) &vlo;
                    outp[2*l + 1] = *(const uint32_t *) &vhi;
                }
                *(uint4 *) (st_ptr + 64*i) = out;
            }
        }
    };

    const int k_first = blockIdx.y*NC;
    if (k_first < a.n_kv) {
        load_tile(k_first);
    }

    // the KV range of the token, as in the tile kernel: its end, then a fully masked hole [lo, hi) to skip
    int k_end   = a.n_kv;
    int hole_lo = 0;
    int hole_hi = 0;
    if (a.KV_ranges) {
        ggml_cuda_fattn_tile_range(a.KV_ranges, sequence % a.mask_ne3, 0, 1, a.mask_ne1, a.n_kv, k_end, hole_lo, hole_hi);
    } else if (a.KV_max) {
        const int i_KV = sequence*gridDim.x + blockIdx.x;
        const int n_KV = a.n_stream*gridDim.x;
        k_end   = a.KV_max[i_KV];
        hole_lo = a.KV_max[1*n_KV + i_KV];
        hole_hi = a.KV_max[2*n_KV + i_KV];
    }

    const int stride = gridDim.y*NC;
    const auto skip_hole = [&](const int k) {
        if (k < hole_lo || k >= hole_hi) {
            return k;
        }
        return k + (hole_hi - k + stride - 1) / stride * stride;
    };

    uint32_t qa[9][2];
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        qa[j][0] = pack_half2(qv[j].x*a.scale, qv[j].y*a.scale);
        qa[j][1] = pack_half2(qv[j].z*a.scale, qv[j].w*a.scale);
    }

    float o[2][8];
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            o[jj][i] = 0.0f;
        }
    }
    // the softmax state of head `warp`, the same in every lane of the warp
    float m_run = -FLT_MAX/2.0f;
    float l_run = 0.0f;
    if (a.sinks && blockIdx.y == 0) {
        // the sink of a head is one more score, with a zero V row
        m_run = ((const float *) a.sinks)[head0 + warp];
        l_run = 1.0f;
    }

    // B .col column n = t + 4*hi of round r of quad pair q is cell 4*(2*r + (q >> 1)) + t + 16*hi: the quad pairs
    //     of a 16-byte shared load read 4 rows 4 banks apart at dims 32 apart, of an 8-byte load rows 16 banks apart
    const half * k_row  = tile_k + (4*(qp >> 1) + t + 16*hi)*PITCH;
    // B .row: the 8 V dims of this thread, two output blocks of 4; the quad pairs of a 16-byte load are 32 dims apart
    const int    dims_o = 64*warp + 32*(qp & 1) + 8*(qp >> 1) + 16*hi;

    int k0 = skip_hole(k_first);
    if (k0 != k_first && k0 < k_end) {
        load_tile(k0);
    }
    while (k0 < k_end) {
        const half mask_v = maskh[k0 + lane]; // a lane a cell, in flight until the scores are there
        store_tile();
        __syncthreads(); // the tile is visible

        const int k_next = skip_hole(k0 + stride);
        if (k_next < k_end) {
            load_tile(k_next);
        }

        // S = Q K^T over the half of the warp's dims of this quad pair, for its two groups of 8 cells
        float s[2][8];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s[r][i] = 0.0f;
            }
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint4 kb = *(const uint4 *) (k_row + 8*r*PITCH + d_lt + 8*u);
                mma_row_col(s[r], qa[2*u][0],     qa[2*u][1],     kb.x, kb.y);
                mma_row_col(s[r], qa[2*u + 1][0], qa[2*u + 1][1], kb.z, kb.w);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint2 kb = *(const uint2 *) (k_row + 8*r*PITCH + d_rp);
            mma_row_col(s[r], qa[8][0], qa[8][1], kb.x, kb.y);
        }
        // the other half of the dims is in lane ^ 4: half kh keeps round kh, so quad pair q ends with the cells of
        //     group 2*kh + (q >> 1)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float give = kh ? s[0][i] : s[1][i];
            const float keep = kh ? s[1][i] : s[0][i];
            s[0][i] = keep + __shfl_xor_sync(0xFFFFFFFF, give, 4);
        }
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            // C column n = (i & 4) + (t & 2) + (i & 1) is cell 4*group + (n & 3) + 16*(n >> 2)
            const int h = (t & 1) + (i & 2) + 4*hi;
            const int c = 4*(2*kh + (qp >> 1)) + (t & 2) + 16*((i >> 2) & 1);
            *(float2 *) (s_part + (h*NW + warp)*SPITCH + c) = make_float2(s[0][i], s[0][i + 1]);
        }
        __syncthreads(); // the partial scores of all warps are visible

        // online softmax of head `warp` over the 32 cells of the tile, a lane a cell
        {
            float x = __half2float(mask_v);
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                x += s_part[(warp*NW + w)*SPITCH + lane];
            }
            const float m_new = fmaxf(m_run, warp_reduce_max(x));
            const float alpha = expf(m_run - m_new);
            const float p     = expf(x - m_new);
            l_run = l_run*alpha + warp_reduce_sum(p);
            m_run = m_new;
            p_tile[warp*PPITCH + lane] = __float2half(p);
            if (lane == 0) {
                alpha_s[warp] = alpha;
            }
        }
        __syncthreads(); // P and the rescale factors are visible

        // O += P V: rescale the rows of this thread, then 8 steps of 4 cells
        {
            const float a0 = alpha_s[(t & 1) + 4*hi];
            const float a1 = alpha_s[(t & 1) + 4*hi + 2];
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    o[jj][i] *= (i & 2) ? a1 : a0;
                }
            }
#pragma unroll
            for (int s4 = 0; s4 < NC/4; ++s4) {
                const uint2 pa = *(const uint2 *) (p_tile + (t + 4*hi)*PPITCH + 4*s4);
                const uint4 v  = *(const uint4 *) (tile_k + (4*s4 + t)*PITCH + dims_o);
                mma_row_row(o[0], pa.x, pa.y, v.x, v.y);
                mma_row_row(o[1], pa.x, pa.y, v.z, v.w);
            }
        }
        __syncthreads(); // every warp is done with the tile

        k0 = k_next;
    }

    // the share of this block: unnormalized O and (max, sum) of each head, or the normalized O for one block
    if (lane == 0) {
        alpha_s[warp] = gridDim.y == 1 ? fattn_rowsum_inv(l_run) : 1.0f;
        if (gridDim.y != 1) {
            const int j_dst = (sequence*a.n_head + head0 + warp)*gridDim.y + blockIdx.y;
            a.meta[j_dst] = make_float2(m_run, l_run);
        }
    }
    __syncthreads();

    // C element i of output block jj: head (t & 1) + (i & 2) + 4*hi, column n = (i & 4) + (t & 2) + (i & 1), which is
    //     the V dim dims_o + 4*jj + (n & 3) of the thread with hi = n >> 2
    const int dims_c = 64*warp + 32*(qp & 1) + 8*(qp >> 1) + (t & 2);
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const int   h     = (t & 1) + (i & 2) + 4*hi;
        const float f     = alpha_s[h];
        const int   j_dst = (sequence*a.n_head + head0 + h)*gridDim.y + blockIdx.y;
        float * dst_h = a.parts + int64_t(j_dst)*DV + dims_c + 16*((i >> 2) & 1);
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            *(float2 *) (dst_h + 4*jj) = make_float2(o[jj][i]*f, o[jj][i + 1]*f);
        }
    }

    if constexpr (merge) {
        // flash_attn_combine_results, a warp per 32 values of the output: the sums are over the shares in order
        __threadfence();
        ggml_cuda_block_sync(a.flags, gridDim.y*gridDim.z);

        const int n_split = gridDim.y;
        float2 * state = (float2 *) tile_k + warp*MAX_SPLIT;
        for (int c = blockIdx.y + warp*n_split; c < NH*DV/32; c += NW*n_split) {
            const int64_t head = sequence*a.n_head + head0 + c/(DV/32);
            const int     d    = (c % (DV/32))*32 + lane;
            const float2 * meta = a.meta  + head*n_split;
            const float  * part = a.parts + head*n_split*DV + d;

            float kqmax = -INFINITY;
            for (int l = lane; l < n_split; l += 32) {
                state[l] = __ldcg(meta + l);
                kqmax    = fmaxf(kqmax, state[l].x);
            }
            kqmax = warp_reduce_max(kqmax);
            for (int l = lane; l < n_split; l += 32) {
                state[l].x = expf(state[l].x - kqmax);
            }
            __syncwarp();

            constexpr int nchunk = 16; // loads in flight
            float num = 0.0f;
            float den = 0.0f;
#pragma unroll 1
            for (int l = 0; l < n_split; l += nchunk) {
                float v[nchunk];
#pragma unroll
                for (int i = 0; i < nchunk; ++i) {
                    v[i] = l + i < n_split ? __ldcg(part + int64_t(l + i)*DV) : 0.0f;
                }
#pragma unroll
                for (int i = 0; i < nchunk; ++i) {
                    if (l + i < n_split) {
                        const float2 st = state[l + i];
                        num += st.x * v[i];
                        den += st.x * st.y;
                    }
                }
            }
            const float val = fattn_normalize(num, den);
            a.out[head*DV + d] = val;
            if (a.q8 != nullptr) {
                quantize_q8_1_lane(val, a.q8 + (head*DV + d)/QK8_1, lane);
            }
            __syncwarp(); // state is free
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // VOLTA_MMA_AVAILABLE
}

template <ggml_type type_K>
__launch_bounds__(THREADS, 2)
static __global__ void flash_attn_volta_mla_merged(const params a) {
    block<type_K, true>(a);
}

template <ggml_type type_K>
__launch_bounds__(THREADS, 2)
static __global__ void flash_attn_volta_mla(
        const char * __restrict__ Q,
        const char * __restrict__ K,
        const char * __restrict__ V,
        const char * __restrict__ mask,
        const char * __restrict__ sinks,
        const int  * __restrict__ KV_max,
        const int  * __restrict__ KV_rows,
        const int  * __restrict__ KV_ranges,
        float      * __restrict__ dst,
        float2     * __restrict__ dst_meta,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t nb01, const int32_t nb02, const int32_t nb03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t nb31, const int64_t nb32, const int64_t nb33,
        const fattn_rel_pos rel_pos) {
    GGML_UNUSED(rel_pos);
    GGML_UNUSED_VARS(V, max_bias, m0, m1, n_head_log2, logit_softcap, ne00, ne01, nb01, ne10, ne13,
        nb21, nb22, nb23, ne32, nb31, nb32);
    const params a = {
        Q, K, mask, sinks, KV_max, KV_rows, KV_ranges, dst, dst_meta, nullptr, nullptr, nullptr,
        scale, ne02, ne03, ne11, ne12, ne31, ne33, nb02, nb03, nb11, nb12, nb13, nb33,
    };
    block<type_K, false>(a);
}

} // namespace fattn_volta_mla

// The FLASH_ATTN_EXT cases the kernel above takes: Volta, one token, 576/512 with V a view of K, F16 or q8_0 cache, 8 or 16 Q
//     heads on each K/V head, a mask without a head dimension, no softcap or ALiBi. GGML_CUDA_FATTN_VOLTA_MLA = the fewest
//     cells for it, 0 = off.
static bool ggml_cuda_fattn_volta_mla_applies(const int cc, const ggml_tensor * dst) {
    static const int64_t min_kv = [] {
        const char * env = getenv("GGML_CUDA_FATTN_VOLTA_MLA");
        return env != nullptr ? (int64_t) atoll(env) : (int64_t) 1;
    }();
    if (min_kv <= 0 || !volta_mma_available(cc)) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[5]; // see ggml_cuda_flash_attn_ext_mla_rows
    if (rows && (rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) || rows->ne[0] != K->ne[1] || ggml_nrows(rows) != 1 || K->ne[3] != 1)) {
        return false;
    }
    if ((dst->src[4] && dst->src[4]->type != GGML_TYPE_F32) || dst->src[7] || !mask || mask->ne[2] != 1 || mask->type != GGML_TYPE_F16) {
        return false;
    }
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0) || V->type != K->type) {
        return false;
    }
    if (Q->ne[0] != fattn_volta_mla::DKQ || K->ne[0] != fattn_volta_mla::DKQ || V->ne[0] != fattn_volta_mla::DV) {
        return false;
    }
    const int64_t n_gqa = Q->ne[2]/K->ne[2];
    if (Q->ne[1] != 1 || Q->ne[2] != n_gqa*K->ne[2] || (n_gqa != fattn_volta_mla::NH && n_gqa != 2*fattn_volta_mla::NH) || K->ne[1] < min_kv || K->ne[1] % FATTN_KQ_STRIDE != 0) {
        return false;
    }
    // V is read from the K tile
    if (V->data != K->data || V->ne[1] != K->ne[1] || V->ne[2] != K->ne[2] || V->ne[3] != K->ne[3] ||
            V->nb[1] != K->nb[1] || V->nb[2] != K->nb[2] || V->nb[3] != K->nb[3]) {
        return false;
    }
    for (const ggml_tensor * t : {Q, K}) {
        const size_t align = t->type == GGML_TYPE_Q8_0 ? 4 : 16; // q8_0: words, see load_tile
        if ((uintptr_t) t->data % align != 0 || t->nb[0] != ggml_type_size(t->type)) {
            return false;
        }
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % align != 0) {
                return false;
            }
        }
    }
    return K->ne[1]*K->nb[1] <= INT_MAX;
}

// The attention with the merge of the shares in the same launch: no scan of the mask runs before it and all blocks are resident
//     at once, which takes up to the whole GPU: not beside the launches of another context or stream. The shares are those of
//     launch_fattn, and so is every value. GGML_CUDA_NO_FATTN_MLA_MERGE=1 turns it off.
template <ggml_type type_K>
static bool ggml_cuda_flash_attn_ext_volta_mla_merged(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int max_blocks) {
    using namespace fattn_volta_mla;
    static const bool disabled = getenv("GGML_CUDA_NO_FATTN_MLA_MERGE") != nullptr;
    const ggml_tensor * Q      = dst->src[0];
    const ggml_tensor * K      = dst->src[1];
    const ggml_tensor * mask   = dst->src[3];
    const ggml_tensor * sinks  = dst->src[4];
    const ggml_tensor * rows   = dst->src[5];
    const ggml_tensor * ranges = rows == nullptr ? dst->src[6] : nullptr;
    if (disabled || ggml_cuda_has_concurrent_events(ctx) || ggml_backend_cuda_context::n_on_device(ctx.device) > 1 ||
            ggml_cuda_info().devices[ctx.device].physical_share_count > 1 || Q->ne[3] != 1 || K->ne[3] != 1 ||
            ctx.fattn_gate.mul != nullptr || ggml_get_op_params_i32(dst, 7) != 0 ||
            ggml_flash_attn_ext_has_rel_pos(dst) || !ggml_is_contiguous(dst) ||
            (rows == nullptr && ranges == nullptr && ggml_cuda_fattn_range_scan_pays(K, dst->src[2], true)) ||
            (ranges != nullptr && (ranges->ne[1] != mask->ne[1] || ranges->ne[3] != mask->ne[3]))) {
        return false;
    }
    const int n_group   = Q->ne[2]/NH;
    const int n_visible = ranges != nullptr ? ggml_get_op_params_i32(dst, 5) : 0;
    int64_t   n_cells   = K->ne[1];
    if (n_visible > 0) {
        n_cells = std::min<int64_t>(n_cells, GGML_PAD(int64_t(n_visible) + 1, FATTN_KQ_STRIDE) + FATTN_KQ_STRIDE);
    }
    const int n_split = std::min<int64_t>((n_cells + NC - 1)/NC, max_blocks/n_group);
    if (n_split < 2 || n_split > MAX_SPLIT) {
        return false;
    }

    ggml_cuda_pool_alloc<float>  parts(ctx.pool(), (size_t) n_split*ggml_nelements(dst));
    ggml_cuda_pool_alloc<float2> meta (ctx.pool(), (size_t) n_split*ggml_nrows(dst));

    params p    = {};
    p.Q         = (const char *) Q->data;
    p.K         = (const char *) K->data;
    p.mask      = (const char *) mask->data;
    p.sinks     = sinks  != nullptr ? (const char *) sinks->data : nullptr;
    p.KV_rows   = rows   != nullptr ? (const int *) rows->data   : nullptr;
    p.KV_ranges = ranges != nullptr ? (const int *) ranges->data : nullptr;
    p.parts     = parts.get();
    p.meta      = meta.get();
    p.out       = (float *) dst->data;
    p.flags     = ctx.block_flags_get();
    p.n_head    = Q->ne[2];
    p.n_stream  = 1;
    p.n_kv      = K->ne[1];
    p.n_kv_head = K->ne[2];
    p.mask_ne1  = mask->ne[1];
    p.mask_ne3  = mask->ne[3];
    p.q_nb2     = Q->nb[2];
    p.q_nb3     = Q->nb[3];
    p.k_nb1     = K->nb[1];
    p.k_nb2     = K->nb[2];
    p.k_nb3     = K->nb[3];
    p.mask_nb3  = mask->nb[3];
    memcpy(&p.scale, dst->op_params, sizeof(float));
    // as launch_fattn gives the copy to its combine
    if (ggml_nelements(dst) % MATRIX_ROW_PADDING == 0) {
        int64_t ne_padded = 0;
        p.q8 = (block_q8_1 *) ctx.q8_1_emit_alloc(dst, ne_padded, ggml_nelements(dst));
        GGML_ASSERT(p.q8 == nullptr || ggml_nelements(dst) % ne_padded == 0);
    }

    const dim3 grid(1, n_split, n_group);
    const dim3 dims(32, NW, 1);
    flash_attn_volta_mla_merged<type_K><<<grid, dims, 0, ctx.stream()>>>(p);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template <ggml_type type_K>
static void ggml_cuda_flash_attn_ext_volta_mla(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using namespace fattn_volta_mla;
    GGML_ASSERT(dst->src[1]->type == type_K);
    fattn_kernel_t kernel = flash_attn_volta_mla<type_K>;

    // two blocks of ~46 KiB per SM need the largest shared memory carveout
    static bool carveout_set[GGML_CUDA_MAX_DEVICES] = {false};
    static int  max_blocks  [GGML_CUDA_MAX_DEVICES] = {0};
    const int id = ggml_cuda_get_device();
    if (!carveout_set[id]) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(flash_attn_volta_mla_merged<type_K>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks[id], flash_attn_volta_mla_merged<type_K>, THREADS, 0));
        max_blocks[id] *= ggml_cuda_info().devices[id].nsm;
        carveout_set[id] = true;
    }
    if (ggml_cuda_flash_attn_ext_volta_mla_merged<type_K>(ctx, dst, max_blocks[id])) {
        return;
    }

    launch_fattn<DV, 1, NH>(ctx, dst, kernel, NW, 0, NC, false, false, false, false, 32);
}
