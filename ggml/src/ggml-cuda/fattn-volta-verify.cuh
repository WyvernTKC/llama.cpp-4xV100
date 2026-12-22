#pragma once

#include "common.cuh"
#include "fattn-common.cuh"

// Flash attention for the verify of drafted tokens on Volta tensor cores (mma.m8n8k4): 2 to 8 tokens deep in an F16
// cache, 6 Q heads per K/V head, head size 256 (Qwen3.8-27B and Quokka at one K/V head per device). F32 Q, F16 K/V, an
// F16 mask broadcast over the heads (KV ranges allowed), F32 dst, no sinks/softcap/ALiBi.
//
// Adapted from https://github.com/inscora-oss/llama-superfast-v100-BWE-q8-dflash2 (MIT License),
// ggml/src/ggml-cuda/fattn-verify-stream.cuh (fvs::verify_stream, its F16 path with the PV warps on half of the K rows).
// Changed here: the F16 path only, one block per 8 tokens (no token pairs, no list of used tiles), the end of the keys
// from the KV ranges of ggml_flash_attn_ext_set_kv_ranges, splits of whole tiles, and flash_attn_combine_results for the
// partials (it also applies the fused attention gate).
//
// One block of 8 warps per (K/V head, split of the keys, stream), one block per SM. The 48 rows of a group (8 tokens x 6
// heads, row = token*6 + head) stay in shared memory as F16, scaled by scale*log2(e); rows past the tokens are zero. The
// keys go through in tiles of 64, and two warp groups work one tile apart:
//   warps 0-3 (QK): S = K Q^T for 32 keys x 24 rows per warp from K in shared memory, the online softmax in F32 (exp2),
//     P = exp2(S - m) as F16 into shared memory (two buffers), the rescale factor of each row. They load the first 8 of
//     the 16 K rows per lane of the next tile (a warp load reads one 512-byte row) one tile ahead into registers.
//   warps 4-7 (PV): O^T += V^T P^T for the tile before, 64 dims per warp in F32, V read from global memory straight
//     into the A fragments one tile ahead in registers. They load and store the other 8 K rows per lane.
// Barriers per tile: one __syncthreads, a 128-thread one in the QK group (the max exchange) and a 256-thread one that
// gives the K tile to the PV warps for their rows. At the end O goes into shared memory over Q and K, and out as rows in
// 16-byte stores: each block writes unnormalised F32 partials and (max, sum) per row.

namespace fattn_volta_verify {

constexpr int D       = 256;
constexpr int G       = 6;        // Q heads per K/V head
constexpr int NT      = 6;        // n tiles of 8 rows
constexpr int NR      = NT*8;     // 48 rows
constexpr int MAX_TOK = NR/G;     // 8 tokens
constexpr int TK      = 64;       // keys per tile
constexpr int NW      = 8;
constexpr int NTH     = NW*32;
constexpr int QST     = D  + 8;   // Q and K row stride in halves: conflict-free fragment loads
constexpr int KST     = D  + 8;
constexpr int PST     = TK + 8;   // P and mask row stride in halves
constexpr int MST     = TK + 8;
constexpr int KP      = 8;        // of the 16 K rows per lane of a tile, the PV warps load and store the last KP
constexpr int KQ      = 16 - KP;  // and the QK warps the first KQ

struct smem_t {
    half  Q[NR*QST];
    half  K[TK*KST];
    half  P[2][NR*PST];
    half  M[2][8*MST];
    float redmax[2][NR];
    float redsum[2][NR];
    float alpha[2][NR];
    int   resc[2][2];   // per P buffer and row group of the QK phase: does any row of the group rescale O (a factor != 1)
    float m[NR];
};

constexpr int64_t MIN_KV_TOK_DEFAULT = 12288; // keys x tokens

constexpr int OST = D + 8; // row stride in floats of O in shared memory at the end, over Q and K
static_assert(NR*OST*sizeof(float) <= offsetof(smem_t, P), "O does not fit over Q and K");

struct params {
    const float * q;
    const char  * k;
    const char  * v;
    const char  * mask;
    const int   * ranges;  // per mask row {end, hole_begin, hole_end} (ggml_flash_attn_ext_set_kv_ranges), or nullptr
    float       * dst;     // nsplit == 1: the output
    float       * parts;   // nsplit > 1: [stream][token][head][split][D], as flash_attn_combine_results reads them
    float2      * meta;    //             [stream][token][head][split] {max in natural log units, sum}
    int n_tok, n_head, n_kv_heads, n_kv, nsplit, ranges_ne1;
    int64_t q_nb1, q_nb2, q_nb3; // bytes
    int64_t k_nb1, k_nb2, k_nb3;
    int64_t v_nb1, v_nb2, v_nb3;
    int64_t m_nb1, m_nb3;
    float qscale;              // scale * log2(e)
};

#ifdef VOLTA_MMA_AVAILABLE
static __device__ __forceinline__ void mma_rc(float (&c)[8], const uint32_t a0, const uint32_t a1, const uint32_t b0, const uint32_t b1) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void mma_cc(float (&c)[8], const uint32_t a0, const uint32_t a1, const uint32_t b0, const uint32_t b1) {
    asm("mma.sync.aligned.m8n8k4.col.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ float ex2(const float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// 8 halves of a K or V row
static __device__ __forceinline__ uint4 ld_row8(const char * p) {
    return __ldg((const uint4 *) p);
}
#endif // VOLTA_MMA_AVAILABLE

static __global__ void __launch_bounds__(NTH, 1) flash_attn_ext_volta_verify(const params p) {
#ifdef VOLTA_MMA_AVAILABLE
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    extern __shared__ __align__(16) unsigned char smem_volta_verify[];
    smem_t & s = *reinterpret_cast<smem_t *>(smem_volta_verify);

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int w    = tid >> 5;
    const int l4   = lane & 3;
    const int hi   = lane >> 4;
    const int qp   = (lane >> 2) & 3;
    const bool isQK = w < 4;

    const int n_tok = p.n_tok;
    const int n_head = p.n_head;
    const int nsplit = p.nsplit;
    const int strm  = blockIdx.y;
    const int kvh   = blockIdx.x % p.n_kv_heads;
    const int split = blockIdx.x / p.n_kv_heads;
    // the outputs of this stream's tokens: [stream][token][head]
    const int64_t otok0 = (int64_t) strm*n_tok;

    const char * Q    = (const char *) p.q + strm*p.q_nb3;
    const char * mask = p.mask + strm*p.m_nb3;

    // the keys any row sees end at the largest end of their KV ranges; the splits divide the tiles up to it
    int n_kv_used = p.n_kv;
    if (p.ranges != nullptr) {
        int end = 0;
        for (int t = 0; t < n_tok; ++t) {
            end = max(end, p.ranges[3*((int64_t) strm*p.ranges_ne1 + t)]);
        }
        n_kv_used = min(p.n_kv, (end + TK - 1)/TK*TK);
    }
    const int ntiles = n_kv_used / TK;
    const int it0 = (int)(((int64_t) split     *ntiles)/nsplit);
    const int it1 = (int)(((int64_t)(split + 1)*ntiles)/nsplit);
    const int nt  = it1 - it0;
    // the first key of the split's tile k (0 <= k < nt)
    auto key0 = [&](const int k) -> int64_t { return (int64_t)(it0 + k)*TK; };
    const int nrows = n_tok*G;

    // Q -> F16, scaled; the rows past the tokens are zero
    for (int idx = tid; idx < NR*(D/4); idx += NTH) {
        const int r = idx / (D/4), c4 = idx % (D/4);
        const int tok = r / G, hl = r % G;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r < nrows) {
            v = *(const float4 *)(Q + tok*p.q_nb1 + (kvh*G + hl)*p.q_nb2 + 16*c4);
        }
        const half2 h0 = __floats2half2_rn(v.x*p.qscale, v.y*p.qscale);
        const half2 h1 = __floats2half2_rn(v.z*p.qscale, v.w*p.qscale);
        *(uint2 *) &s.Q[r*QST + 4*c4] = make_uint2(*(const uint32_t *) &h0, *(const uint32_t *) &h1);
    }
    // the mask of the first tile (64 threads: 8 tokens x 8 chunks of 8 keys)
    if (tid < 64 && nt > 0) {
        const int tok = tid >> 3, c = tid & 7;
        uint4 mv = make_uint4(0, 0, 0, 0);
        if (tok < n_tok) {
            mv = *(const uint4 *)(mask + tok*p.m_nb1 + (key0(0) + 8*c)*2);
        }
        *(uint4 *) &s.M[0][tok*MST + 8*c] = mv;
    }
    if (tid < NR) {
        s.m[tid] = -INFINITY;
        s.alpha[0][tid] = 1.0f;
        s.alpha[1][tid] = 1.0f;
        if (tid < 4) {
            s.resc[tid >> 1][tid & 1] = 0;
        }
    }

    const char * Kbase = p.k + strm*p.k_nb3 + kvh*p.k_nb2;
    const int ka   = (w >> 1) & 1; // key group of the QK phase (32 keys)
    const int rg   = w & 1;        // row group of the QK phase (24 rows)
    const int keyA = 32*ka + l4 + 4*(qp & 1) + 8*hi + 16*(qp >> 1); // this thread's key in the QK A fragment
    // a lane's 8 dims of a row: dims 8*lane.. of K, dims vd.. of V
    const int vd   = 64*(w & 3) + 16*qp + 8*hi;
    const int kofs = 16*lane;
    const char * Vbase = p.v + strm*p.v_nb3 + kvh*p.v_nb2 + (int64_t) l4*p.v_nb1 + 2*vd;

    // The two groups have their own loops (their register state is disjoint); both cross the same barriers nt + 2 times.
    if (isQK) {
        uint4 kreg[KQ];
        float mrun[3][4], lrun[3][4];
#pragma unroll
        for (int t = 0; t < 3; ++t) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                mrun[t][j] = -INFINITY;
                lrun[t][j] = 0.0f;
            }
        }
        if (nt > 0) {
            {
                const char * kp = Kbase + (key0(0) + w)*p.k_nb1 + kofs;
#pragma unroll
                for (int rr = 0; rr < KQ; ++rr, kp += 4*p.k_nb1) {
                    kreg[rr] = ld_row8(kp);
                }
            }
#pragma unroll
            for (int rr = 0; rr < KQ; ++rr) {
                *(uint4 *) &s.K[(4*rr + w)*KST + 8*lane] = kreg[rr];
            }
            if (nt > 1) {
                const char * kp = Kbase + (key0(1) + w)*p.k_nb1 + kofs;
#pragma unroll
                for (int rr = 0; rr < KQ; ++rr, kp += 4*p.k_nb1) {
                    kreg[rr] = ld_row8(kp);
                }
            }
        }
        __syncthreads();

        for (int j = 0; j <= nt; ++j) {
            if (j < nt) {
                const int b = j & 1;
                // the mask of the next tile: loaded now, stored after the QK phase
                uint4 mnext = make_uint4(0, 0, 0, 0);
                const bool has_next = j + 1 < nt;
                if (tid < 64 && has_next && (tid >> 3) < n_tok) {
                    mnext = *(const uint4 *)(mask + (tid >> 3)*p.m_nb1 + (key0(j + 1) + 8*(tid & 7))*2);
                }

                // S = K Q^T for 32 keys x 24 rows, two accumulator sets over the dims
                float S[2][3][8];
#pragma unroll
                for (int a = 0; a < 2; ++a) {
#pragma unroll
                    for (int t = 0; t < 3; ++t) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            S[a][t][i] = 0.0f;
                        }
                    }
                }
                {
                    const half * Krow = s.K + keyA*KST;
                    const half * Qrow = s.Q + (24*rg + l4 + 4*hi)*QST;
#pragma unroll
                    for (int c = 0; c < D/8; ++c) {
                        const uint4 kf = *(const uint4 *)(Krow + 8*c);
#pragma unroll
                        for (int t = 0; t < 3; ++t) {
                            const uint4 qf = *(const uint4 *)(Qrow + 8*t*QST + 8*c);
                            mma_rc(S[c % 2][t], kf.x, kf.y, qf.x, qf.y);
                            mma_rc(S[c % 2][t], kf.z, kf.w, qf.z, qf.w);
                        }
                    }
                }
                if (j + 1 < nt) {
                    asm volatile("bar.arrive 2, 256;" ::: "memory"); // this warp is done reading the K tile
                }
                // the mask in log2 units, at the keys and rows of this lane's accumulators
#pragma unroll
                for (int t = 0; t < 3; ++t) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int qrow = 24*rg + 8*t + (i & 4) + (lane & 2) + (i & 1);
                        const int key  = 32*ka + (lane & 1) + (i & 2) + 4*(qp & 1) + 8*hi + 16*(qp >> 1);
                        S[0][t][i] += S[1][t][i];
                        S[0][t][i] += LOG2E*__half2float(s.M[b][(qrow / G)*MST + key]);
                    }
                }

                float mx[3][4];
#pragma unroll
                for (int t = 0; t < 3; ++t) {
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const int i = (jj & 1) + 2*(jj & 2); // 0, 1, 4, 5
                        float v = fmaxf(S[0][t][i], S[0][t][i | 2]);
                        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v,  1));
                        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v,  4));
                        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v,  8));
                        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 16));
                        mx[t][jj] = v;
                    }
                }
                if ((lane & 0x1D) == 0) {
#pragma unroll
                    for (int t = 0; t < 3; ++t) {
#pragma unroll
                        for (int jj = 0; jj < 4; ++jj) {
                            const int i = (jj & 1) + 2*(jj & 2);
                            s.redmax[ka][24*rg + 8*t + (i & 4) + (lane & 2) + (i & 1)] = mx[t][jj];
                        }
                    }
                }
                asm volatile("bar.sync 1, 128;" ::: "memory"); // the max exchange; each QK warp is also done reading the K tile
                // P = exp2(S - m); the rescale factor of the row; per-lane row sums
                bool moved = false;
#pragma unroll
                for (int t = 0; t < 3; ++t) {
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const int i = (jj & 1) + 2*(jj & 2);
                        const int qrow = 24*rg + 8*t + (i & 4) + (lane & 2) + (i & 1);
                        const int key  = 32*ka + (lane & 1) + (i & 2) + 4*(qp & 1) + 8*hi + 16*(qp >> 1);
                        const float mt = fmaxf(mx[t][jj], s.redmax[ka ^ 1][qrow]);
                        const float mo = mrun[t][jj];
                        const float mn = fmaxf(mo, mt);
                        const float al = mn == -INFINITY ? 1.0f : ex2(mo - mn);
                        mrun[t][jj] = mn;
                        moved |= al != 1.0f;
                        if (ka == 0 && (lane & 0x1D) == 0) {
                            s.alpha[b][qrow] = al;
                        }
                        const float ms = mn == -INFINITY ? 0.0f : mn;
                        const float p0 = ex2(S[0][t][i]     - ms);
                        const float p1 = ex2(S[0][t][i | 2] - ms);
                        s.P[b][qrow*PST + key]     = __float2half(p0);
                        s.P[b][qrow*PST + key + 2] = __float2half(p1);
                        lrun[t][jj] = lrun[t][jj]*al + (p0 + p1);
                    }
                }
                const bool any_moved = __any_sync(0xffffffff, moved);
                if (ka == 0 && lane == 0) {
                    s.resc[b][rg] = any_moved;
                }

                // the next K tile (loaded one iteration ago) into shared memory, then the one after it into registers
                if (has_next) {
#pragma unroll
                    for (int rr = 0; rr < KQ; ++rr) {
                        *(uint4 *) &s.K[(4*rr + w)*KST + 8*lane] = kreg[rr];
                    }
                    if (tid < 64) {
                        *(uint4 *) &s.M[b ^ 1][(tid >> 3)*MST + 8*(tid & 7)] = mnext;
                    }
                    if (j + 2 < nt) {
                        const char * kp = Kbase + (key0(j + 2) + w)*p.k_nb1 + kofs;
#pragma unroll
                        for (int rr = 0; rr < KQ; ++rr, kp += 4*p.k_nb1) {
                            kreg[rr] = ld_row8(kp);
                        }
                    }
                }
            }
            __syncthreads();
        }

        // row sums: per-lane partials -> lanes -> the two key groups
        float lsum[3][4];
#pragma unroll
        for (int t = 0; t < 3; ++t) {
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                float v = lrun[t][jj];
                v += __shfl_xor_sync(0xffffffff, v,  1);
                v += __shfl_xor_sync(0xffffffff, v,  4);
                v += __shfl_xor_sync(0xffffffff, v,  8);
                v += __shfl_xor_sync(0xffffffff, v, 16);
                lsum[t][jj] = v;
            }
        }
        if ((lane & 0x1D) == 0) {
#pragma unroll
            for (int t = 0; t < 3; ++t) {
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const int i = (jj & 1) + 2*(jj & 2);
                    const int qrow = 24*rg + 8*t + (i & 4) + (lane & 2) + (i & 1);
                    s.redsum[ka][qrow] = lsum[t][jj];
                    if (ka == 0) {
                        s.m[qrow] = mrun[t][jj];
                    }
                }
            }
        }
        __syncthreads();
        if (nsplit > 1 && tid < nrows) {
            const int tok = tid / G, head = kvh*G + tid % G;
            const float mm = s.m[tid];
            p.meta[((otok0 + tok)*n_head + head)*nsplit + split] =
                make_float2(mm == -INFINITY ? -INFINITY : mm*LN2, s.redsum[0][tid] + s.redsum[1][tid]);
        }
    } else {
        float O[2][NT][8];
        uint4 vreg[16];
        uint4 kreg[KP];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    O[u][t][i] = 0.0f;
                }
            }
        }
        if (nt > 0) {
            const char * vp = Vbase + key0(0)*p.v_nb1;
#pragma unroll
            for (int q = 0; q < 16; ++q, vp += 4*p.v_nb1) {
                vreg[q] = ld_row8(vp);
            }
        }
        // the PV warps load the last KP K rows per lane of a tile and store them to shared memory
        const int wk = w & 3;
        if (nt > 0) {
            {
                const char * kp = Kbase + (key0(0) + wk + 4*KQ)*p.k_nb1 + kofs;
#pragma unroll
                for (int rr = 0; rr < KP; ++rr, kp += 4*p.k_nb1) {
                    kreg[rr] = ld_row8(kp);
                }
            }
#pragma unroll
            for (int rr = 0; rr < KP; ++rr) {
                *(uint4 *) &s.K[(4*(KQ + rr) + wk)*KST + 8*lane] = kreg[rr];
            }
            if (nt > 1) {
                const char * kp = Kbase + (key0(1) + wk + 4*KQ)*p.k_nb1 + kofs;
#pragma unroll
                for (int rr = 0; rr < KP; ++rr, kp += 4*p.k_nb1) {
                    kreg[rr] = ld_row8(kp);
                }
            }
        }
        __syncthreads();

        for (int j = 0; j <= nt; ++j) {
            if (j >= 1) {
                const int b = (j - 1) & 1;
                const half * Prow = s.P[b] + (l4 + 4*hi)*PST;
                // O times the factors of the tile, when any of them is not 1
                if (s.resc[b][0] | s.resc[b][1]) {
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const float2 al = *(const float2 *) &s.alpha[b][8*t + 4*h + (lane & 2)];
#pragma unroll
                            for (int u = 0; u < 2; ++u) {
                                O[u][t][4*h + 0] *= al.x;
                                O[u][t][4*h + 1] *= al.y;
                                O[u][t][4*h + 2] *= al.x;
                                O[u][t][4*h + 3] *= al.y;
                            }
                        }
                    }
                }
                // O^T += V^T P^T for 64 dims x 48 rows over the 64 keys of the tile; V of the next tile is loaded as
                //   this one is used
                const bool has_next = j < nt;
                const char * vp = Vbase + (has_next ? key0(j) : 0)*p.v_nb1;
#pragma unroll
                for (int c = 0; c < TK/8; ++c) {
                    const uint4 v0 = vreg[2*c], v1 = vreg[2*c + 1];
                    if (has_next) {
                        vreg[2*c]     = ld_row8(vp);
                        vreg[2*c + 1] = ld_row8(vp + 4*p.v_nb1);
                    }
                    vp += 8*p.v_nb1;
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const uint4 pf = *(const uint4 *)(Prow + 8*t*PST + 8*c);
                        mma_cc(O[0][t], v0.x, v0.y, pf.x, pf.y);
                        mma_cc(O[1][t], v0.z, v0.w, pf.x, pf.y);
                        mma_cc(O[0][t], v1.x, v1.y, pf.z, pf.w);
                        mma_cc(O[1][t], v1.z, v1.w, pf.z, pf.w);
                    }
                }
            }
            if (j + 1 < nt) {
                asm volatile("bar.sync 2, 256;" ::: "memory"); // every QK warp is done reading the K tile
#pragma unroll
                for (int rr = 0; rr < KP; ++rr) {
                    *(uint4 *) &s.K[(4*(KQ + rr) + wk)*KST + 8*lane] = kreg[rr];
                }
                if (j + 2 < nt) {
                    const char * kp = Kbase + (key0(j + 2) + wk + 4*KQ)*p.k_nb1 + kofs;
#pragma unroll
                    for (int rr = 0; rr < KP; ++rr, kp += 4*p.k_nb1) {
                        kreg[rr] = ld_row8(kp);
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads(); // pairs with the row-sum barrier of the QK group; Q and K are not read after it

        // O into shared memory over Q and K
        float * so = reinterpret_cast<float *>(smem_volta_verify);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int qrow = 8*t + (i & 4) + (lane & 2) + (i & 1);
                    const int dim  = 64*(w & 3) + 16*qp + 8*hi + 4*u + (lane & 1) + (i & 2);
                    so[qrow*OST + dim] = O[u][t][i];
                }
            }
        }
    }
    __syncthreads();

    // the rows of the tokens to global memory, 16 bytes a thread. A loop and not one store per accumulator: the
    //   unrolled stores were 87 KiB of the 151 KiB of code, and the warps stalled on instruction fetch (96.9 us with the
    //   combine at 8k keys and 5 tokens, 36.0 us with the loop)
    const float * so = reinterpret_cast<const float *>(smem_volta_verify);
#pragma unroll 1
    for (int idx = tid; idx < nrows*(D/4); idx += NTH) {
        const int r    = idx / (D/4);
        const int c4   = idx % (D/4);
        const int tok  = r / G;
        const int head = kvh*G + r % G;
        const int64_t row = (otok0 + tok)*n_head + head;
        float4 v = *(const float4 *)(so + r*OST + 4*c4);
        if (nsplit == 1) {
            const float sum = s.redsum[0][r] + s.redsum[1][r];
            v.x /= sum;
            v.y /= sum;
            v.z /= sum;
            v.w /= sum;
            *(float4 *)(p.dst + row*D + 4*c4) = v;
        } else {
            *(float4 *)(p.parts + (row*nsplit + split)*D + 4*c4) = v;
        }
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif // VOLTA_MMA_AVAILABLE
}

} // namespace fattn_volta_verify

// The FLASH_ATTN_EXT cases of the Volta verify kernels (head sizes 128, 256, 512): 2 to max_tok tokens, head size D, G Q heads
// per K/V head, F32 Q, F16 K/V (V may be a view of K or not), an F16 mask broadcast over the heads with one stream per Q
// stream (KV ranges allowed), no sinks/softcap/ALiBi/kv_rows/chunk lists/relative positions/LSE/sparse n_kv_max, the KV
// length a multiple of FATTN_KQ_STRIDE, 16-byte aligned rows, and at least min_kv_tok keys x tokens (0 = none).
static bool ggml_cuda_fattn_volta_verify_shape_ok(const int cc, const ggml_tensor * dst, const int64_t D, const int64_t G,
        const int64_t max_tok, const int64_t min_kv_tok) {
    if (min_kv_tok <= 0 || !volta_mma_available(cc)) {
        return false;
    }
    const ggml_tensor * Q      = dst->src[0];
    const ggml_tensor * K      = dst->src[1];
    const ggml_tensor * V      = dst->src[2];
    const ggml_tensor * mask   = dst->src[3];
    const ggml_tensor * ranges = dst->src[6];
    // src[4] sinks, src[5] kv_rows, src[6] KV ranges (fine), src[7] chunk list, src[8]/src[9] relative positions
    if (!mask || dst->src[4] || dst->src[5] || dst->src[7] || dst->src[8] || dst->src[9] || ggml_flash_attn_ext_has_bias(dst)) {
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
    if (Q->ne[0] != D || K->ne[0] != D || V->ne[0] != D || Q->ne[1] < 2 || Q->ne[1] > max_tok) {
        return false;
    }
    if (K->ne[2] == 0 || Q->ne[2] != G*K->ne[2] || V->ne[2] != K->ne[2] || V->ne[1] != K->ne[1] || Q->ne[3] > 65535 ||
            K->ne[3] != Q->ne[3] || V->ne[3] != Q->ne[3] || mask->ne[2] != 1 || mask->ne[3] != Q->ne[3]) {
        return false;
    }
    if (K->ne[1]*Q->ne[1] < min_kv_tok || K->ne[1] % FATTN_KQ_STRIDE != 0 || K->ne[1] > INT_MAX || mask->ne[0] < K->ne[1] ||
            mask->ne[1] < Q->ne[1]) {
        return false;
    }
    if (ranges != nullptr && (ranges->type != GGML_TYPE_I32 || !ggml_is_contiguous(ranges) || ranges->ne[0] != 3 ||
            ranges->ne[1] != mask->ne[1] || ranges->ne[2] != 1 || ranges->ne[3] != mask->ne[3])) {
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
    return true;
}

// 2 to 8 tokens, 6 Q heads per K/V head, at least GGML_CUDA_FATTN_VOLTA_VERIFY keys x tokens (default 12288, 0 = off).
// V100 at 150 W, 1 K/V head, F16, us per call with the combine against the kernels it replaces (tile with 2 Q heads per
// block below 16k keys, MMA padded to 8 heads above): 5 tokens 38.4 -> 21.6 at 4k keys, 65.9 -> 36.0 at 8k, 119.5 -> 80.6
// at 32k, 324.9 -> 242.1 at 128k; 6 tokens the same; 2 tokens 36.8 -> 31.1 at 8k, 246.5 -> 229.7 at 128k. Its cost is
// about the same for 2 and 8 tokens (17.6 and 19.8 at 1k keys) while that of the other kernels grows with the tokens, so
// the limit is on keys x tokens: 2 tokens 19.1 -> 18.9 at 4k and 28.0 -> 25.2 at 6k, 3 tokens 21.2 -> 19.1 at 3k and
// 28.1 -> 19.4 at 4k, 5 tokens 16.4 -> 18.3 at 1k and 24.4 -> 18.9 at 2k. A few-token ubatch sees the cache in steps of
// LLAMA_KV_PAD_SMALL (1024) cells and both kernels stop at the end of the keys, so a view of 2k cells holds 1k to 2k
// keys: 5 tokens there are even. One token stays on the tile kernel.
static bool ggml_cuda_fattn_volta_verify_applies(const int cc, const ggml_tensor * dst) {
    using namespace fattn_volta_verify;
    static const int64_t min_kv_tok = [] {
        const char * env = getenv("GGML_CUDA_FATTN_VOLTA_VERIFY");
        return env != nullptr ? (int64_t) atoll(env) : MIN_KV_TOK_DEFAULT;
    }();
    return ggml_cuda_fattn_volta_verify_shape_ok(cc, dst, D, G, MAX_TOK, min_kv_tok);
}

static void ggml_cuda_flash_attn_ext_volta_verify(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using namespace fattn_volta_verify;
    const ggml_tensor * Q      = dst->src[0];
    const ggml_tensor * K      = dst->src[1];
    const ggml_tensor * V      = dst->src[2];
    const ggml_tensor * mask   = dst->src[3];
    const ggml_tensor * ranges = dst->src[6];
    cudaStream_t stream = ctx.stream();

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int n_tok  = Q->ne[1];
    const int n_head = Q->ne[2];
    const int nkvh   = K->ne[2];
    const int n_kv   = K->ne[1];
    const int n_strm = Q->ne[3];

    // one block per SM; the tiles of a K/V head go to as many blocks as fit one wave, the same whole number of tiles
    //   each (the last block fewer): the longest block sets the time and fewer partials make the combine shorter
    const int nsm     = ggml_cuda_info().devices[ctx.device].nsm;
    const int ntiles  = n_kv / TK;
    const int nblocks = std::max(1, nsm / nkvh);
    const int tpb     = (ntiles + nblocks - 1) / nblocks;
    const int nsplit  = (ntiles + tpb - 1) / tpb;

    ggml_cuda_pool_alloc<float>  parts(ctx.pool());
    ggml_cuda_pool_alloc<float2> meta(ctx.pool());
    if (nsplit > 1) {
        parts.alloc((size_t) n_strm*n_tok*n_head*nsplit*D);
        meta.alloc((size_t) n_strm*n_tok*n_head*nsplit);
    }

    params p;
    p.q          = (const float *) Q->data;
    p.k          = (const char *) K->data;
    p.v          = (const char *) V->data;
    p.mask       = (const char *) mask->data;
    p.ranges     = ranges ? (const int *) ranges->data : nullptr;
    p.dst        = (float *) dst->data;
    p.parts      = parts.ptr;
    p.meta       = meta.ptr;
    p.n_tok      = n_tok;
    p.n_head     = n_head;
    p.n_kv_heads = nkvh;
    p.n_kv       = n_kv;
    p.nsplit     = nsplit;
    p.ranges_ne1 = ranges ? (int) ranges->ne[1] : 0;
    p.q_nb1      = Q->nb[1];
    p.q_nb2      = Q->nb[2];
    p.q_nb3      = Q->nb[3];
    p.k_nb1      = K->nb[1];
    p.k_nb2      = K->nb[2];
    p.k_nb3      = K->nb[3];
    p.v_nb1      = V->nb[1];
    p.v_nb2      = V->nb[2];
    p.v_nb3      = V->nb[3];
    p.m_nb1      = mask->nb[1];
    p.m_nb3      = mask->nb[3];
    p.qscale     = scale*1.4426950408889634f;

    CUDA_SET_SHARED_MEMORY_LIMIT(flash_attn_ext_volta_verify, sizeof(smem_t));
    const dim3 grid(nsplit*nkvh, n_strm, 1);
    flash_attn_ext_volta_verify<<<grid, NTH, sizeof(smem_t), stream>>>(p);
    CUDA_CHECK(cudaGetLastError());

    if (nsplit > 1) {
        constexpr int DS = 64; // columns per block, see flash_attn_combine_results
        const dim3 block_dim_combine(DS, 1, 1);
        const dim3 blocks_num_combine(n_tok, n_head, n_strm*(D/DS));
        const size_t nbytes_shared_combine = nsplit*sizeof(float2);

        // the gate after the attention, which the combine applies: it writes the gated output in place of dst
        ggml_tensor * out     = dst;
        const float * gate    = nullptr;
        int64_t       gate_s1 = 0;
        if (ctx.fattn_gate.mul != nullptr && n_strm == 1) {
            out     = ctx.fattn_gate.mul;
            gate    = (const float *) ctx.fattn_gate.cont->src[0]->data;
            gate_s1 = ctx.fattn_gate.cont->src[0]->nb[1] / sizeof(float);
            ctx.fattn_gate.done = true;
        }

        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, nbytes_shared_combine, stream);
        ggml_cuda_kernel_launch(flash_attn_combine_results<D, DS>, launch_params,
            (const float *) parts.ptr, (const float2 *) meta.ptr, (float *) out->data, nsplit, (block_q8_1 *) nullptr, gate, gate_s1, 0);
        CUDA_CHECK(cudaGetLastError());
    }
}
