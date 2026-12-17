#pragma once

#include "fattn-volta-verify.cuh"

// Flash attention for the verify of drafted tokens on Volta tensor cores (mma.m8n8k4): 2 to 6 tokens deep in an F16
// cache, 8 Q heads per K/V head, head size 512 (gemma-4-31B global layers at one K/V head per device). Same inputs and
// outputs as fattn-volta-verify.cuh (head size 256), with which it shares the params and the mma helpers.
//
// One block of 12 warps per (K/V head, split of the keys, stream), one block per SM. The 48 rows of a group (6 tokens x 8
// heads, row = token*8 + head) stay in shared memory as F16, scaled by scale*log2(e); rows past the tokens are zero. At
// head size 512 Q takes 48 KiB, so K and V do not go through shared memory: each warp reads them from global memory
// straight into its mma fragments. The keys go through in tiles of 64, and two warp groups work one tile apart:
//   warps 0-3 (QK): warp (key group ka, dim half dh) computes S = K Q^T for 32 keys x 48 rows over 256 dims. K goes
//     through a ring of 8 chunks of 8 dims per lane in registers, refilled after the mma that read them (into the next
//     tile at the end of one), with the K lines two ring refills ahead prefetched into L2. The two dim halves swap the
//     partial S of the rows the other one owns (dh 0: rows 0-23, dh 1: rows 24-47) through shared memory; then each warp
//     does the online softmax of 32 keys x 24 rows as in the head size 256 kernel and writes P = exp2(S - m) as F16 into
//     shared memory (two buffers).
//   warps 4-11 (PV): O^T += V^T P^T for the tile before, 64 dims x 48 rows per warp in F32, with the same register ring
//     holding 4 V chunks of 8 keys per lane.
// V is read as its own tensor: in gemma-4 it is rms_norm(raw K) while K is rope(k_norm(raw K)), not a view of K.
// Barriers per tile: one __syncthreads and two 128-thread ones in the QK group (the S swap and the max exchange). At the
// end O goes out through shared memory over Q, half of the dims at a time.

namespace fattn_volta_verify512 {

constexpr int D       = 512;
constexpr int DH      = D/2;      // dims per QK warp
constexpr int G       = 8;        // Q heads per K/V head
constexpr int NT      = 6;        // n tiles of 8 rows, one per token
constexpr int NR      = NT*8;     // 48 rows
constexpr int MAX_TOK = NT;
constexpr int TK      = 64;       // keys per tile
constexpr int NWQK    = 4;
constexpr int NWPV    = 8;
constexpr int NW      = NWQK + NWPV;
constexpr int NTH     = NW*32;
constexpr int QST     = D + 8;    // Q row stride in halves: conflict-free fragment loads
constexpr int PST     = TK + 8;   // P and mask row stride in halves
constexpr int MST     = TK + 8;
constexpr int KR      = 8;        // K chunks of 8 dims in flight per QK lane
constexpr int VR      = 4;        // V chunks of 8 keys in flight per PV lane
static_assert((DH/8) % KR == 0 && (TK/8) % VR == 0, "chunk rings");

struct smem_t {
    half  Q[NR*QST];
    float Sx[2][2][3][8][32]; // [ka][dh of the writer][tile][acc][lane]: the partial S of the rows of the other dim half
    half  P[2][NR*PST];
    half  M[2][NT*MST];
    float redmax[2][NR];
    float redsum[2][NR];
    float alpha[2][NR];
    int   resc[2][2];   // per P buffer and row group of the QK phase: does any row of the group rescale O (a factor != 1)
    float m[NR];
};

constexpr int64_t MIN_KV_TOK_DEFAULT = 2048; // keys x tokens: faster than tile/MMA from 1024 keys at 2 to 6 tokens

constexpr int OST = DH + 4; // row stride in floats of half of O in shared memory at the end, over Q
static_assert(NR*OST*sizeof(float) <= offsetof(smem_t, Sx), "half of O does not fit over Q");

static __global__ void __launch_bounds__(NTH, 1) flash_attn_ext_volta_verify512(const fattn_volta_verify::params p) {
#ifdef VOLTA_MMA_AVAILABLE
    using fattn_volta_verify::mma_rc;
    using fattn_volta_verify::mma_cc;
    using fattn_volta_verify::ex2;
    using fattn_volta_verify::ld_row8;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    extern __shared__ __align__(16) unsigned char smem_volta_verify512[];
    smem_t & s = *reinterpret_cast<smem_t *>(smem_volta_verify512);

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int w    = tid >> 5;
    const int l4   = lane & 3;
    const int hi   = lane >> 4;
    const int qp   = (lane >> 2) & 3;
    const bool isQK = w < NWQK;

    const int n_tok  = p.n_tok;
    const int n_head = p.n_head;
    const int nsplit = p.nsplit;
    const int strm   = blockIdx.y;
    const int kvh    = blockIdx.x % p.n_kv_heads;
    const int split  = blockIdx.x / p.n_kv_heads;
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

    // QK warp (ka, dh): ka = key group of the tile (32 keys), dh = dim half of K Q^T and then row group of the softmax
    const int ka = w & 1;
    const int dh = (w >> 1) & 1;
    // this QK lane's key in the A fragment, 8 dims of it per chunk
    const int keyA = 32*ka + l4 + 4*(qp & 1) + 8*hi + 16*(qp >> 1);
    const char * Kl = p.k + strm*p.k_nb3 + kvh*p.k_nb2 + (int64_t) keyA*p.k_nb1 + 2*DH*dh;
    // PV warp wv: dims 64*wv..; a lane's 8 dims of V: vd..vd + 7 of key l4 (+ 4) of a chunk of 8 keys
    const int wv = w - NWQK;
    const int vd = 64*wv + 16*qp + 8*hi;
    const char * Vl = p.v + strm*p.v_nb3 + kvh*p.v_nb2 + (int64_t) l4*p.v_nb1 + 2*vd;

    // the first 8 K chunks (QK) or 4 V chunks (PV) of the first tile, issued before Q is converted so that their latency
    //   overlaps it. QK: ring[c] = chunk c (dims 8c..); PV: ring[2c + h] = keys 8c + 4h + l4
    uint4 ring[8];
    static_assert(KR == 8 && 2*VR == 8, "one ring for both groups");
    if (nt > 0) {
        const char *  rp   = isQK ? Kl + key0(0)*p.k_nb1 : Vl + key0(0)*p.v_nb1;
        const int64_t step = isQK ? 16 : 4*p.v_nb1;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            ring[c] = ld_row8(rp + c*step);
        }
    }

    // Q -> F16, scaled; the rows past the tokens are zero
    {
        constexpr int NQ = NR*(D/4)/NTH;
        static_assert(NR*(D/4) % NTH == 0, "Q load");
        const int c4 = tid % (D/4);
        float4 qv[NQ];
#pragma unroll
        for (int it = 0; it < NQ; ++it) {
            const int r = it*(NTH/(D/4)) + tid/(D/4);
            qv[it] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (r < nrows) {
                qv[it] = *(const float4 *)(Q + (r / G)*p.q_nb1 + (kvh*G + r % G)*p.q_nb2 + 16*c4);
            }
        }
#pragma unroll
        for (int it = 0; it < NQ; ++it) {
            const int r = it*(NTH/(D/4)) + tid/(D/4);
            const half2 h0 = __floats2half2_rn(qv[it].x*p.qscale, qv[it].y*p.qscale);
            const half2 h1 = __floats2half2_rn(qv[it].z*p.qscale, qv[it].w*p.qscale);
            *(uint2 *) &s.Q[r*QST + 4*c4] = make_uint2(*(const uint32_t *) &h0, *(const uint32_t *) &h1);
        }
    }
    // the mask of the first tile (48 threads: 6 tokens x 8 chunks of 8 keys)
    if (tid < NT*8 && nt > 0) {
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
    __syncthreads();

    float O[2][NT][8];

    // The two groups have their own loops (their register state is disjoint); both cross the same barriers nt + 1 times.
    if (isQK) {
        const half * Qd = s.Q + (l4 + 4*hi)*QST + DH*dh;
        float mrun[3][4], lrun[3][4];
#pragma unroll
        for (int t = 0; t < 3; ++t) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                mrun[t][j] = -INFINITY;
                lrun[t][j] = 0.0f;
            }
        }

        for (int j = 0; j <= nt; ++j) {
            if (j < nt) {
                const int b = j & 1;
                // the mask of the next tile: loaded now, stored after the QK phase
                uint4 mnext = make_uint4(0, 0, 0, 0);
                const bool has_next = j + 1 < nt;
                if (tid < NT*8 && has_next && (tid >> 3) < n_tok) {
                    mnext = *(const uint4 *)(mask + (tid >> 3)*p.m_nb1 + (key0(j + 1) + 8*(tid & 7))*2);
                }

                // S = K Q^T for 32 keys x 48 rows over this warp's 256 dims, in groups of KR chunks. The ring holds the
                //   next KR chunks; the line of the group 2 groups ahead is prefetched into L2. Past the last tile both
                //   read the last tile again (unused)
                const char * kp  = Kl + key0(j)*p.k_nb1;
                const char * kpn = Kl + key0(has_next ? j + 1 : j)*p.k_nb1;
                float S[NT][8];
#pragma unroll
                for (int t = 0; t < NT; ++t) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        S[t][i] = 0.0f;
                    }
                }
#pragma unroll 1
                for (int c0 = 0; c0 < DH/8; c0 += KR) {
                    const char * kq = c0 + KR < DH/8 ? kp + 16*(c0 + KR) : kpn + 16*(c0 + KR - DH/8);
                    {
                        const char * kf = c0 + 2*KR < DH/8 ? kp + 16*(c0 + 2*KR) : kpn + 16*(c0 + 2*KR - DH/8);
                        asm volatile("prefetch.global.L2 [%0];" :: "l"(kf));
                    }
#pragma unroll
                    for (int cc = 0; cc < KR; ++cc) {
                        uint4 qf[NT];
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            qf[t] = *(const uint4 *)(Qd + 8*t*QST + 8*(c0 + cc));
                        }
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            mma_rc(S[t], ring[cc].x, ring[cc].y, qf[t].x, qf[t].y);
                        }
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            mma_rc(S[t], ring[cc].z, ring[cc].w, qf[t].z, qf[t].w);
                        }
                        ring[cc] = ld_row8(kq + 16*cc);
                    }
                }

                // the partial S of the rows of the other dim half to it, and its partial S of this warp's rows back
                {
                    float * sx = &s.Sx[ka][dh][0][0][lane];
#pragma unroll
                    for (int t = 0; t < 3; ++t) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            sx[(8*t + i)*32] = dh ? S[t][i] : S[t + 3][i];
                        }
                    }
                }
                asm volatile("bar.sync 1, 128;" ::: "memory");
                float So[3][8];
                {
                    const float * sx = &s.Sx[ka][dh ^ 1][0][0][lane];
#pragma unroll
                    for (int t = 0; t < 3; ++t) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            So[t][i] = (dh ? S[t + 3][i] : S[t][i]) + sx[(8*t + i)*32];
                        }
                    }
                }
                // the mask in log2 units, at the keys and rows of this lane's accumulators
#pragma unroll
                for (int t = 0; t < 3; ++t) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int key = 32*ka + (lane & 1) + (i & 2) + 4*(qp & 1) + 8*hi + 16*(qp >> 1);
                        So[t][i] += LOG2E*__half2float(s.M[b][(3*dh + t)*MST + key]);
                    }
                }

                float mx[3][4];
#pragma unroll
                for (int t = 0; t < 3; ++t) {
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const int i = (jj & 1) + 2*(jj & 2); // 0, 1, 4, 5
                        float v = fmaxf(So[t][i], So[t][i | 2]);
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
                            s.redmax[ka][24*dh + 8*t + (i & 4) + (lane & 2) + (i & 1)] = mx[t][jj];
                        }
                    }
                }
                asm volatile("bar.sync 1, 128;" ::: "memory"); // the max exchange
                // P = exp2(S - m); the rescale factor of the row; per-lane row sums
                bool moved = false;
#pragma unroll
                for (int t = 0; t < 3; ++t) {
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const int i = (jj & 1) + 2*(jj & 2);
                        const int qrow = 24*dh + 8*t + (i & 4) + (lane & 2) + (i & 1);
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
                        const float p0 = ex2(So[t][i]     - ms);
                        const float p1 = ex2(So[t][i | 2] - ms);
                        s.P[b][qrow*PST + key]     = __float2half(p0);
                        s.P[b][qrow*PST + key + 2] = __float2half(p1);
                        lrun[t][jj] = lrun[t][jj]*al + (p0 + p1);
                    }
                }
                const bool any_moved = __any_sync(0xffffffff, moved);
                if (ka == 0 && lane == 0) {
                    s.resc[b][dh] = any_moved;
                }
                if (has_next && tid < NT*8) {
                    *(uint4 *) &s.M[b ^ 1][(tid >> 3)*MST + 8*(tid & 7)] = mnext;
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
                    const int qrow = 24*dh + 8*t + (i & 4) + (lane & 2) + (i & 1);
                    s.redsum[ka][qrow] = lsum[t][jj];
                    if (ka == 0) {
                        s.m[qrow] = mrun[t][jj];
                    }
                }
            }
        }
    } else {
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

        for (int j = 0; j <= nt; ++j) {
            if (j >= 1) {
                const int b = (j - 1) & 1;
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
                // O^T += V^T P^T for 64 dims x 48 rows over the 64 keys of the tile, in groups of VR chunks of 8 keys. The
                //   ring holds the next VR chunks; past the last tile it reads the last tile again (unused)
                const half * Prow = s.P[b] + (l4 + 4*hi)*PST;
                const char * vp  = Vl + key0(j - 1)*p.v_nb1;
                const char * vpn = Vl + key0(j < nt ? j : j - 1)*p.v_nb1;
#pragma unroll 1
                for (int c0 = 0; c0 < TK/8; c0 += VR) {
                    const char * vq = c0 + VR < TK/8 ? vp + 8*(c0 + VR)*p.v_nb1 : vpn + 8*(c0 + VR - TK/8)*p.v_nb1;
#pragma unroll
                    for (int cc = 0; cc < VR; ++cc) {
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            const uint4 pf = *(const uint4 *)(Prow + 8*t*PST + 8*(c0 + cc));
                            mma_cc(O[0][t], ring[2*cc].x,     ring[2*cc].y,     pf.x, pf.y);
                            mma_cc(O[1][t], ring[2*cc].z,     ring[2*cc].w,     pf.x, pf.y);
                            mma_cc(O[0][t], ring[2*cc + 1].x, ring[2*cc + 1].y, pf.z, pf.w);
                            mma_cc(O[1][t], ring[2*cc + 1].z, ring[2*cc + 1].w, pf.z, pf.w);
                        }
                        ring[2*cc]     = ld_row8(vq + (8*cc    )*p.v_nb1);
                        ring[2*cc + 1] = ld_row8(vq + (8*cc + 4)*p.v_nb1);
                    }
                }
            }
            __syncthreads();
        }
    }
    __syncthreads(); // the row sums and maxima are in shared memory; Q is not read after it

    if (nsplit > 1 && tid < nrows) {
        const int tok = tid / G, head = kvh*G + tid % G;
        const float mm = s.m[tid];
        p.meta[((otok0 + tok)*n_head + head)*nsplit + split] =
            make_float2(mm == -INFINITY ? -INFINITY : mm*LN2, s.redsum[0][tid] + s.redsum[1][tid]);
    }

    // O to global memory through shared memory over Q, half of the dims at a time, as rows in 16-byte stores (a loop
    //   and not one store per accumulator, which would make the code large)
    float * so = reinterpret_cast<float *>(smem_volta_verify512);
#pragma unroll 1
    for (int half_d = 0; half_d < 2; ++half_d) {
        if (!isQK && (wv >> 2) == half_d) {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int qrow = 8*t + (i & 4) + (lane & 2) + (i & 1);
                        const int dim  = 64*(wv & 3) + 16*qp + 8*hi + 4*u + (lane & 1) + (i & 2);
                        so[qrow*OST + dim] = O[u][t][i];
                    }
                }
            }
        }
        __syncthreads();
#pragma unroll 1
        for (int idx = tid; idx < nrows*(DH/4); idx += NTH) {
            const int r    = idx / (DH/4);
            const int c4   = idx % (DH/4);
            const int tok  = r / G;
            const int head = kvh*G + r % G;
            const int64_t row = (otok0 + tok)*n_head + head;
            const int col  = DH*half_d + 4*c4;
            float4 v = *(const float4 *)(so + r*OST + 4*c4);
            if (nsplit == 1) {
                const float sum = s.redsum[0][r] + s.redsum[1][r];
                v.x /= sum;
                v.y /= sum;
                v.z /= sum;
                v.w /= sum;
                *(float4 *)(p.dst + row*D + col) = v;
            } else {
                *(float4 *)(p.parts + (row*nsplit + split)*D + col) = v;
            }
        }
        __syncthreads();
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif // VOLTA_MMA_AVAILABLE
}

} // namespace fattn_volta_verify512

// FLASH_ATTN_EXT cases the kernel above takes: Volta, 2 to 6 tokens, head size 512, 8 Q heads per K/V head, F32 Q, F16
// K/V (V may be a view of K or not), an F16 mask broadcast over the heads with one stream per Q stream (KV ranges allowed),
// no sinks/softcap/ALiBi/kv_rows/chunk lists/relative positions/LSE/sparse n_kv_max, the KV length a multiple of
// FATTN_KQ_STRIDE, 16-byte aligned rows, and at least GGML_CUDA_FATTN_VOLTA_VERIFY512 keys x tokens (0 = off).
static bool ggml_cuda_fattn_volta_verify512_applies(const int cc, const ggml_tensor * dst) {
    static const int64_t min_kv_tok = [] {
        const char * env = getenv("GGML_CUDA_FATTN_VOLTA_VERIFY512");
        return env != nullptr ? (int64_t) atoll(env) : fattn_volta_verify512::MIN_KV_TOK_DEFAULT;
    }();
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
    using namespace fattn_volta_verify512;
    if (Q->ne[0] != D || K->ne[0] != D || V->ne[0] != D || Q->ne[1] < 2 || Q->ne[1] > MAX_TOK) {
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

static void ggml_cuda_flash_attn_ext_volta_verify512(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using namespace fattn_volta_verify512;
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
    //   each (the last block fewer)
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

    fattn_volta_verify::params p;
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

    CUDA_SET_SHARED_MEMORY_LIMIT(flash_attn_ext_volta_verify512, sizeof(smem_t));
    const dim3 grid(nsplit*nkvh, n_strm, 1);
    flash_attn_ext_volta_verify512<<<grid, NTH, sizeof(smem_t), stream>>>(p);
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
