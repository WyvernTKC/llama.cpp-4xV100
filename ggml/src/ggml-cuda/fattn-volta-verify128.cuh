#pragma once

#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-volta-verify.cuh"

// Flash attention for the verify of drafted tokens on Volta tensor cores at head size 128 and 8 Q heads per K/V head
// (Muse-Glimmer at one K/V head per device): 2 to 4 tokens (RT = 2) or 5 to 8 (RT = 4) deep in an F16 cache. F32 Q, F16
// K/V, an F16 mask broadcast over the heads (KV ranges allowed), F32 dst, no sinks/softcap/ALiBi.
//
// The structure of fattn-volta-verify.cuh (see there for its origin): one block of 8 warps per (K/V head, split of the
// keys, stream), one block per SM, keys in tiles of 64, and two warp groups that work one tile apart:
//   warps 0-3 (QK): S = K Q^T for 32 keys x 8*RT rows per warp from Q and K in shared memory, the online softmax in F32,
//     P = exp2(S - m) as F16 into shared memory (two buffers), the rescale factor of each row. They load all of K, one
//     tile ahead in registers.
//   warps 4-7 (PV): O^T += V^T P^T for the tile before, 32 dims per warp, V from global memory straight into the A
//     fragments one tile ahead in registers.
// Different from there: the QK group loads all of K (half the dims need half the registers, so no second loader and no
// barrier between the groups for it), and the tiles in the hole of the KV ranges are skipped, with the splits over the tiles
// that are left (a sliding-window layer reads the window of its ring).

namespace fattn_volta_verify128 {

using fattn_volta_verify::params;

constexpr int D   = 128;
constexpr int G   = 8;       // Q heads per K/V head
constexpr int TK  = 64;      // keys per tile
constexpr int NTH = 8*32;
constexpr int QST = D  + 8;  // Q and K row stride in halves: conflict-free fragment loads
constexpr int KST = D  + 8;
constexpr int PST = TK + 8;  // P and mask row stride in halves
constexpr int MST = TK + 8;
constexpr int OST = D  + 8;  // row stride in floats of O in shared memory at the end, over Q and K

constexpr int MAX_TOK = 8;

constexpr int64_t MIN_KV_TOK_DEFAULT = 1;       // keys x tokens
constexpr int64_t MIN_KV_TOK_2       = 2*8192;  // the same for 2 tokens

template <int RT> // n tiles of 8 rows per QK warp
struct smem_t {
    static constexpr int NR = 2*RT*8; // rows = tokens x G

    half  Q[NR*QST];
    half  K[TK*KST];
    half  P[2][NR*PST];
    half  M[2][(NR/G)*MST];
    float redmax[2][NR];
    float redsum[2][NR];
    float alpha[2][NR];
    int   resc[2][2];   // per P buffer and row group of the QK phase: does any row of the group rescale O (a factor != 1)
    float m[NR];
};

template <int RT>
static __global__ void __launch_bounds__(NTH, 1) flash_attn_ext_volta_verify128(const params p) {
#ifdef VOLTA_MMA_AVAILABLE
    using fattn_volta_verify::mma_rc;
    using fattn_volta_verify::mma_cc;
    using fattn_volta_verify::ex2;
    using fattn_volta_verify::ld_row8;

    constexpr int   NT    = 2*RT;
    constexpr int   NR    = smem_t<RT>::NR;
    constexpr int   NTOK  = NR/G;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    static_assert(NR*OST*sizeof(float) <= offsetof(smem_t<RT>, P), "O does not fit over Q and K");

    extern __shared__ __align__(16) unsigned char smem_volta_verify128[];
    smem_t<RT> & s = *reinterpret_cast<smem_t<RT> *>(smem_volta_verify128);

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int w    = tid >> 5;
    const int l4   = lane & 3;
    const int hi   = lane >> 4;
    const int qp   = (lane >> 2) & 3;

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

    // the splits divide the tiles that some row sees: up to the largest end of their KV ranges, without the overlap of
    //   their holes
    int kv_end = p.n_kv, hole_lo = 0, hole_hi = 0;
    if (p.ranges != nullptr) {
        ggml_cuda_fattn_tile_range(p.ranges, strm, 0, n_tok, p.ranges_ne1, p.n_kv, kv_end, hole_lo, hole_hi);
    }
    const int tend   = (kv_end + TK - 1)/TK;
    const int thole  = min((hole_lo + TK - 1)/TK, tend);
    const int nhole  = max(min(hole_hi/TK, tend) - thole, 0);
    const int ntiles = tend - nhole;
    const int it0 = (int)(((int64_t) split     *ntiles)/nsplit);
    const int it1 = (int)(((int64_t)(split + 1)*ntiles)/nsplit);
    const int nt  = it1 - it0;
    // the first key of the split's tile k (0 <= k < nt)
    auto key0 = [&](const int k) -> int64_t {
        const int t = it0 + k;
        return (int64_t)(t < thole ? t : t + nhole)*TK;
    };
    const int nrows = n_tok*G;

    // Q -> F16, scaled; the rows past the tokens are zero
#pragma unroll 1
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
    // the mask of the first tile (a thread per token and 8 keys)
    if (tid < NTOK*(TK/8) && nt > 0) {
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

    // The two groups have their own loops (their register state is disjoint); both cross the same barriers nt + 2 times.
    if (w < 4) {
        const int ka   = (w >> 1) & 1; // key group (32 keys)
        const int rg   = w & 1;        // row group (8*RT rows)
        const int keyA = 32*ka + l4 + 4*(qp & 1) + 8*hi + 16*(qp >> 1); // this thread's key in the A fragment
        // the K rows of a tile that this thread loads: 8 dims of row krow + 8*rr
        const int krow = 2*w + hi;
        const int kcol = 8*(lane & 15);
        const char * Kbase = p.k + strm*p.k_nb3 + kvh*p.k_nb2 + krow*p.k_nb1 + 2*kcol;

        uint4 kreg[TK/8];
        float mrun[RT][4], lrun[RT][4];
#pragma unroll
        for (int t = 0; t < RT; ++t) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                mrun[t][j] = -INFINITY;
                lrun[t][j] = 0.0f;
            }
        }
        if (nt > 0) {
            const char * kp = Kbase + key0(0)*p.k_nb1;
#pragma unroll
            for (int rr = 0; rr < TK/8; ++rr, kp += 8*p.k_nb1) {
                kreg[rr] = ld_row8(kp);
            }
#pragma unroll
            for (int rr = 0; rr < TK/8; ++rr) {
                *(uint4 *) &s.K[(8*rr + krow)*KST + kcol] = kreg[rr];
            }
            if (nt > 1) {
                kp = Kbase + key0(1)*p.k_nb1;
#pragma unroll
                for (int rr = 0; rr < TK/8; ++rr, kp += 8*p.k_nb1) {
                    kreg[rr] = ld_row8(kp);
                }
            }
        }
        __syncthreads();

        for (int j = 0; j <= nt; ++j) {
            if (j < nt) {
                const int  b        = j & 1;
                const bool has_next = j + 1 < nt;
                // the mask of the next tile: loaded now, stored after the QK phase
                uint4 mnext = make_uint4(0, 0, 0, 0);
                if (tid < NTOK*(TK/8) && has_next && (tid >> 3) < n_tok) {
                    mnext = *(const uint4 *)(mask + (tid >> 3)*p.m_nb1 + (key0(j + 1) + 8*(tid & 7))*2);
                }

                // S = K Q^T for 32 keys x 8*RT rows, two accumulator sets over the dims
                float S[2][RT][8];
#pragma unroll
                for (int a = 0; a < 2; ++a) {
#pragma unroll
                    for (int t = 0; t < RT; ++t) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            S[a][t][i] = 0.0f;
                        }
                    }
                }
                {
                    const half * Krow = s.K + keyA*KST;
                    const half * Qrow = s.Q + (8*RT*rg + l4 + 4*hi)*QST;
#pragma unroll
                    for (int c = 0; c < D/8; ++c) {
                        const uint4 kf = *(const uint4 *)(Krow + 8*c);
                        uint4 qf[RT];
#pragma unroll
                        for (int t = 0; t < RT; ++t) {
                            qf[t] = *(const uint4 *)(Qrow + 8*t*QST + 8*c);
                        }
#pragma unroll
                        for (int t = 0; t < RT; ++t) {
                            mma_rc(S[0][t], kf.x, kf.y, qf[t].x, qf[t].y);
                        }
#pragma unroll
                        for (int t = 0; t < RT; ++t) {
                            mma_rc(S[1][t], kf.z, kf.w, qf[t].z, qf[t].w);
                        }
                    }
                }

                // the mask in log2 units, at the keys and rows of this lane's accumulators
                float mx[RT][4];
#pragma unroll
                for (int t = 0; t < RT; ++t) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int qrow = 8*RT*rg + 8*t + (i & 4) + (lane & 2) + (i & 1);
                        const int key  = 32*ka + (lane & 1) + (i & 2) + 4*(qp & 1) + 8*hi + 16*(qp >> 1);
                        S[0][t][i] += S[1][t][i];
                        S[0][t][i] += LOG2E*__half2float(s.M[b][(qrow / G)*MST + key]);
                    }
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
                    for (int t = 0; t < RT; ++t) {
#pragma unroll
                        for (int jj = 0; jj < 4; ++jj) {
                            const int i = (jj & 1) + 2*(jj & 2);
                            s.redmax[ka][8*RT*rg + 8*t + (i & 4) + (lane & 2) + (i & 1)] = mx[t][jj];
                        }
                    }
                }
                asm volatile("bar.sync 1, 128;" ::: "memory"); // the max exchange; every QK warp is done reading the K tile
                // P = exp2(S - m); the rescale factor of the row; per-lane row sums
                bool moved = false;
#pragma unroll
                for (int t = 0; t < RT; ++t) {
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const int i = (jj & 1) + 2*(jj & 2);
                        const int qrow = 8*RT*rg + 8*t + (i & 4) + (lane & 2) + (i & 1);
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
                    for (int rr = 0; rr < TK/8; ++rr) {
                        *(uint4 *) &s.K[(8*rr + krow)*KST + kcol] = kreg[rr];
                    }
                    if (tid < NTOK*(TK/8)) {
                        *(uint4 *) &s.M[b ^ 1][(tid >> 3)*MST + 8*(tid & 7)] = mnext;
                    }
                    if (j + 2 < nt) {
                        const char * kp = Kbase + key0(j + 2)*p.k_nb1;
#pragma unroll
                        for (int rr = 0; rr < TK/8; ++rr, kp += 8*p.k_nb1) {
                            kreg[rr] = ld_row8(kp);
                        }
                    }
                }
            }
            __syncthreads();
        }

        // row sums: per-lane partials -> lanes -> the two key groups
#pragma unroll
        for (int t = 0; t < RT; ++t) {
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                float v = lrun[t][jj];
                v += __shfl_xor_sync(0xffffffff, v,  1);
                v += __shfl_xor_sync(0xffffffff, v,  4);
                v += __shfl_xor_sync(0xffffffff, v,  8);
                v += __shfl_xor_sync(0xffffffff, v, 16);
                if ((lane & 0x1D) == 0) {
                    const int i = (jj & 1) + 2*(jj & 2);
                    const int qrow = 8*RT*rg + 8*t + (i & 4) + (lane & 2) + (i & 1);
                    s.redsum[ka][qrow] = v;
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
        // a lane's 4 dims of the V rows l4 + 4*q
        const int vd = 32*(w & 3) + 8*qp + 4*hi;
        const char * Vbase = p.v + strm*p.v_nb3 + kvh*p.v_nb2 + (int64_t) l4*p.v_nb1 + 2*vd;

        float O[NT][8];
        uint2 vreg[TK/4];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                O[t][i] = 0.0f;
            }
        }
        if (nt > 0) {
            const char * vp = Vbase + key0(0)*p.v_nb1;
#pragma unroll
            for (int q = 0; q < TK/4; ++q, vp += 4*p.v_nb1) {
                vreg[q] = __ldg((const uint2 *) vp);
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
                            O[t][4*h + 0] *= al.x;
                            O[t][4*h + 1] *= al.y;
                            O[t][4*h + 2] *= al.x;
                            O[t][4*h + 3] *= al.y;
                        }
                    }
                }
                // O^T += V^T P^T for 32 dims x NR rows over the 64 keys of the tile; V of the next tile is loaded as this
                //   one is used
                const bool has_next = j < nt;
                const char * vp = Vbase + (has_next ? key0(j) : 0)*p.v_nb1;
#pragma unroll
                for (int c = 0; c < TK/8; ++c) {
                    const uint2 v0 = vreg[2*c], v1 = vreg[2*c + 1];
                    if (has_next) {
                        vreg[2*c]     = __ldg((const uint2 *) vp);
                        vreg[2*c + 1] = __ldg((const uint2 *)(vp + 4*p.v_nb1));
                    }
                    vp += 8*p.v_nb1;
                    uint4 pf[NT];
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        pf[t] = *(const uint4 *)(Prow + 8*t*PST + 8*c);
                    }
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        mma_cc(O[t], v0.x, v0.y, pf[t].x, pf[t].y);
                    }
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        mma_cc(O[t], v1.x, v1.y, pf[t].z, pf[t].w);
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads(); // pairs with the row-sum barrier of the QK group; Q and K are not read after it

        // O into shared memory over Q and K
        float * so = reinterpret_cast<float *>(smem_volta_verify128);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int qrow = 8*t + (i & 4) + (lane & 2) + (i & 1);
                const int dim  = vd + (lane & 1) + (i & 2);
                so[qrow*OST + dim] = O[t][i];
            }
        }
    }
    __syncthreads();

    // the rows of the tokens to global memory, 16 bytes a thread, in a loop: see fattn-volta-verify.cuh
    const float * so = reinterpret_cast<const float *>(smem_volta_verify128);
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

} // namespace fattn_volta_verify128

// 2 to 8 tokens, 8 Q heads per K/V head, at least GGML_CUDA_FATTN_VOLTA_VERIFY128 keys x tokens (0 = off) and 8k keys at 2
// tokens, see ggml_cuda_fattn_volta_verify_shape_ok.
// V100 at 150 W, 1 K/V head, F16, us per call with the combine against the kernels it replaces (tile at 2 tokens, MMA
// above): 4 tokens 16.9 -> 13.1 at 2k keys, 26.1 -> 18.1 at 8k, 56.3 -> 45.2 at 32k, 133.0 -> 129.7 at 128k; 3 tokens the
// same; 8 tokens 25.2 -> 18.3 at 2k, 55.6 -> 28.1 at 8k, 104.8 -> 65.5 at 32k; 2 tokens 13.0 -> 13.1 at 4k, 18.8 -> 15.4
// at 8k. A window of 2048 cells costs the same in a cache of any size: 4 tokens 25.7 -> 13.0 in 8k cells, 41.7 -> 13.2 in
// 32k.
static bool ggml_cuda_fattn_volta_verify128_applies(const int cc, const ggml_tensor * dst) {
    using namespace fattn_volta_verify128;
    static const int64_t min_kv_tok = [] {
        const char * env = getenv("GGML_CUDA_FATTN_VOLTA_VERIFY128");
        return env != nullptr ? (int64_t) atoll(env) : MIN_KV_TOK_DEFAULT;
    }();
    const int64_t min_kv = dst->src[0]->ne[1] == 2 && min_kv_tok > 0 ? std::max(min_kv_tok, MIN_KV_TOK_2) : min_kv_tok;
    return ggml_cuda_fattn_volta_verify_shape_ok(cc, dst, D, G, MAX_TOK, min_kv);
}

template <int RT>
static void ggml_cuda_flash_attn_ext_volta_verify128_launch(const fattn_volta_verify::params & p, const dim3 grid, cudaStream_t stream) {
    using namespace fattn_volta_verify128;
    CUDA_SET_SHARED_MEMORY_LIMIT(flash_attn_ext_volta_verify128<RT>, sizeof(smem_t<RT>));
    flash_attn_ext_volta_verify128<RT><<<grid, NTH, sizeof(smem_t<RT>), stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_flash_attn_ext_volta_verify128(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using namespace fattn_volta_verify128;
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
    //   each (the last block fewer). The bound on the cells that a row sees sizes the split only, as in launch_fattn
    int64_t n_kv_split = n_kv;
    const int32_t n_visible_max = ranges != nullptr ? ggml_get_op_params_i32(dst, 5) : 0;
    if (n_visible_max > 0) {
        n_kv_split = std::min<int64_t>(n_kv, GGML_PAD(int64_t(n_visible_max) + n_tok, FATTN_KQ_STRIDE) + FATTN_KQ_STRIDE);
    }
    const int nsm     = ggml_cuda_info().devices[ctx.device].nsm;
    const int ntiles  = n_kv_split / TK;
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

    const dim3 grid(nsplit*nkvh, n_strm, 1);
    if (n_tok <= 4) {
        ggml_cuda_flash_attn_ext_volta_verify128_launch<2>(p, grid, stream);
    } else {
        ggml_cuda_flash_attn_ext_volta_verify128_launch<4>(p, grid, stream);
    }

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
