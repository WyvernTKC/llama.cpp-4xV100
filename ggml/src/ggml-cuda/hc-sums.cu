#include "hc-sums.cuh"

#include "allreduce-p2p.cuh"
#include "common-reduce.cuh"
#include "spin.cuh"
#include "unary.cuh"

GGML_CUDA_SPIN_SETTER(hc_sums)

// The launch between two blocks of an identity-comb hyper-connection model (hy_v4_flash), one token, with one exchange
//   between its blocks where rms_norm_mul_mat_f32 has three (the sum of squares of the block output, the mixes, the sum of
//   squares of the next input):
//     x' = x*xw, scale = rsqrt(mean(x*x) + x_eps)                      the norm of the block output and its weight
//     s_i = r_i + scale*p_i*x'                                         the streams, p_i from the mixes of the block before
//     m = (w . s)*rsqrt(mean(s*s) + eps)                               the mixes, over all streams as one row
//     h = c*sum_i a_i*s_i, a_i from m                                  the mix that the next block takes
//     o = h*rsqrt(mean(h*h) + eps)*nw                                  its norm and weight
//   All of these are known from sums over the columns that do not depend on scale, p or a: w . r and w . (p*x') per row of
//   w (p_i is known at the start), the products of r_0..r_3 and x' with each other, and x*x. A block takes 64 columns of
//   every stream, sends its 32 partial sums to all blocks and has the values of its columns in shared memory when the
//   totals are there. The sums are formed in another order than in the launch with three exchanges, so the results are not
//   bitwise those.
namespace hc_sums {

constexpr int THREADS    = 256;
constexpr int COLS       = 64;
constexpr int WARPS      = THREADS/WARP_SIZE;
constexpr int ROWS       = 2*DSV4_HC;         // of w
constexpr int DOTS       = 2*ROWS;            // w . r, then w . (p*x')
constexpr int PAIRS      = 16;                // see pair_a
constexpr int SLOTS      = 16;                // per block: sum l of the DOTS and sum l of the PAIRS
constexpr int BLOCKS_MAX = 64;
constexpr int BLOCKS_PER_THREAD = BLOCKS_MAX/16;
static_assert(WARPS == 2*DSV4_HC && COLS == 2*WARP_SIZE, "a warp takes half of the columns of a stream");
static_assert(DOTS == SLOTS && PAIRS == SLOTS && THREADS == 16*SLOTS, "16 threads per slot");

// The slots lie in the ring lines of block_flags: a sum counts only with the tag of this launch next to it, and with the
//   top bit set no tag is one of mul_mat_vec_q8_0_ring's. The count of the launches is behind the ones of the ring.
constexpr int EPOCH = GGML_CUDA_MMVQ_RING_LINES - 1;
constexpr int LINES = (GGML_CUDA_MMVQ_RING_LINES + 31)/32*32; // the slots of a block are 256 bytes, whole lines of their own
static_assert(GGML_CUDA_MMVQ_RING_LINES - GGML_CUDA_MMVQ_RING_EPOCH > GGML_CUDA_MMVQ_RING_BLOCKS, "a free count");
static_assert(LINES + BLOCKS_MAX*SLOTS*4 <= GGML_CUDA_BLOCK_FLAGS, "room for the slots");

struct params {
    const float * w;        // [ncols, ROWS]
    int64_t       stride_w;
    float       * mixes;    // [ROWS]
    float         eps;
    unsigned int * flags;
    rms_norm_mm_hc_post hp;
    rms_norm_mm_hc_pre  hq;
};

// the pairs of columns vectors whose products are summed: r_i*r_i, r_0*r_1, r_0*r_2, r_0*r_3, r_1*r_2, r_1*r_3, r_2*r_3,
//   r_i*x', x'*x' (vector 4), x*x (vector 5)
enum pair_index { RR = 0, R01 = 4, R02 = 5, R03 = 6, R12 = 7, R13 = 8, R23 = 9, RX = 10, XX = 14, X0X0 = 15 };

static __device__ __forceinline__ int pair_a(const int p) { return (int) (0x5432102110003210ull >> (4*p)) & 15; }
static __device__ __forceinline__ int pair_b(const int p) { return (int) (0x5444443323213210ull >> (4*p)) & 15; }

// the sums over a warp of n values per lane (a power of two): lane l gets that of value l/(WARP_SIZE/n)
template <int n, int offset = WARP_SIZE/2>
static __device__ __forceinline__ float warp_sums(float * v, const int lane) {
    if constexpr (n > 1) {
        const bool hi = (lane & offset) != 0;
#pragma unroll
        for (int i = 0; i < n/2; ++i) {
            const float keep = hi ? v[i + n/2] : v[i];
            const float send = hi ? v[i] : v[i + n/2];
            v[i] = keep + __shfl_xor_sync(0xffffffff, send, offset, WARP_SIZE);
        }
        return warp_sums<n/2, offset/2>(v, lane);
    } else {
        float s = v[0];
#pragma unroll
        for (int o = offset; o > 0; o /= 2) {
            s += __shfl_xor_sync(0xffffffff, s, o, WARP_SIZE);
        }
        return s;
    }
}

static __device__ __forceinline__ void slot_st(uint4 * p, const float x, const float y, const unsigned int tag) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::
        "l"(p), "r"(__float_as_uint(x)), "r"(tag), "r"(__float_as_uint(y)), "r"(tag) : "memory");
}

static __device__ __forceinline__ uint4 slot_ld(const uint4 * p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" :
        "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

// ar: x comes from the lines of an all-reduce
template <bool ar>
static __global__ void __launch_bounds__(THREADS) hc_post_pre_sums_f32(const params a) {
    const rms_norm_mm_hc_post & hp = a.hp;
    const rms_norm_mm_hc_pre  & hq = a.hq;
    const int tid    = threadIdx.x;
    const int warp   = tid / WARP_SIZE;
    const int lane   = tid % WARP_SIZE;
    const int stream = warp / 2;
    const int j      = tid % COLS;
    const int c      = blockIdx.x*COLS + j;
    const int n_embd = hp.n_embd;
    const int nb     = gridDim.x;
    const bool norm  = hp.xw != nullptr;

    __shared__ float v_s[6][COLS];          // r_0..r_3, x', x
    __shared__ float xw_s[COLS];
    __shared__ float nw_s[COLS];
    __shared__ float p_s[DSV4_HC];
    __shared__ float dot_s[WARPS][DOTS];
    __shared__ float pair_s[2][PAIRS];
    __shared__ float tot_s[2*SLOTS];
    __shared__ float a_s[DSV4_HC];
    __shared__ float nrm_s;

    const unsigned int tag = (*(volatile unsigned int *) (a.flags + EPOCH) + 1) | 0x80000000u;
    uint4 * slots = (uint4 *) (a.flags + LINES);

    // everything that is loaded goes out before the wait for the lines
    float wv[ROWS];
    const float * wp = a.w + (int64_t) stream*n_embd + c;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        wv[r] = wp[r*a.stride_w];
    }
    const float rv = hp.residual[c + stream*hp.sr1];
    float x0 = 0.0f;
    if (stream == 0) {
        if constexpr (ar) {
            const int64_t col   = c;
            const bool    valid = true;
            ggml_cuda_ar_fold_sum<1>(hp.ar, &col, &valid, &x0, GGML_CUDA_SPIN_SITE_HC_POST_AR);
            if (hp.ar_t != nullptr) {
                hp.ar_t[c] = x0;
            }
        } else {
            x0 = hp.x[c];
        }
        v_s[5][j] = x0;
    } else if (stream == 1) {
        xw_s[j] = norm ? hp.xw[c] : 1.0f;
    } else if (stream == 2) {
        nw_s[j] = hq.nw[c];
    } else if (j < DSV4_HC) {
        // mul_add_sigmoid_scale_f32, then scale_f32
        const float v = ggml_cuda_op_sigmoid_single(__fadd_rn(__fmul_rn(hp.f_x[j], hp.f_m[j % hp.f_ne_m]), hp.f_a[j % hp.f_ne_a]));
        const float p = hp.f_ps * v + hp.f_pb;
        p_s[j] = hp.f_ps2 * p + hp.f_pb2;
    }
    v_s[stream][j] = rv;
    __syncthreads();
    if (tid < COLS) {
        v_s[4][tid] = v_s[5][tid] * xw_s[tid];
    }
    __syncthreads();

    {
        const float px = p_s[stream]*v_s[4][j];
        float d[DOTS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            d[r]        = wv[r]*rv;
            d[ROWS + r] = wv[r]*px;
        }
        const float ds = warp_sums<DOTS>(d, lane);
        if (lane % (WARP_SIZE/DOTS) == 0) {
            dot_s[warp][lane/(WARP_SIZE/DOTS)] = ds;
        }
        constexpr int n_pair = PAIRS/DSV4_HC;
        float g[n_pair];
#pragma unroll
        for (int i = 0; i < n_pair; ++i) {
            const int p = stream*n_pair + i;
            g[i] = v_s[pair_a(p)][j]*v_s[pair_b(p)][j];
        }
        const float gs = warp_sums<n_pair>(g, lane);
        if (lane % (WARP_SIZE/n_pair) == 0) {
            pair_s[warp % 2][stream*n_pair + lane/(WARP_SIZE/n_pair)] = gs;
        }
    }
    __syncthreads();
    if (tid < SLOTS) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < WARPS; ++k) {
            s += dot_s[k][tid];
        }
        slot_st(slots + blockIdx.x*SLOTS + tid, s, pair_s[0][tid] + pair_s[1][tid], tag);
    }

    // the totals: 16 threads per slot, each with every 16th block, then a fixed tree
    {
        const int slot = tid / 16;
        const int sub  = tid % 16;
        uint4 q[BLOCKS_PER_THREAD];
#pragma unroll
        for (int i = 0; i < BLOCKS_PER_THREAD; ++i) {
            const int b = sub + 16*i;
            q[i] = b < nb ? slot_ld(slots + b*SLOTS + slot) : make_uint4(0, tag, 0, tag);
        }
        if (!ggml_cuda_spin_until([&]() {
                bool done = true;
#pragma unroll
                for (int i = 0; i < BLOCKS_PER_THREAD; ++i) {
                    if (q[i].y != tag || q[i].w != tag) {
                        q[i] = slot_ld(slots + (sub + 16*i)*SLOTS + slot);
                        done = false;
                    }
                }
                return done;
            })) {
            ggml_cuda_spin_trap(GGML_CUDA_SPIN_SITE_ROW_SPLIT, -1, GGML_CUDA_SPIN_PEER_BLOCKS);
        }
        float sx = 0.0f;
        float sy = 0.0f;
#pragma unroll
        for (int i = 0; i < BLOCKS_PER_THREAD; ++i) {
            sx += __uint_as_float(q[i].x);
            sy += __uint_as_float(q[i].z);
        }
#pragma unroll
        for (int o = 8; o > 0; o /= 2) {
            sx += __shfl_xor_sync(0xffffffff, sx, o, WARP_SIZE);
            sy += __shfl_xor_sync(0xffffffff, sy, o, WARP_SIZE);
        }
        if (sub == 0) {
            tot_s[slot]         = sx;
            tot_s[SLOTS + slot] = sy;
        }
    }
    __syncthreads();
    if (blockIdx.x == 0) {
        // the sums of every block are here, so each has read the count and polled its lines
        if (tid == 0) {
            a.flags[EPOCH] = tag & 0x7fffffffu;
        }
        if constexpr (ar) {
            ggml_cuda_ar_fold_done(hp.ar, n_embd, tid);
        }
    }

    const float * pr    = tot_s + SLOTS;
    const float   scale = norm ? rsqrtf(pr[X0X0]/n_embd + hp.x_eps) : 1.0f;
    const float   xin   = scale * v_s[5][j] * xw_s[j];
    hp.dst[c + stream*hp.sd1] = dsv4_hc_post_identity(xin, p_s[stream], rv);

    if (warp == 0) {
        float sp[DSV4_HC];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < DSV4_HC; ++i) {
            sp[i] = scale*p_s[i];
            ss += pr[RR + i] + 2.0f*sp[i]*pr[RX + i] + sp[i]*sp[i]*pr[XX];
        }
        const float nf = rsqrtf(fmaxf(ss, 0.0f)/(DSV4_HC*n_embd) + a.eps);
        if (lane < ROWS) {
            const float m = (tot_s[lane] + scale*tot_s[ROWS + lane])*nf;
            if (blockIdx.x == 0) {
                a.mixes[lane] = m;
            }
            const int i = lane - hq.off;
            if (i >= 0 && i < DSV4_HC) {
                const float sv = ggml_cuda_op_sigmoid_single(__fadd_rn(__fmul_rn(m, hq.m[i % hq.ne_m]), hq.a[i % hq.ne_a]));
                a_s[i] = hq.ws * sv + hq.wb;
            }
        }
        ggml_cuda_syncwarp();
        float b  = 0.0f;
        float rx = 0.0f;
        float hh = 0.0f;
#pragma unroll
        for (int i = 0; i < DSV4_HC; ++i) {
            b  += a_s[i]*sp[i];
            rx += a_s[i]*pr[RX + i];
            hh += a_s[i]*a_s[i]*pr[RR + i];
        }
        const float cross = a_s[0]*(a_s[1]*pr[R01] + a_s[2]*pr[R02] + a_s[3]*pr[R03]) +
            a_s[1]*(a_s[2]*pr[R12] + a_s[3]*pr[R13]) + a_s[2]*a_s[3]*pr[R23];
        hh += 2.0f*cross + 2.0f*b*rx + b*b*pr[XX];
        if (lane == 0) {
            nrm_s = rsqrtf(fmaxf(hq.scale*hq.scale*hh, 0.0f)/n_embd + hq.eps);
        }
    }
    __syncthreads();

    if (tid < COLS) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < DSV4_HC; ++i) {
            sum += dsv4_hc_post_identity(xin, p_s[i], v_s[i][j]) * a_s[i];
        }
        const float h = hq.scale * sum;
        if (hq.pre != nullptr) {
            hq.pre[c] = h;
        }
        const float o = nrm_s * h * nw_s[j];
        hq.dst[c] = o;
        if (hq.q8 != nullptr) {
            quantize_q8_1_lane(o, hq.q8 + c/QK8_1, lane);
        }
    }
}

// The same with an engram (engram_f32) between the combine and the norm of the mixes, which adds to the streams s_i
//     t_i = s_i + y*(g_i*v + u_i), v = value*gamma, u_i = v*off_i, y = any(valid)*rsqrt(mean(value*value) + eps)
//   with the gate g_i from the dot product of s_i and key_i, and t in the place of s in all that follows. t_i is made of r_i, x', v
//   and u_i with factors that follow from the sums too: w with each of the four, all pairs of the ten vectors, the norms of
//   the keys and the value and the two parts of the dot products, 128 sums per block.
constexpr int E_BLOCKS_MAX = 48;
constexpr int E_SLOTS      = 64;             // per block: sums 2*l and 2*l + 1
constexpr int E_W          = 4*ROWS;         // per warp: w . r, w . (p*x'), w . u, w . v
constexpr int E_WV         = 3*ROWS;         // the sums: w . r, w . (p*x') and w . u over all streams, then w . v per stream
constexpr int E_PAIR       = E_WV + DSV4_HC*ROWS; // then E_PAIRS per stream
constexpr int E_PAIRS      = 18;
constexpr int E_THREADS_PER_SLOT  = THREADS/E_SLOTS;
constexpr int E_BLOCKS_PER_THREAD = E_BLOCKS_MAX/E_THREADS_PER_SLOT;
static_assert(E_PAIR + DSV4_HC*E_PAIRS == 2*E_SLOTS, "two sums per slot");
static_assert(LINES + E_BLOCKS_MAX*E_SLOTS*4 <= GGML_CUDA_BLOCK_FLAGS, "room for the slots");

// the sums of stream i: i1 and i2 the next one and the one after it. The products of a pair i, i2 are there for i < 2 only, the slots of
//   the others hold E_XX.. and E_VV..
enum engram_pair_index { E_RR = 0, E_RR1, E_RR2, E_RX, E_RV, E_RU, E_XU = E_RU + DSV4_HC, E_VU, E_UU, E_UU1, E_UU2, E_KK, E_KR, E_KX, E_VAL };
constexpr int E_XX   = 2*E_PAIRS + E_RR2;
constexpr int E_XV   = 3*E_PAIRS + E_RR2;
constexpr int E_VV   = 2*E_PAIRS + E_UU2;
constexpr int E_X0X0 = 3*E_PAIRS + E_UU2;
constexpr int E_VAL2 = 2*E_PAIRS + E_VAL;
static_assert(E_VAL + 1 == E_PAIRS, "the pairs");

template <bool ar>
static __global__ void __launch_bounds__(THREADS) hc_post_engram_pre_sums_f32(const params a, const engram_params e) {
    const rms_norm_mm_hc_post & hp = a.hp;
    const rms_norm_mm_hc_pre  & hq = a.hq;
    const int tid    = threadIdx.x;
    const int warp   = tid / WARP_SIZE;
    const int lane   = tid % WARP_SIZE;
    const int stream = warp / 2;
    const int j      = tid % COLS;
    const int c      = blockIdx.x*COLS + j;
    const int n_embd = hp.n_embd;
    const int nb     = gridDim.x;
    const bool norm  = hp.xw != nullptr;

    enum { X1 = DSV4_HC, V, U, X0 = U + DSV4_HC, N_VEC };
    __shared__ float v_s[N_VEC][COLS];      // r_0..r_3, x', v, u_0..u_3, x
    __shared__ float xw_s[COLS];
    __shared__ float nw_s[COLS];
    __shared__ float p_s[DSV4_HC];
    __shared__ float ok_s;
    __shared__ float dot_s[WARPS][E_W];
    __shared__ float pair_s[2][DSV4_HC*E_PAIRS];
    __shared__ float tot_s[2*E_SLOTS];
    __shared__ float g_s[DSV4_HC];
    __shared__ float a_s[DSV4_HC];
    __shared__ float y_s;
    __shared__ float nrm_s;

    const unsigned int tag = (*(volatile unsigned int *) (a.flags + EPOCH) + 1) | 0x80000000u;
    uint4 * slots = (uint4 *) (a.flags + LINES);

    // everything that is loaded goes out before the wait for the lines, and is there before the sums go out: an output may lie over an input
    float wv[ROWS];
    const float * wp = a.w + (int64_t) stream*n_embd + c;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        wv[r] = wp[r*a.stride_w];
    }
    const int   sc  = stream*n_embd + c;
    const float rv  = hp.residual[c + stream*hp.sr1];
    const float key = __fadd_rn(e.kv[sc], e.kv_b[sc]);
    const float kg  = key*e.gate_w[sc];
    const float off = e.hc_scale[sc];
    float val = 0.0f;
    if (stream == 0) {
        float x0 = 0.0f;
        if constexpr (ar) {
            const int64_t col   = c;
            const bool    valid = true;
            ggml_cuda_ar_fold_sum<1>(hp.ar, &col, &valid, &x0, GGML_CUDA_SPIN_SITE_HC_POST_AR);
            if (hp.ar_t != nullptr) {
                hp.ar_t[c] = x0;
            }
        } else {
            x0 = hp.x[c];
        }
        v_s[X0][j] = x0;
    } else if (stream == 1) {
        xw_s[j] = norm ? hp.xw[c] : 1.0f;
    } else if (stream == 2) {
        const int vc = DSV4_HC*n_embd + c;
        val       = __fadd_rn(e.kv[vc], e.kv_b[vc]);
        v_s[V][j] = val*e.gamma[c];
        nw_s[j]   = hq.nw[c];
    } else if (j < WARP_SIZE) {
        const float any = warp_reduce_sum(lane < e.n_valid ? e.valid[lane] : 0.0f);
        if (lane < DSV4_HC) {
            // mul_add_sigmoid_scale_f32, then scale_f32
            const float v = ggml_cuda_op_sigmoid_single(__fadd_rn(__fmul_rn(hp.f_x[j], hp.f_m[j % hp.f_ne_m]), hp.f_a[j % hp.f_ne_a]));
            const float p = hp.f_ps * v + hp.f_pb;
            p_s[j] = hp.f_ps2 * p + hp.f_pb2;
        }
        if (lane == 0) {
            ok_s = any > 0.0f ? 1.0f : 0.0f;
        }
    }
    v_s[stream][j] = rv;
    __syncthreads();
    const float v = v_s[V][j];
    const float u = v*off;
    v_s[U + stream][j] = u;
    if (tid < COLS) {
        v_s[X1][tid] = v_s[X0][tid] * xw_s[tid];
    }
    __syncthreads();
    const float x1 = v_s[X1][j];

    {
        const float px = p_s[stream]*x1;
        float d[E_W];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            d[r]          = wv[r]*rv;
            d[ROWS + r]   = wv[r]*px;
            d[2*ROWS + r] = wv[r]*u;
            d[3*ROWS + r] = wv[r]*v;
        }
        static_assert(E_W == WARP_SIZE, "a sum per lane");
        dot_s[warp][lane] = warp_sums<E_W>(d, lane);

        const int i1 = (stream + 1) % DSV4_HC;
        float g[E_PAIRS];
        g[E_RR]  = rv*rv;
        g[E_RR1] = rv*v_s[i1][j];
        g[E_RR2] = stream < 2 ? rv*v_s[stream + 2][j] : x1*(stream == 2 ? x1 : v);
        g[E_RX]  = rv*x1;
        g[E_RV]  = rv*v;
#pragma unroll
        for (int k = 0; k < DSV4_HC; ++k) {
            g[E_RU + k] = rv*v_s[U + k][j];
        }
        g[E_XU]  = x1*u;
        g[E_VU]  = v*u;
        g[E_UU]  = u*u;
        g[E_UU1] = u*v_s[U + i1][j];
        const float w2 = stream < 2 ? u : stream == 2 ? v : v_s[X0][j];
        g[E_UU2] = w2*(stream < 2 ? v_s[U + stream + 2][j] : w2);
        g[E_KK]  = key*key;
        g[E_KR]  = kg*rv;
        g[E_KX]  = kg*x1;
        g[E_VAL] = val*val;
        const float g0 = warp_sums<16>(g,      lane);
        const float g1 = warp_sums<2> (g + 16, lane);
        if (lane % 2 == 0) {
            pair_s[warp % 2][stream*E_PAIRS + lane/2] = g0;
        }
        if (lane % 16 == 0) {
            pair_s[warp % 2][stream*E_PAIRS + 16 + lane/16] = g1;
        }
    }
    __syncthreads();
    if (tid < E_SLOTS) {
        float s[2];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int k = 2*tid + q;
            if (k >= E_PAIR) {
                s[q] = pair_s[0][k - E_PAIR] + pair_s[1][k - E_PAIR];
            } else if (k >= E_WV) {
                const int i = (k - E_WV)/ROWS;
                const int r = E_WV + (k - E_WV)%ROWS;
                s[q] = dot_s[2*i][r] + dot_s[2*i + 1][r];
            } else {
                s[q] = 0.0f;
#pragma unroll
                for (int i = 0; i < WARPS; ++i) {
                    s[q] += dot_s[i][k];
                }
            }
        }
        slot_st(slots + blockIdx.x*E_SLOTS + tid, s[0], s[1], tag);
    }

    // the totals: 4 threads per slot, each with every 4th block, then a fixed tree
    {
        const int slot = tid / E_THREADS_PER_SLOT;
        const int sub  = tid % E_THREADS_PER_SLOT;
        uint4 q[E_BLOCKS_PER_THREAD];
#pragma unroll
        for (int i = 0; i < E_BLOCKS_PER_THREAD; ++i) {
            const int b = sub + E_THREADS_PER_SLOT*i;
            q[i] = b < nb ? slot_ld(slots + b*E_SLOTS + slot) : make_uint4(0, tag, 0, tag);
        }
        if (!ggml_cuda_spin_until([&]() {
                bool done = true;
#pragma unroll
                for (int i = 0; i < E_BLOCKS_PER_THREAD; ++i) {
                    if (q[i].y != tag || q[i].w != tag) {
                        q[i] = slot_ld(slots + (sub + E_THREADS_PER_SLOT*i)*E_SLOTS + slot);
                        done = false;
                    }
                }
                return done;
            })) {
            ggml_cuda_spin_trap(GGML_CUDA_SPIN_SITE_ROW_SPLIT, -1, GGML_CUDA_SPIN_PEER_BLOCKS);
        }
        float sx = 0.0f;
        float sy = 0.0f;
#pragma unroll
        for (int i = 0; i < E_BLOCKS_PER_THREAD; ++i) {
            sx += __uint_as_float(q[i].x);
            sy += __uint_as_float(q[i].z);
        }
#pragma unroll
        for (int o = E_THREADS_PER_SLOT/2; o > 0; o /= 2) {
            sx += __shfl_xor_sync(0xffffffff, sx, o, WARP_SIZE);
            sy += __shfl_xor_sync(0xffffffff, sy, o, WARP_SIZE);
        }
        if (sub == 0) {
            tot_s[2*slot]     = sx;
            tot_s[2*slot + 1] = sy;
        }
    }
    __syncthreads();
    if (blockIdx.x == 0) {
        // the sums of every block are here, so each has read the count and polled its lines
        if (tid == 0) {
            a.flags[EPOCH] = tag & 0x7fffffffu;
        }
        if constexpr (ar) {
            ggml_cuda_ar_fold_done(hp.ar, n_embd, tid);
        }
    }

    const float * pr    = tot_s + E_PAIR;
    const float   scale = norm ? rsqrtf(pr[E_X0X0]/n_embd + hp.x_eps) : 1.0f;

    if (warp == 0) {
        // the lanes of 0..3 take a stream each
        const int     i  = lane % DSV4_HC;
        const int     i1 = (i + 1) % DSV4_HC;
        const int     i2 = (i + 2) % DSV4_HC;
        const float   on = lane < DSV4_HC ? 1.0f : 0.0f;
        const float * pi = pr + i*E_PAIRS;
        const float   y  = ok_s*rsqrtf(pr[E_VAL2]/n_embd + e.eps_value);
        const float   A  = scale*p_s[i];
        const float   s2 = pi[E_RR] + 2.0f*A*pi[E_RX] + A*A*pr[E_XX];
        const float   fx = rsqrtf(fmaxf(s2, 0.0f)/n_embd + e.eps_x);
        const float   fk = rsqrtf(pi[E_KK]/n_embd + e.eps_key);
        const float   g  = engram_gate(e, fk*fx*(pi[E_KR] + A*pi[E_KX]));
        const float   G  = y*g;
        if (lane < DSV4_HC) {
            g_s[lane] = g;
        }
        if (lane == 0) {
            y_s = y;
        }
        const float t2 = s2 + G*G*pr[E_VV] + y*y*pi[E_UU] + 2.0f*(G*(pi[E_RV] + A*pr[E_XV]) + y*(pi[E_RU + i] + A*pi[E_XU]) + G*y*pi[E_VU]);
        const float ss = warp_reduce_sum(on*t2);
        const float nf = rsqrtf(fmaxf(ss, 0.0f)/(DSV4_HC*n_embd) + a.eps);
        ggml_cuda_syncwarp();
        if (lane < ROWS) {
            float m = tot_s[lane] + scale*tot_s[ROWS + lane] + y*tot_s[2*ROWS + lane];
#pragma unroll
            for (int k = 0; k < DSV4_HC; ++k) {
                m += y*g_s[k]*tot_s[E_WV + k*ROWS + lane];
            }
            m *= nf;
            if (blockIdx.x == 0) {
                a.mixes[lane] = m;
            }
            const int k = lane - hq.off;
            if (k >= 0 && k < DSV4_HC) {
                const float sv = ggml_cuda_op_sigmoid_single(__fadd_rn(__fmul_rn(m, hq.m[k % hq.ne_m]), hq.a[k % hq.ne_a]));
                a_s[k] = hq.ws * sv + hq.wb;
            }
        }
        ggml_cuda_syncwarp();
        // the mix is that of r_i with a_i, x' with B, v with C and u_i with y*a_i
        const float ai = a_s[i];
        const float B  = warp_reduce_sum(on*ai*A);
        const float C  = warp_reduce_sum(on*ai*G);
        float hr = ai*pi[E_RR] + 2.0f*(a_s[i1]*pi[E_RR1] + (i < 2 ? a_s[i2]*pi[E_RR2] : 0.0f) + B*pi[E_RX] + C*pi[E_RV]);
#pragma unroll
        for (int k = 0; k < DSV4_HC; ++k) {
            hr += 2.0f*y*a_s[k]*pi[E_RU + k];
        }
        const float hu = y*ai*pi[E_UU] + 2.0f*(y*(a_s[i1]*pi[E_UU1] + (i < 2 ? a_s[i2]*pi[E_UU2] : 0.0f)) + B*pi[E_XU] + C*pi[E_VU]);
        const float hh = warp_reduce_sum(on*ai*(hr + y*hu)) + B*B*pr[E_XX] + C*C*pr[E_VV] + 2.0f*B*C*pr[E_XV];
        if (lane == 0) {
            nrm_s = rsqrtf(fmaxf(hq.scale*hq.scale*hh, 0.0f)/n_embd + hq.eps);
        }
    }
    __syncthreads();

    const float xin = scale * v_s[X0][j] * xw_s[j];
    const float y   = y_s;
    hp.dst[c + stream*hp.sd1] = dsv4_hc_post_identity(xin, p_s[stream], rv) + y*(g_s[stream]*v + u);
    if (tid < COLS) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < DSV4_HC; ++i) {
            sum += (dsv4_hc_post_identity(xin, p_s[i], v_s[i][j]) + y*(g_s[i]*v + v_s[U + i][j])) * a_s[i];
        }
        const float h = hq.scale * sum;
        if (hq.pre != nullptr) {
            hq.pre[c] = h;
        }
        const float o = nrm_s * h * nw_s[j];
        hq.dst[c] = o;
        if (hq.q8 != nullptr) {
            quantize_q8_1_lane(o, hq.q8 + c/QK8_1, lane);
        }
    }
}

} // namespace hc_sums

bool ggml_cuda_hc_post_pre_sums(ggml_backend_cuda_context & ctx, const ggml_tensor * w, float * mixes, const float eps,
        const rms_norm_mm_hc_post & hp, const rms_norm_mm_hc_pre & hq, const bool ar, const engram_params * engram, const bool dry) {
    using namespace hc_sums;
    // GGML_CUDA_NO_HC_SUMS=1: rms_norm_mul_mat_f32
    static const bool disabled = getenv("GGML_CUDA_NO_HC_SUMS") != nullptr;
    const int nb = hp.n_embd/COLS;
    if (engram != nullptr && (nb > E_BLOCKS_MAX || engram->n_valid > WARP_SIZE || hp.n_embd % MATRIX_ROW_PADDING != 0)) {
        return false;
    }
    if (disabled || hp.comb != nullptr || !hp.fold || hp.f_mixes != nullptr || hp.hc != DSV4_HC || hp.n_embd % COLS != 0 ||
            nb > BLOCKS_MAX || nb > ggml_cuda_info().devices[ctx.device].nsm || w->type != GGML_TYPE_F32 || w->ne[1] != ROWS ||
            hp.sr0 != 1 || hp.sd0 != 1 || (!ar && hp.sx0 != 1) || hq.off < 0 || hq.off + DSV4_HC > ROWS ||
            (hq.q8 != nullptr && hq.ne_padded != hp.n_embd)) {
        return false;
    }
    if (dry) {
        return true;
    }
    params p;
    p.w        = (const float *) w->data;
    p.stride_w = w->nb[1]/sizeof(float);
    p.mixes    = mixes;
    p.eps      = eps;
    p.flags    = ctx.block_flags_get();
    p.hp       = hp;
    p.hq       = hq;
    if (engram != nullptr) {
        if (ar) {
            hc_post_engram_pre_sums_f32<true><<<nb, THREADS, 0, ctx.stream()>>>(p, *engram);
        } else {
            hc_post_engram_pre_sums_f32<false><<<nb, THREADS, 0, ctx.stream()>>>(p, *engram);
        }
    } else if (ar) {
        hc_post_pre_sums_f32<true><<<nb, THREADS, 0, ctx.stream()>>>(p);
    } else {
        hc_post_pre_sums_f32<false><<<nb, THREADS, 0, ctx.stream()>>>(p);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
