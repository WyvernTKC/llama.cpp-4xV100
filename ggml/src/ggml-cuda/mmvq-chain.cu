#include "common-context.cuh"
#include "common-launch.cuh"
#include "allreduce-p2p.cuh"
#include "mmvq-chain.cuh"
#include "mmvq-chain-kernel.cuh"

#include <algorithm>

GGML_CUDA_SPIN_SETTER(mmvq_chain)

// A latent MoE at one token as one launch. Apart, its launches each leave the GPU partly idle at their start and end, about as
//   long as the experts' weights take to load. Here the blocks of a stage are behind those of the stages they wait for, so
//   these are all resident or done when a block starts to wait, and the first blocks of a stage load while the last ones of the
//   stage before still sum. The experts go in rounds of 4: the down projection of a round loads together with the gate and up of
//   the next one. The rows go from stage to stage through the slots of mmvq-q8.cuh, the q8_1 copies through memory and a flag
//   per stage. The sums are those of mul_mat_vec_q for the K at hand, the GLU, the weighted sum and the selection those of
//   their own kernels. Only a q8_0 down projection of 9 to 16 blocks a row rounds differently: mul_mat_vec_q8_0_staged adds
//   whole blocks in 4 lanes, a warp here quarters of them in 32.
enum mmvq_chain_stage {
    MMVQ_CHAIN_ROWS,       // a matrix of the front: the router, the latent input, the gate and up of the shared expert
    MMVQ_CHAIN_TOPK,       // the selection
    MMVQ_CHAIN_ROWS_Q8,    // the q8_1 copy of the latent input
    MMVQ_CHAIN_SHEXP_Q8,   // that of the shared expert's GLU
    MMVQ_CHAIN_EXPERTS,    // gate, up and GLU of a round
    MMVQ_CHAIN_EXPERTS_Q8, // their q8_1 copy
    MMVQ_CHAIN_DOWN,       // the down projection of a round, added to the weighted sum of the rounds before
    MMVQ_CHAIN_DOWN_Q8,    // the q8_1 copy of the sum
    MMVQ_CHAIN_OUT,        // the output rows
};

// the flags: the units of a stage that are done
enum mmvq_chain_flag {
    MMVQ_CHAIN_FLAG_ROUTER, // blocks of the router
    MMVQ_CHAIN_FLAG_LATENT,
    MMVQ_CHAIN_FLAG_SHEXP,
    MMVQ_CHAIN_FLAG_SUM,
    MMVQ_CHAIN_FLAG_OUT,    // blocks of the output that have seen the flags before: the last one empties all of them
    MMVQ_CHAIN_FLAG_GLU,    // one per round
};

#define MMVQ_CHAIN_MAX_ROUNDS 4
#define MMVQ_CHAIN_FLAGS     (MMVQ_CHAIN_FLAG_GLU + MMVQ_CHAIN_MAX_ROUNDS)
#define MMVQ_CHAIN_SEGMENTS  (12 + 3*MMVQ_CHAIN_MAX_ROUNDS)
// rows a block. More of them, or fewer registers a thread, were both slower: blocks of the later stages must be resident before
//   those they wait for are done
#define MMVQ_CHAIN_FRONT_ROWS 4
#define MMVQ_CHAIN_GU_ROWS   2 // of gate and of up
#define MMVQ_CHAIN_DOWN_ROWS 4
#define MMVQ_CHAIN_OUT_ROWS  4
#define MMVQ_CHAIN_DOWN_LAG  2 // the down projection of a round comes after the gate and up rows of this many rounds

struct mmvq_chain_args {
    mmvq_group_args g; // the rows of the front and the selection
    // the blocks: a segment has those of a stage, for a round or a matrix of the front
    uint32_t end[MMVQ_CHAIN_SEGMENTS]; // the first block past it
    uint8_t  stage[MMVQ_CHAIN_SEGMENTS];
    uint8_t  part[MMVQ_CHAIN_SEGMENTS];
    unsigned int * flags;
    uint32_t flag_units[MMVQ_CHAIN_FLAGS];
    // the q8_1 copies: of the latent input, the shared expert's GLU, the experts' GLUs and the weighted sum
    block_q8_1 * q8_latent;
    block_q8_1 * q8_shexp;
    block_q8_1 * q8_glu;
    block_q8_1 * q8_sum;
    int n_latent, n_shexp, n_glu, n_sum; // groups of 32 rows
    int slot_ids, slot_glu, slot_sum;
    // the experts
    const void * gate, * up, * down;
    uint32_t stride_row_g, stride_row_u, stride_row_d, stride_expert_g, stride_expert_u, stride_expert_d; // blocks
    int   type_gu, type_down;
    int   nb_in, nb_ff, n_ff, n_used, n_rounds;
    int   glu_stride; // blocks of q8_glu from one round to the next
    bool  clamp;
    float limit;
    float * dst_sum;
    // the output: part 0 reads the weighted sum
    const void * out_x[2];
    uint32_t     out_stride[2];
    uint32_t     out_bytes[2]; // of a row
    int          out_type[2];
    bool         out_wide[2];
};

// the shared memory of a block: a stage uses it its own way
template <int n_experts>
union mmvq_chain_smem {
    float rows[MMVQ_GROUP_NWARPS - 1][MMVQ_CHAIN_OUT_ROWS][WARP_SIZE];
    float experts[MMVQ_CHAIN_DOWN_ROWS][MMVQ_GROUP_NWARPS];
    struct {
        float sums[MMVQ_GROUP_NWARPS - 1][MMVQ_CHAIN_OUT_ROWS][WARP_SIZE]; // rows: a warp may be done with them before another one has read the id
        int   id;
    };
    mmvq_group_topk_smem<n_experts> topk;
};

static __device__ __forceinline__ void mmvq_chain_flag_poll(const mmvq_chain_args & a, const int f) {
    mmvq_chain_flag_poll(a.flags + f, a.flag_units[f]);
}

static __device__ __forceinline__ void mmvq_chain_flag_wait(const mmvq_chain_args & a, const int f) {
    if (threadIdx.y == 0 && threadIdx.x == 0) {
        mmvq_chain_flag_poll(a, f);
    }
    __syncthreads();
}

static __device__ __forceinline__ void mmvq_chain_flag_add(const mmvq_chain_args & a, const int f) {
    mmvq_chain_flag_add(a.flags + f);
}

template <ggml_type type, int rows>
static __device__ __forceinline__ void mmvq_chain_sum2(const void * x0, const void * x1, const int k0, const int k1, const int stride0,
        const int stride1, const block_q8_1 * y, const int nb, float * tmp0, float * tmp1) {
    constexpr int qi   = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr  = type == GGML_TYPE_Q8_0 ? VDR_Q8_0_Q8_1_MMVQ_WIDE : type == GGML_TYPE_Q4_1 ? VDR_Q4_1_Q8_1_MMVQ : VDR_Q5_1_Q8_1_MMVQ;
    constexpr int step = vdr*MMVQ_GROUP_NWARPS*WARP_SIZE/qi;
    const int tid = WARP_SIZE*threadIdx.y + threadIdx.x;
    const int kqs = vdr*(tid % (qi/vdr));
    for (int kb = tid/(qi/vdr); kb < nb; kb += step) {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            tmp0[i] += mmvq_chain_dot<type, true>(x0, y + kb, k0 + i*stride0 + kb, kqs);
            tmp1[i] += mmvq_chain_dot<type, true>(x1, y + kb, k1 + i*stride1 + kb, kqs);
        }
    }
}

// gate, up and GLU of 2 rows of an expert
template <typename smem_t>
static __device__ __forceinline__ void mmvq_chain_experts(const mmvq_chain_args & a, const uint32_t b, const int round, smem_t & sm) {
    constexpr int rows = MMVQ_CHAIN_GU_ROWS;
    static_assert(2*rows <= MMVQ_CHAIN_OUT_ROWS, "the shared memory");
    auto & s = sm.rows;
    const int e    = round*MMVQ_GROUP_NWARPS + b / (a.n_ff/rows);
    const int row0 = rows*(b % (a.n_ff/rows));
    if (threadIdx.y == 0 && threadIdx.x == 0) {
        sm.id = (int) (mmvq_chain_slot_wait(a.g.slots + a.slot_ids + e, MMVQ_Q8_1_SLOT_TAG) >> 32) - 1;
    } else if (threadIdx.y == 0 && threadIdx.x == 1) {
        mmvq_chain_flag_poll(a, MMVQ_CHAIN_FLAG_LATENT);
    }
    __syncthreads();
    const int id = sm.id;
    const int kg = id*a.stride_expert_g + row0*a.stride_row_g;
    const int ku = id*a.stride_expert_u + row0*a.stride_row_u;
    float t[2*rows] = { 0.0f };
    switch (a.type_gu) {
        case GGML_TYPE_Q8_0: mmvq_chain_sum2<GGML_TYPE_Q8_0, rows>(a.gate, a.up, kg, ku, a.stride_row_g, a.stride_row_u, a.q8_latent, a.nb_in, t, t + rows); break;
        case GGML_TYPE_Q4_1: mmvq_chain_sum2<GGML_TYPE_Q4_1, rows>(a.gate, a.up, kg, ku, a.stride_row_g, a.stride_row_u, a.q8_latent, a.nb_in, t, t + rows); break;
        default:             mmvq_chain_sum2<GGML_TYPE_Q5_1, rows>(a.gate, a.up, kg, ku, a.stride_row_g, a.stride_row_u, a.q8_latent, a.nb_in, t, t + rows); break;
    }
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < 2*rows; ++i) {
            s[threadIdx.y - 1][i][threadIdx.x] = t[i];
        }
    }
    __syncthreads();
    if (threadIdx.y == 0) {
#pragma unroll
        for (int i = 0; i < 2*rows; ++i) {
#pragma unroll
            for (int l = 0; l < MMVQ_GROUP_NWARPS - 1; ++l) {
                t[i] += s[l][i][threadIdx.x];
            }
            t[i] = warp_reduce_sum(t[i]);
        }
        if (threadIdx.x < rows) {
            const float g = t[threadIdx.x];
            const float u = t[rows + threadIdx.x];
            const float v = a.clamp ? ggml_cuda_op_swiglu_clamp_single(g, u, a.limit) : ggml_cuda_op_silu_single(g) * u;
            mmvq_q8_1_slot_store(a.g.slots + a.slot_glu + e*a.n_ff + row0 + threadIdx.x, MMVQ_Q8_1_SLOT_TAG | __float_as_uint(v));
        }
    }
}

// rows of the down projection of a round and their weighted sum: a warp sums those of an expert, as the warp-per-row kernel (K up
//   to 512). The sum of the rounds before comes through the slots of the sum, tagged with the number of rounds
template <ggml_type type, typename smem_t>
static __device__ __forceinline__ void mmvq_chain_down(const mmvq_chain_args & a, const uint32_t b, const int round, smem_t & sm) {
    constexpr int rows = MMVQ_CHAIN_DOWN_ROWS;
    constexpr int lanes = ggml_cuda_type_traits<type>::qi/mmvq_chain_vdr<type, false>(); // of a block
    constexpr int step  = WARP_SIZE/lanes; // blocks of a warp: all of a row, of q8_0 half of them
    const int  row0 = rows*b;
    const int  lane = threadIdx.x;
    const int  kb   = lane/lanes;
    const int  kqs  = mmvq_chain_vdr<type, false>()*(lane % lanes);
    const int  e    = round*MMVQ_GROUP_NWARPS + threadIdx.y;
    const bool used = e < a.n_used;
    unsigned long long v_id = 0;
    if (used && lane == 0) {
        v_id = mmvq_chain_slot_wait(a.g.slots + a.slot_ids + e, MMVQ_Q8_1_SLOT_TAG);
    }
    const int   id = (int) __shfl_sync(0xFFFFFFFF, (unsigned int) (v_id >> 32), 0) - 1;
    const float wt = __uint_as_float(__shfl_sync(0xFFFFFFFF, (unsigned int) v_id, 0));
    const int   k  = id*a.stride_expert_d + row0*a.stride_row_d + kb;
    int w[rows][MMVQ_CHAIN_X_INTS];
    if (used && kb < a.nb_ff) {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            mmvq_chain_x_load<type, false>(w[i], a.down, k + i*a.stride_row_d, kqs);
        }
    }
    mmvq_chain_flag_wait(a, MMVQ_CHAIN_FLAG_GLU + round);
    unsigned long long * slot   = a.g.slots + a.slot_sum + row0 + lane;
    const bool           sums   = threadIdx.y == 0 && lane < rows;
    unsigned long long   before = sums && round > 0 ? mmvq_q8_1_slot_load(slot) : 0;
    float t[rows] = { 0.0f };
    if (used && kb < a.nb_ff) {
        const block_q8_1 * y = a.q8_glu + round*a.glu_stride + (int) threadIdx.y*a.nb_ff + kb;
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            t[i] += mmvq_chain_x_dot<type, false>(w[i], a.down, y, k + i*a.stride_row_d, kqs);
        }
        if (step < 16 && kb + step < a.nb_ff) {
#pragma unroll
            for (int i = 0; i < rows; ++i) {
                t[i] += mmvq_chain_dot<type, false>(a.down, y + step, k + step + i*a.stride_row_d, kqs);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < rows; ++i) {
        const float v = warp_reduce_sum(t[i]);
        if (lane == i) {
            sm.experts[i][threadIdx.y] = __fmul_rn(v, wt);
        }
    }
    __syncthreads();
    if (sums) {
        float sum = sm.experts[lane][0];
        if (round > 0) {
            const unsigned long long tag = round*MMVQ_Q8_1_SLOT_TAG;
            if (before < tag) {
                before = mmvq_chain_slot_wait(slot, tag);
            }
            sum = __fadd_rn(__uint_as_float((unsigned int) before), sum);
        }
#pragma unroll
        for (int o = 1; o < MMVQ_GROUP_NWARPS; ++o) {
            if (round*MMVQ_GROUP_NWARPS + o < a.n_used) {
                sum = __fadd_rn(sum, sm.experts[lane][o]);
            }
        }
        if (a.dst_sum != nullptr && round == a.n_rounds - 1) {
            a.dst_sum[row0 + lane] = sum;
        }
        mmvq_q8_1_slot_store(slot, (round + 1)*MMVQ_Q8_1_SLOT_TAG | __float_as_uint(sum));
    }
}

// rows of the output, the sum of two products, see mul_mat_vec_q_sum2
template <bool ar, typename smem_t>
static __device__ __forceinline__ void mmvq_chain_out(const mmvq_chain_args & a, const uint32_t b, float * dst, const ggml_cuda_ar_fold_args & fold,
        smem_t & sm) {
    constexpr int rows = MMVQ_CHAIN_OUT_ROWS;
    auto & s = sm.rows;
    const int row0 = rows*b;
    [[maybe_unused]] uint32_t seq = 0;
    if constexpr (ar) {
        if (threadIdx.y == 0 && threadIdx.x < rows/2) {
            seq = ggml_cuda_ar_seq(fold, row0/4 + threadIdx.x/2);
        }
    }
    // the rows that read the weighted sum are there when it is
    int w[rows][MMVQ_CHAIN_X_INTS];
    mmvq_chain_ahead<rows, false>(a.out_type[0], a.out_wide[0], w, a.out_x[0], a.q8_sum, a.n_sum, row0*a.out_stride[0], a.out_stride[0], nullptr);
    float t[2][rows] = {{ 0.0f }};
#pragma unroll
    for (int p = 1; p >= 0; --p) {
        mmvq_chain_flag_wait(a, p == 0 ? MMVQ_CHAIN_FLAG_SUM : MMVQ_CHAIN_FLAG_SHEXP);
        const block_q8_1 * y  = p == 0 ? a.q8_sum : a.q8_shexp;
        const int          nb = p == 0 ? a.n_sum : a.n_shexp;
        const int      stride = a.out_stride[p];
        if (p == 0) {
            mmvq_chain_ahead<rows, true>(a.out_type[p], a.out_wide[p], w, a.out_x[p], y, nb, row0*stride, stride, t[p]);
        } else if (a.out_type[p] == GGML_TYPE_Q8_0 && a.out_wide[p]) {
            mmvq_group_sum<GGML_TYPE_Q8_0, true, rows>(a.out_x[p], y, nb, row0*stride, stride, t[p]);
        } else if (a.out_type[p] == GGML_TYPE_Q8_0) {
            mmvq_group_sum<GGML_TYPE_Q8_0, false, rows>(a.out_x[p], y, nb, row0*stride, stride, t[p]);
        } else if (a.out_type[p] == GGML_TYPE_Q4_1) {
            mmvq_group_sum<GGML_TYPE_Q4_1, false, rows>(a.out_x[p], y, nb, row0*stride, stride, t[p]);
        } else {
            mmvq_group_sum<GGML_TYPE_Q5_1, false, rows>(a.out_x[p], y, nb, row0*stride, stride, t[p]);
        }
        if (threadIdx.y > 0) {
#pragma unroll
            for (int i = 0; i < rows; ++i) {
                s[threadIdx.y - 1][i][threadIdx.x] = t[p][i];
            }
        }
        __syncthreads();
        if (threadIdx.y == 0) {
#pragma unroll
            for (int i = 0; i < rows; ++i) {
#pragma unroll
                for (int l = 0; l < MMVQ_GROUP_NWARPS - 1; ++l) {
                    t[p][i] += s[l][i][threadIdx.x];
                }
                t[p][i] = warp_reduce_sum(t[p][i]);
            }
        }
    }
    if (threadIdx.y > 0) {
        return;
    }
    if constexpr (ar) {
#pragma unroll
        for (int l = 0; l < rows/2; ++l) {
            if ((int) threadIdx.x == l) {
                const int r = row0 + 2*l;
                ggml_cuda_ar_fold_push(fold, seq, r/4, (r/2) % 2, t[1][2*l] + t[0][2*l], t[1][2*l + 1] + t[0][2*l + 1]);
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            if ((int) threadIdx.x == i) {
                dst[row0 + i] = t[1][i] + t[0][i];
            }
        }
    }
    // no block waits for a flag or reads an id once the sum is done
    if (threadIdx.x == 0 && atomicAdd(a.flags + MMVQ_CHAIN_FLAG_OUT, 1u) == a.flag_units[MMVQ_CHAIN_FLAG_OUT] - 1) {
        for (int e = 0; e < a.n_used; ++e) {
            mmvq_q8_1_slot_store(a.g.slots + a.slot_ids + e, 0);
        }
        for (int f = 0; f < MMVQ_CHAIN_FLAGS; ++f) {
            ((volatile unsigned int *) a.flags)[f] = 0;
        }
    }
}

// 4 rows of a matrix of the front, their sums to its slots
template <typename smem_t>
static __device__ __forceinline__ void mmvq_chain_rows(const mmvq_chain_args & a, const uint32_t b, const int m, const block_q8_1 * y,
        const float * yf, const int nb, smem_t & sm) {
    constexpr int rows = 4;
    auto & s = sm.rows;
    const int row0   = rows*b;
    const int stride = a.g.stride_row_x[m];
    const auto store = [&](const int i, const float sum) {
        mmvq_q8_1_slot_store(a.g.slots + a.g.slot0[m] + row0 + i, MMVQ_Q8_1_SLOT_TAG | __float_as_uint(sum));
        if (a.g.dst[m] != nullptr) {
            a.g.dst[m][row0 + i] = sum;
        }
    };
    float t[rows] = { 0.0f };
    if (m == 0) {
        mmvq_group_sum_f32<rows>((const float *) a.g.x[m] + (int64_t) row0*stride, yf, nb*QK8_1, stride, t, (float (*)[2*MMVQ_GROUP_NWARPS]) &s);
        if (threadIdx.y == 0 && threadIdx.x < rows) {
            store(threadIdx.x, t[0]);
        }
        if (threadIdx.y == 0 && threadIdx.x == 0) {
            atomicAdd(a.flags + MMVQ_CHAIN_FLAG_ROUTER, 1u);
        }
        return;
    }
    // the router has the memory for itself until most of its rows are done: the experts wait for it the longest
    if (m == 1) {
        if (threadIdx.y == 0 && threadIdx.x == 0) {
            mmvq_chain_flag_poll(a, MMVQ_CHAIN_FLAG_ROUTER);
        }
        __syncthreads();
    }
    switch (a.g.type[m]) {
        case GGML_TYPE_Q8_0: mmvq_group_sum<GGML_TYPE_Q8_0, true, rows>(a.g.x[m], y, nb, row0*stride, stride, t); break;
        case GGML_TYPE_Q4_1: mmvq_group_sum<GGML_TYPE_Q4_1, true, rows>(a.g.x[m], y, nb, row0*stride, stride, t); break;
        default:             mmvq_group_sum<GGML_TYPE_Q5_1, true, rows>(a.g.x[m], y, nb, row0*stride, stride, t); break;
    }
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            s[threadIdx.y - 1][i][threadIdx.x] = t[i];
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
#pragma unroll
    for (int i = 0; i < rows; ++i) {
#pragma unroll
        for (int l = 0; l < MMVQ_GROUP_NWARPS - 1; ++l) {
            t[i] += s[l][i][threadIdx.x];
        }
        const float sum = warp_reduce_sum(t[i]);
        if (threadIdx.x == i) {
            store(i, sum);
        }
    }
}

template <int n_experts, bool ar>
static __global__ void __launch_bounds__(MMVQ_GROUP_NWARPS*WARP_SIZE, 7) mul_mat_vec_q_chain(const mmvq_chain_args a,
        const block_q8_1 * __restrict__ y, const float * __restrict__ yf, const int nb, float * __restrict__ dst, const ggml_cuda_ar_fold_args fold) {
    __shared__ mmvq_chain_smem<n_experts> sm;
    const int w = threadIdx.y;
    int       q = 0;
    while (blockIdx.x >= a.end[q]) {
        ++q;
    }
    const uint32_t b     = blockIdx.x - (q > 0 ? a.end[q - 1] : 0);
    const int      part  = a.part[q];
    const int      j     = b*MMVQ_GROUP_NWARPS + w; // the group of a warp of a q8_1 stage
    switch (a.stage[q]) {
        case MMVQ_CHAIN_ROWS: mmvq_chain_rows(a, b, part, y, yf, nb, sm); break;
        case MMVQ_CHAIN_TOPK: mmvq_group_topk<n_experts>(a.g, sm.topk); break;
        case MMVQ_CHAIN_ROWS_Q8:
            if (j < a.n_latent) {
                mmvq_chain_q8(a.g.slots + a.g.slot0[1] + j*QK8_1 + threadIdx.x, nullptr, a.q8_latent + j);
                mmvq_chain_flag_add(a, MMVQ_CHAIN_FLAG_LATENT);
            }
            break;
        case MMVQ_CHAIN_SHEXP_Q8:
            if (j < a.n_shexp) {
                const int r = j*QK8_1 + threadIdx.x;
                mmvq_chain_q8(a.g.slots + a.g.slot0[2] + r, a.g.slots + a.g.slot0[3] + r, a.q8_shexp + j);
                mmvq_chain_flag_add(a, MMVQ_CHAIN_FLAG_SHEXP);
            }
            break;
        case MMVQ_CHAIN_EXPERTS: mmvq_chain_experts(a, b, part, sm); break;
        case MMVQ_CHAIN_EXPERTS_Q8:
            if (j < (int) a.flag_units[MMVQ_CHAIN_FLAG_GLU + part]) {
                const int g = part*MMVQ_GROUP_NWARPS*a.nb_ff + j;
                mmvq_chain_q8(a.g.slots + a.slot_glu + g*QK8_1 + threadIdx.x, nullptr, a.q8_glu + part*a.glu_stride + j);
                mmvq_chain_flag_add(a, MMVQ_CHAIN_FLAG_GLU + part);
            }
            break;
        case MMVQ_CHAIN_DOWN:
            if (a.type_down == GGML_TYPE_Q8_0) {
                mmvq_chain_down<GGML_TYPE_Q8_0>(a, b, part, sm);
            } else if (a.type_down == GGML_TYPE_Q4_1) {
                mmvq_chain_down<GGML_TYPE_Q4_1>(a, b, part, sm);
            } else {
                mmvq_chain_down<GGML_TYPE_Q5_1>(a, b, part, sm);
            }
            break;
        case MMVQ_CHAIN_DOWN_Q8:
            if (j < a.n_sum) {
                mmvq_chain_q8(a.g.slots + a.slot_sum + j*QK8_1 + threadIdx.x, nullptr, a.q8_sum + j, a.n_rounds*MMVQ_Q8_1_SLOT_TAG);
                mmvq_chain_flag_add(a, MMVQ_CHAIN_FLAG_SUM);
            }
            break;
        default: mmvq_chain_out<ar>(a, b, dst, fold, sm); break;
    }
}

static int mmvq_chain_rounds(const ggml_cuda_mmvq_chain_experts & ex) {
    return (ex.n_used + MMVQ_GROUP_NWARPS - 1)/MMVQ_GROUP_NWARPS;
}

static size_t mmvq_chain_glu_bytes(const ggml_cuda_mmvq_chain_experts & ex) {
    return mmvq_chain_rounds(ex)*mmvq_chain_q8_stride(MMVQ_GROUP_NWARPS*ex.n_ff/QK8_1)*sizeof(block_q8_1);
}

size_t ggml_cuda_mmvq_chain_work(const ggml_cuda_mmvq_group_mat * mats, const ggml_cuda_mmvq_chain_experts & ex) {
    return mmvq_chain_q8_bytes(mats[0].nrows) + mmvq_chain_q8_bytes(mats[1].nrows) + mmvq_chain_glu_bytes(ex) + mmvq_chain_q8_bytes(ex.n_out);
}

bool ggml_cuda_mmvq_chain_ok(const ggml_cuda_mmvq_group_mat * mats, const int64_t ncols, const ggml_cuda_mmvq_chain_experts & ex,
        const ggml_cuda_mmvq_chain_out & out) {
    const auto strided = [](const size_t stride, const ggml_type type) { return stride % ggml_type_size(type) == 0; };
    // the router selects from whole groups of a warp; the sums of gate and up are those of a K of more than one iteration of the
    //   plain q8_0 dot product, those of down those of a warp a row. The output sums are those of a folded one with or without
    //   an all-reduce: next to mul_mat_vec_q8_0_staged they only round in another order.
    return ggml_cuda_mmvq_group_ok(mats, 4, ncols) && ggml_cuda_mmvq_group_type(mats[0].type) && ggml_cuda_mmvq_group_type(mats[1].type) &&
        ggml_cuda_mmvq_group_type(mats[2].type) && mats[3].type == GGML_TYPE_F32 && (mats[3].nrows == 256 || mats[3].nrows == 384 || mats[3].nrows == 512) &&
        mats[0].nrows == ex.n_in && mats[1].nrows == mats[2].nrows && ex.n_in % QK8_1 == 0 && mats[1].nrows % QK8_1 == 0 &&
        ggml_cuda_mmvq_group_type(ex.type_gu) && ex.n_in > MMVQ_GROUP_WIDE_MIN_K &&
        ggml_cuda_mmvq_group_type(ex.type_down) && ex.n_ff % QK8_1 == 0 && ex.n_ff > 256 && ex.n_ff <= 512 &&
        ex.n_out % QK8_1 == 0 && ex.n_out % MMVQ_CHAIN_DOWN_ROWS == 0 && ex.n_used >= 1 && ex.n_used <= MMVQ_GROUP_NWARPS*MMVQ_CHAIN_MAX_ROUNDS &&
        strided(ex.stride_row_g, ex.type_gu) && strided(ex.stride_row_u, ex.type_gu) && strided(ex.stride_row_d, ex.type_down) &&
        strided(ex.stride_expert_g, ex.type_gu) && strided(ex.stride_expert_u, ex.type_gu) && strided(ex.stride_expert_d, ex.type_down) &&
        ggml_cuda_mmvq_sum2_ok(out.parts, out.nrows, /*fold =*/ true) && out.nrows % MMVQ_CHAIN_OUT_ROWS == 0 && out.parts[0].ncols == ex.n_out && out.parts[1].ncols == mats[1].nrows &&
        mats[0].nrows + 2*mats[1].nrows + mats[3].nrows + ex.n_used + ex.n_used*ex.n_ff + ex.n_out <= QK8_1*(GGML_CUDA_Q8_1_GROUP_COUNT - 1);
}

void ggml_cuda_mmvq_chain(const ggml_cuda_mmvq_group_mat * mats, const block_q8_1 * y, const float * yf, const int64_t ncols,
        const ggml_cuda_mmvq_group_topk & topk, const ggml_cuda_mmvq_chain_experts & ex, const ggml_cuda_mmvq_chain_out & out, void * work,
        unsigned int * flags, cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_mmvq_chain_ok(mats, ncols, ex, out) && topk.router == 3);
    mmvq_chain_args a = {};
    int64_t n_slots = 0;
    // the router first
    for (int m = 0; m < 4; ++m) {
        const ggml_cuda_mmvq_group_mat & x = mats[(m + 3) % 4];
        a.g.x[m]            = x.x;
        a.g.dst[m]          = x.dst;
        a.g.stride_row_x[m] = x.stride_row_x/ggml_type_size(x.type);
        a.g.type[m]         = x.type;
        a.g.slot0[m]        = n_slots;
        n_slots            += x.nrows;
    }
    a.g.slots = (unsigned long long *) (flags + GGML_CUDA_Q8_1_SLOTS);
    a.flags   = (unsigned int *) (a.g.slots + QK8_1*(GGML_CUDA_Q8_1_GROUP_COUNT - 1));
    ggml_cuda_mmvq_group_topk_args(a.g, topk, a.g.slot0[0]);
    a.slot_ids = a.g.topk.slot_ids = n_slots;
    n_slots += ex.n_used;

    a.n_latent = ex.n_in/QK8_1;
    a.n_shexp  = mats[1].nrows/QK8_1;
    a.n_glu    = ex.n_used*ex.n_ff/QK8_1;
    a.n_sum    = ex.n_out/QK8_1;
    char * p = (char *) work;
    a.q8_latent = (block_q8_1 *) p; p += mmvq_chain_q8_bytes(ex.n_in);
    a.q8_shexp  = (block_q8_1 *) p; p += mmvq_chain_q8_bytes(mats[1].nrows);
    a.q8_glu    = (block_q8_1 *) p; p += mmvq_chain_glu_bytes(ex);
    a.q8_sum    = (block_q8_1 *) p;
    a.slot_glu  = n_slots; n_slots += ex.n_used*ex.n_ff;
    a.slot_sum  = n_slots; n_slots += ex.n_out;

    a.gate = ex.gate;
    a.up   = ex.up;
    a.down = ex.down;
    a.stride_row_g    = ex.stride_row_g/ggml_type_size(ex.type_gu);
    a.stride_row_u    = ex.stride_row_u/ggml_type_size(ex.type_gu);
    a.stride_row_d    = ex.stride_row_d/ggml_type_size(ex.type_down);
    a.stride_expert_g = ex.stride_expert_g/ggml_type_size(ex.type_gu);
    a.stride_expert_u = ex.stride_expert_u/ggml_type_size(ex.type_gu);
    a.stride_expert_d = ex.stride_expert_d/ggml_type_size(ex.type_down);
    a.type_gu   = ex.type_gu;
    a.type_down = ex.type_down;
    a.nb_in     = ex.n_in/QK8_1;
    a.nb_ff     = ex.n_ff/QK8_1;
    a.n_ff      = ex.n_ff;
    a.n_used    = ex.n_used;
    a.n_rounds  = mmvq_chain_rounds(ex);
    a.glu_stride = mmvq_chain_q8_stride(MMVQ_GROUP_NWARPS*a.nb_ff);
    a.clamp     = ex.clamp;
    a.limit     = ex.limit;
    a.dst_sum   = ex.dst;
    for (int q = 0; q < 2; ++q) {
        a.out_x[q]      = out.parts[q].x;
        a.out_stride[q] = out.parts[q].stride_row_x/ggml_type_size(out.parts[q].type);
        a.out_bytes[q]  = out.parts[q].stride_row_x;
        a.out_type[q] = out.parts[q].type;
        a.out_wide[q] = out.parts[q].ncols > MMVQ_GROUP_WIDE_MIN_K;
    }

    const auto quads = [](const int n) { return (n + MMVQ_GROUP_NWARPS - 1)/MMVQ_GROUP_NWARPS; };
    uint32_t nblocks = 0;
    int      n_seg   = 0;
    const auto add = [&](const mmvq_chain_stage stage, const int part, const int64_t n) {
        GGML_ASSERT(n_seg < MMVQ_CHAIN_SEGMENTS);
        nblocks       += n;
        a.end[n_seg] = nblocks;
        a.stage[n_seg] = stage;
        a.part[n_seg]  = part;
        ++n_seg;
    };
    const auto used = [&](const int r) { return std::min(MMVQ_GROUP_NWARPS, ex.n_used - r*MMVQ_GROUP_NWARPS); };
    const auto down = [&](const int r) { add(MMVQ_CHAIN_DOWN, r, ex.n_out/MMVQ_CHAIN_DOWN_ROWS); };
    add(MMVQ_CHAIN_ROWS, 0, mats[3].nrows/MMVQ_CHAIN_FRONT_ROWS);
    add(MMVQ_CHAIN_TOPK, 0, 1);
    add(MMVQ_CHAIN_ROWS, 1, mats[0].nrows/MMVQ_CHAIN_FRONT_ROWS);
    add(MMVQ_CHAIN_ROWS_Q8, 0, quads(a.n_latent));
    // nothing waits for the shared expert before the output, but the experts wait for the selection meanwhile
    add(MMVQ_CHAIN_ROWS, 2, mats[1].nrows/MMVQ_CHAIN_FRONT_ROWS);
    add(MMVQ_CHAIN_ROWS, 3, mats[2].nrows/MMVQ_CHAIN_FRONT_ROWS);
    for (int r = 0; r < a.n_rounds; ++r) {
        add(MMVQ_CHAIN_EXPERTS, r, used(r)*ex.n_ff/MMVQ_CHAIN_GU_ROWS);
        if (r >= MMVQ_CHAIN_DOWN_LAG) {
            down(r - MMVQ_CHAIN_DOWN_LAG);
        }
        add(MMVQ_CHAIN_EXPERTS_Q8, r, quads(used(r)*a.nb_ff));
        if (r == 0) {
            add(MMVQ_CHAIN_SHEXP_Q8, 0, quads(a.n_shexp));
        }
        a.flag_units[MMVQ_CHAIN_FLAG_GLU + r] = used(r)*a.nb_ff;
    }
    for (int r = std::max(a.n_rounds - MMVQ_CHAIN_DOWN_LAG, 0); r < a.n_rounds; ++r) {
        down(r);
    }
    add(MMVQ_CHAIN_DOWN_Q8, 0, quads(a.n_sum));
    const uint32_t n_out = out.nrows/MMVQ_CHAIN_OUT_ROWS;
    add(MMVQ_CHAIN_OUT, 0, n_out);
    a.flag_units[MMVQ_CHAIN_FLAG_ROUTER] = mats[3].nrows/MMVQ_CHAIN_FRONT_ROWS*3/4;
    a.flag_units[MMVQ_CHAIN_FLAG_LATENT] = a.n_latent;
    a.flag_units[MMVQ_CHAIN_FLAG_SHEXP] = a.n_shexp;
    a.flag_units[MMVQ_CHAIN_FLAG_SUM] = a.n_sum;
    a.flag_units[MMVQ_CHAIN_FLAG_OUT] = n_out;

    const auto launch = [&](auto kernel) {
        kernel<<<nblocks, dim3(WARP_SIZE, MMVQ_GROUP_NWARPS, 1), 0, stream>>>(a, y, yf, (int) (ncols/QK8_1), out.dst,
            out.fold != nullptr ? *out.fold : ggml_cuda_ar_fold_args{});
    };
    switch (mats[3].nrows) {
        case 256: out.fold ? launch(mul_mat_vec_q_chain<256, true>) : launch(mul_mat_vec_q_chain<256, false>); break;
        case 384: out.fold ? launch(mul_mat_vec_q_chain<384, true>) : launch(mul_mat_vec_q_chain<384, false>); break;
        default:  out.fold ? launch(mul_mat_vec_q_chain<512, true>) : launch(mul_mat_vec_q_chain<512, false>); break;
    }
    CUDA_CHECK(cudaGetLastError());
}
