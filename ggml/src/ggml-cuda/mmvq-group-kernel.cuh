#pragma once

// The device code that the launches of several matrices share (mmvq-group.cu, mmvq-chain.cu)

#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "mmvq-group.cuh"
#include "mmvq-q8.cuh"
#include "spin.cuh"
#include "topk-moe.cuh"
#include "topk-moe-rank.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#define MMVQ_GROUP_NWARPS 4
// q8_0 rows of more than one K iteration of the plain dot product take the wide one, see mmvq_wide
#define MMVQ_GROUP_WIDE_MIN_K (MMVQ_GROUP_NWARPS*WARP_SIZE*VDR_Q8_0_Q8_1_MMVQ/8*QK8_1)

struct mmvq_group_args {
    const void * x[GGML_CUDA_MMVQ_GROUP_MAX];
    float      * dst[GGML_CUDA_MMVQ_GROUP_MAX];
    uint32_t     stride_row_x[GGML_CUDA_MMVQ_GROUP_MAX]; // blocks of the type
    uint32_t     end[GGML_CUDA_MMVQ_GROUP_MAX];          // the first CUDA block of the next matrix
    int          type[GGML_CUDA_MMVQ_GROUP_MAX];
    int          slot0[GGML_CUDA_MMVQ_GROUP_MAX];        // where a waiting block reads the rows, see mmvq-q8.cuh; -1: none does
    unsigned long long * slots;
    // the waiting blocks, from block wait_block0[w] on one per 32 rows
    uint32_t     wait_block0[GGML_CUDA_MMVQ_GROUP_WAITS];
    int          wait_slot_a[GGML_CUDA_MMVQ_GROUP_WAITS];
    int          wait_slot_b[GGML_CUDA_MMVQ_GROUP_WAITS]; // -1: no GLU
    int          wait_n[GGML_CUDA_MMVQ_GROUP_WAITS];      // groups of 32 rows, the blocks past them write zeros (the padding)
    float      * wait_dst[GGML_CUDA_MMVQ_GROUP_WAITS];
    block_q8_1 * wait_q8[GGML_CUDA_MMVQ_GROUP_WAITS];
    struct {
        float         * weights;
        int32_t       * ids;  // nullptr: the ids and weights only go to the slots
        const float   * bias; // nullptr: none
        int             slot0;
        int             slot_ids; // where the ids (plus one, the upper half) and weights go too; -1: nowhere
        int             n_used;
        float           clamp;
        float           scale;
        topk_moe_config config;
    } topk;
};

// slot0: the slots of the logits
static inline void ggml_cuda_mmvq_group_topk_args(mmvq_group_args & a, const ggml_cuda_mmvq_group_topk & topk, const int slot0) {
    a.topk.weights = topk.weights;
    a.topk.ids     = topk.ids;
    a.topk.bias    = topk.bias;
    a.topk.n_used  = topk.n_used;
    a.topk.clamp   = topk.clamp;
    a.topk.scale   = topk.scale;
    a.topk.slot0   = slot0;
    a.topk.slot_ids = -1;
    a.topk.config.use_sigmoid       = topk.sigmoid;
    a.topk.config.use_sqrt_softplus = !topk.sigmoid;
    a.topk.config.with_norm         = topk.with_norm;
    a.topk.config.norm_bias         = topk.norm_bias;
}

// The experts of the launch's router, as topk_moe_rank_cuda selects them (see there), in the 4 warps of a block: a warp ranks
//   the experts of n_experts/128 groups. A first pass ranks values it makes up while the rows are still summed: it brings the
//   code into this SM.
template <int n_experts>
struct mmvq_group_topk_smem {
    static constexpr int max_used = TOPK_MOE_RANK_MAX_USED;
    static constexpr int n_groups = n_experts/WARP_SIZE;
    int   ckey[n_groups][max_used]; // the candidates of a group, sorted
    int   key[n_groups*max_used];   // those not below the bound
    int   pos[n_groups*max_used];
    float wt[n_groups*max_used];
    int   sel[max_used];
    float sel_wt[max_used];
    int   bound[MMVQ_GROUP_NWARPS];
    int   cnt[WARP_SIZE];
};

template <int n_experts>
static __device__ __forceinline__ void mmvq_group_topk(const mmvq_group_args & a, mmvq_group_topk_smem<n_experts> & sm) {
    constexpr int max_used = TOPK_MOE_RANK_MAX_USED;
    constexpr int n_groups = n_experts/WARP_SIZE;
    constexpr int n_own    = n_groups/MMVQ_GROUP_NWARPS;
    static_assert(n_experts % (MMVQ_GROUP_NWARPS*WARP_SIZE) == 0 && n_groups <= WARP_SIZE, "whole groups for a warp");
    auto & s_ckey   = sm.ckey;
    auto & s_key    = sm.key;
    auto & s_pos    = sm.pos;
    auto & s_wt     = sm.wt;
    auto & s_sel    = sm.sel;
    auto & s_sel_wt = sm.sel_wt;
    auto & s_bound  = sm.bound;
    auto & s_cnt    = sm.cnt;

    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y;
    const int n_used = a.topk.n_used;
    // group q*4 + warp, so that the groups and their lanes are the experts in order
    const auto expert = [&](const int q) { return (q*MMVQ_GROUP_NWARPS + warp)*WARP_SIZE + lane; };
    float bias[n_own];
#pragma unroll
    for (int q = 0; q < n_own; ++q) {
        bias[q] = a.topk.bias != nullptr ? a.topk.bias[expert(q)] : 0.0f;
    }

#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const bool warm = pass == 0;
        float v[n_own];
#pragma unroll
        for (int q = 0; q < n_own; ++q) {
            v[q] = -(float) expert(q);
        }
        if (!warm) {
            unsigned long long * slots = a.slots + a.topk.slot0;
            if (!ggml_cuda_spin_until([&]() {
                    bool ready = true;
#pragma unroll
                    for (int q = 0; q < n_own; ++q) {
                        const unsigned long long s = mmvq_q8_1_slot_load(slots + expert(q));
                        v[q]  = __uint_as_float((unsigned int) s);
                        ready = ready && s >= MMVQ_Q8_1_SLOT_TAG;
                    }
                    return __all_sync(0xFFFFFFFF, ready);
                })) {
                ggml_cuda_spin_trap(GGML_CUDA_SPIN_SITE_ROUTER, -1, GGML_CUDA_SPIN_PEER_BLOCKS);
            }
#pragma unroll
            for (int q = 0; q < n_own; ++q) {
                mmvq_q8_1_slot_store(slots + expert(q), 0);
            }
        }
        if (a.topk.config.use_sigmoid) {
            sigmoid_warp_inplace<n_own, false>(v, n_experts, lane);
        } else {
            sqrt_softplus_warp_inplace<n_own, false>(v, n_experts, lane);
        }
        int kv[n_own];
        int r[n_own];
#pragma unroll
        for (int q = 0; q < n_own; ++q) {
            v[q] = __isnanf(v[q]) ? -FLT_MAX : v[q];
            float vs = v[q];
            if (a.topk.bias != nullptr) {
                vs = vs + bias[q];
                vs = __isnanf(vs) ? -FLT_MAX : vs;
            }
            kv[q] = topk_moe_rank_key(vs);
        }
        topk_moe_rank_in_warp_compact(kv, r, lane);
#pragma unroll
        for (int q = 0; q < n_own; ++q) {
            if (r[q] < max_used) {
                s_ckey[q*MMVQ_GROUP_NWARPS + warp][r[q]] = kv[q];
            }
        }
        __syncthreads();
        // warp w: the bound from the 2^w-th best of the groups
        int bound;
        {
            const int  k    = lane < n_groups ? s_ckey[lane][(1 << warp) - 1] : INT_MIN;
            const int  rk   = topk_moe_rank_in_warp_compact(k, lane);
            const int  c    = (n_used + (1 << warp) - 1) >> warp;
            const bool here = c <= n_groups && (1 << warp) <= n_used && rk == c - 1;
            const bool any  = __any_sync(0xFFFFFFFF, here);
            if (any ? here : lane == 0) {
                s_bound[warp] = any ? k : INT_MIN;
            }
            __syncthreads();
            bound = max(max(s_bound[0], s_bound[1]), max(s_bound[2], s_bound[3]));
        }
        bool left[n_own];
#pragma unroll
        for (int q = 0; q < n_own; ++q) {
            left[q] = r[q] < max_used && kv[q] >= bound;
            const int cnt = __popc(__ballot_sync(0xFFFFFFFF, left[q]));
            if (lane == 0) {
                s_cnt[q*MMVQ_GROUP_NWARPS + warp] = cnt;
            }
        }
        __syncthreads();
        // lane g reads the count of group g
        const int cg = lane < n_groups ? s_cnt[lane] : 0;
        const int n  = warp_reduce_sum(cg);
        int pos[n_own];
#pragma unroll
        for (int q = 0; q < n_own; ++q) {
            pos[q] = r[q] + warp_reduce_sum(lane < q*MMVQ_GROUP_NWARPS + warp ? cg : 0);
            if (left[q]) {
                s_key[pos[q]] = kv[q];
                s_pos[pos[q]] = expert(q);
                s_wt[pos[q]]  = v[q];
            }
        }
        __syncthreads();
        if (n <= WARP_SIZE) {
            if (warp == 0) {
                const int rk = topk_moe_rank_in_warp_compact(lane < n ? s_key[lane] : INT_MIN, lane);
                if (lane < n && rk < n_used) {
                    s_sel[rk]    = s_pos[lane];
                    s_sel_wt[rk] = s_wt[lane];
                }
            }
        } else {
            // ties, or a group with most of the picks
#pragma unroll
            for (int q = 0; q < n_own; ++q) {
                if (!left[q]) {
                    continue;
                }
                int g = 0;
#pragma unroll 1
                for (int o = 0; o < n; ++o) {
                    g += s_key[o] > kv[q] - (o < pos[q]);
                }
                if (g < n_used) {
                    s_sel[g]    = expert(q);
                    s_sel_wt[g] = v[q];
                }
            }
        }
        __syncthreads();
        if (warp == 0) {
            float w  = lane < n_used ? s_sel_wt[lane] : 0.0f;
            int   id = lane < n_used ? s_sel[lane] : 0;
            if (a.topk.config.with_norm) {
                // as topk_moe_rank_cuda
                float wt_sum = 0.0f;
#pragma unroll 4
                for (int k = 0; k < max_used; ++k) {
                    if (k < n_used && s_sel[k] % WARP_SIZE == lane) {
                        wt_sum += s_sel_wt[k];
                    }
                }
                wt_sum              = warp_reduce_sum(wt_sum);
                wt_sum              = max(wt_sum + a.topk.config.norm_bias, a.topk.clamp);
                const float inv_sum = 1.0f / wt_sum;
                w *= inv_sum;
            }
            if (!warm && lane < n_used) {
                w *= a.topk.scale;
                if (a.topk.slot_ids >= 0) {
                    mmvq_q8_1_slot_store(a.slots + a.topk.slot_ids + lane, (unsigned long long) (id + 1) << 32 | __float_as_uint(w));
                }
                if (a.topk.ids != nullptr) {
                    a.topk.ids[lane]     = id;
                    a.topk.weights[lane] = w;
                }
            }
        }
        __syncthreads();
    }
}

// A block that waits for 32 rows of a matrix, or of the two of a SWIGLU, and empties their slots
static __device__ __forceinline__ void mmvq_group_wait(const mmvq_group_args & a, const int w, const int g, const int lane) {
    const int  r   = g*QK8_1 + lane;
    const bool glu = a.wait_slot_b[w] >= 0;
    float v = 0.0f;
    if (g < a.wait_n[w]) {
        unsigned long long * slot_a = a.slots + a.wait_slot_a[w] + r;
        unsigned long long * slot_b = a.slots + a.wait_slot_b[w] + r;
        unsigned long long va = 0;
        unsigned long long vb = MMVQ_Q8_1_SLOT_TAG;
        if (!ggml_cuda_spin_until([&]() {
                va = mmvq_q8_1_slot_load(slot_a);
                if (glu) {
                    vb = mmvq_q8_1_slot_load(slot_b);
                }
                return __all_sync(0xFFFFFFFF, va >= MMVQ_Q8_1_SLOT_TAG && vb >= MMVQ_Q8_1_SLOT_TAG);
            })) {
            ggml_cuda_spin_trap(GGML_CUDA_SPIN_SITE_MMVQ_Q8, -1, GGML_CUDA_SPIN_PEER_BLOCKS);
        }
        v = __uint_as_float((unsigned int) va);
        mmvq_q8_1_slot_store(slot_a, 0);
        if (glu) {
            v = ggml_cuda_op_silu_single(v) * __uint_as_float((unsigned int) vb);
            a.wait_dst[w][r] = v;
            mmvq_q8_1_slot_store(slot_b, 0);
        }
    }
    if (a.wait_q8[w] != nullptr) {
        quantize_q8_1_lane(v, a.wait_q8[w] + g, lane);
    }
}

// The rows of an F32 matrix as mul_mat_vec_f sums them in a block of 256 threads with a pair of columns each: here a thread
//   loads two pairs at once and keeps the sums of two of those threads (parts of 16 lanes: neighbours there are one lane here)
template <int rows>
static __device__ __forceinline__ void mmvq_group_sum_f32(const float * x, const float * y, const int ncols, const int stride_row, float * tmp,
        float (*part)[2*MMVQ_GROUP_NWARPS]) {
    static_assert(2*MMVQ_GROUP_NWARPS*WARP_SIZE == 256, "the threads of mul_mat_vec_f");
    const int tid = WARP_SIZE*threadIdx.y + threadIdx.x;
    const float4 * x4 = (const float4 *) x;
    const float4 * y4 = (const float4 *) y;
    float s[rows][2] = {{ 0.0f }};
    for (int c = tid; c < ncols/4; c += MMVQ_GROUP_NWARPS*WARP_SIZE) {
        const float4 yv = y4[c];
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            const float4 xv = x4[i*(stride_row/4) + c];
            s[i][0] += xv.x*yv.x;
            s[i][0] += xv.y*yv.y;
            s[i][1] += xv.z*yv.z;
            s[i][1] += xv.w*yv.w;
        }
    }
#pragma unroll
    for (int i = 0; i < rows; ++i) {
        // the lanes 16, 8, 4 and 2 apart there, then the neighbours
#pragma unroll
        for (int o = WARP_SIZE/4; o > 0; o >>= 1) {
            s[i][0] += __shfl_xor_sync(0xFFFFFFFF, s[i][0], o);
            s[i][1] += __shfl_xor_sync(0xFFFFFFFF, s[i][1], o);
        }
        if (tid % (WARP_SIZE/2) == 0) {
            part[i][tid/(WARP_SIZE/2)] = s[i][0] + s[i][1];
        }
    }
    __syncthreads();
    if (tid < rows) {
        const float * p = part[tid];
        tmp[0] = ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));
    }
}

// wide: the q8_0 dot product of long rows, see mmvq_wide
template <ggml_type type, bool wide, int rows>
static __device__ __forceinline__ void mmvq_group_sum(const void * vx, const block_q8_1 * y, const int blocks_per_row,
        const int kbx_offset, const int stride_row_x, float * tmp) {
    static_assert(type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_1, "type");
    static_assert(ggml_cuda_type_traits<type>::qk == QK8_1, "a block of y per block of x");
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = type == GGML_TYPE_Q8_0 ? (wide ? VDR_Q8_0_Q8_1_MMVQ_WIDE : VDR_Q8_0_Q8_1_MMVQ) : type == GGML_TYPE_Q4_1 ? VDR_Q4_1_Q8_1_MMVQ : VDR_Q5_1_Q8_1_MMVQ;
    constexpr int blocks_per_iter = vdr*MMVQ_GROUP_NWARPS*WARP_SIZE/qi;
    const int tid = WARP_SIZE*threadIdx.y + threadIdx.x;
    const int kqs = vdr*(tid % (qi/vdr));
    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            const int k = kbx_offset + i*stride_row_x + kbx;
            if constexpr (type == GGML_TYPE_Q8_0 && wide) {
                tmp[i] += vec_dot_q8_0_q8_1_wide(vx, &y[kbx], k, kqs);
            } else if constexpr (type == GGML_TYPE_Q8_0) {
                tmp[i] += vec_dot_q8_0_q8_1(vx, &y[kbx], k, kqs);
            } else if constexpr (type == GGML_TYPE_Q4_1) {
                tmp[i] += vec_dot_q4_1_q8_1(vx, &y[kbx], k, kqs);
            } else {
                tmp[i] += vec_dot_q5_1_q8_1(vx, &y[kbx], k, kqs);
            }
        }
    }
}
