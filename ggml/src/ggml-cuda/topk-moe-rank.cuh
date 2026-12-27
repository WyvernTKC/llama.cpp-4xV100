#pragma once

#include "common-reduce.cuh"

#include <cfloat>
#include <climits>

// One row, elementwise gating (sigmoid or sqrt(softplus)) and many used experts: the expert selection of topk_moe_select by
//   ranks, the same experts in the same order and the same weights, bit for bit. The rounds of topk_moe_select search all
//   experts again for every pick (16 of 512: 12200 cycles, here 5500). Here a warp ranks its 32 experts among themselves (31 shuffles) and
//   sorts the best TOPK_MOE_RANK_MAX_USED of them, its candidates. A lower bound of the last pick then leaves only a few:
//   if the c-th largest of the r-th best of the groups is T and c*r >= n_used, at least n_used experts are not below T. The
//   candidates that are left, packed in the order of their groups, are ranked against each other.
// Keys and ties are those of mul_mat_vec_f_router_rank: an integer key orders as the float compares, and the lower expert
//   wins a tie, which here is the lower position, as equal keys of a group are sorted by expert.
#define TOPK_MOE_RANK_MAX_USED 16

// Where the rounds of topk_moe_select take longer (measured on Volta only). GGML_CUDA_NO_TOPK_RANK=1 keeps them
static inline bool ggml_cuda_topk_moe_rank_applies(const ggml_cuda_topk_moe_args & args, const int n_experts, const int n_used) {
    static const bool no_rank = getenv("GGML_CUDA_NO_TOPK_RANK") != nullptr;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return !no_rank && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA && cc < GGML_CUDA_CC_TURING && args.n_groups <= 1 &&
        (args.sigmoid || args.sqrt_softplus) && !args.delayed_softmax && (n_experts == 256 || n_experts == 384 || n_experts == 512) &&
        n_used >= (n_experts > 256 ? 6 : 8) && n_used <= TOPK_MOE_RANK_MAX_USED;
}

static __device__ __forceinline__ int topk_moe_rank_key(const float f) {
    const int b = __float_as_int(f);
    const int c = b == INT_MIN ? 0 : b;
    return c ^ ((c >> 31) & INT_MAX);
}

// the number of lanes whose key beats that of this lane, equal keys of lower lanes included
static __device__ __forceinline__ int topk_moe_rank_in_warp(const int kv, const int lane) {
    int th[5];
#pragma unroll
    for (int b = 0; b < 5; b++) {
        th[b] = kv - ((lane >> b) & 1);
    }
    int r[4] = { 0, 0, 0, 0 }; // four counts: the shuffles do not wait for the adds
#pragma unroll
    for (int j = 1; j < WARP_SIZE; j++) {
        const int msb = j >= 16 ? 4 : j >= 8 ? 3 : j >= 4 ? 2 : j >= 2 ? 1 : 0; // lane^j is below lane if this bit of lane is set
        r[j % 4] += __shfl_xor_sync(0xFFFFFFFF, kv, j) > th[msb];
    }
    return (r[0] + r[1]) + (r[2] + r[3]);
}

// topk_moe_rank_in_warp of n keys in a short loop. An instruction line that is not in the SM yet costs a few hundred cycles
//   next to the loads of a matvec, and the unrolled ranks are the most of what a selection inside such a launch fetches.
template <int n>
static __device__ __forceinline__ void topk_moe_rank_in_warp_compact(const int (&kv)[n], int (&r)[n], const int lane) {
    constexpr int step = n > 1 ? 2 : 4;
    static_assert(WARP_SIZE % step == 0, "whole steps");
    int c[n][step] = {}; // the shuffles do not wait for the adds
#pragma unroll 1
    for (int j = 0; j < WARP_SIZE; j += step) {
#pragma unroll
        for (int i = 0; i < step; ++i) {
            const int lower = (lane ^ (j + i)) < lane;
#pragma unroll
            for (int q = 0; q < n; ++q) {
                c[q][i] += __shfl_xor_sync(0xFFFFFFFF, kv[q], j + i) > kv[q] - lower;
            }
        }
    }
#pragma unroll
    for (int q = 0; q < n; ++q) {
        r[q] = 0;
#pragma unroll
        for (int i = 0; i < step; ++i) {
            r[q] += c[q][i];
        }
    }
}

static __device__ __forceinline__ int topk_moe_rank_in_warp_compact(const int kv, const int lane) {
    const int k[1] = { kv };
    int       r[1];
    topk_moe_rank_in_warp_compact(k, r, lane);
    return r[0];
}

template <int n_experts, bool has_bias>
static __global__ void __launch_bounds__(n_experts, 1) topk_moe_rank_cuda(const float * logits, float * weights, int32_t * ids,
        const float * bias, const int n_used, const float clamp_val, const float scale_val, const topk_moe_config config) {
    constexpr int max_used = TOPK_MOE_RANK_MAX_USED;
    constexpr int n_groups = n_experts/WARP_SIZE;
    static_assert(n_experts % (4*WARP_SIZE) == 0 && n_groups >= 5 && n_groups <= WARP_SIZE, "a warp per group, 5 of them for the bounds");
    __shared__ __align__(16) int s_key[n_experts];           // of the candidates left, INT_MIN after them
    __shared__ int               s_ckey[n_groups][max_used]; // of the candidates of a group, sorted
    __shared__ int               s_pos[n_experts];           // their experts
    __shared__ float             s_wt[n_experts];            // and weights
    __shared__ int               s_sel[max_used];            // the expert of a pick
    __shared__ float             s_sel_wt[max_used];
    __shared__ int               s_bound[n_groups];
    __shared__ __align__(16) int s_cnt[WARP_SIZE];

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    ggml_cuda_pdl_sync();
    float wt[1] = { logits[tid] };
    float b     = 0.0f;
    if constexpr (has_bias) {
        b = bias[tid];
    }
    s_key[tid] = INT_MIN;
    if (tid < WARP_SIZE) {
        s_cnt[tid] = 0;
    }
    if (config.use_sigmoid) {
        sigmoid_warp_inplace<1, false>(wt, n_experts, tid);
    } else {
        sqrt_softplus_warp_inplace<1, false>(wt, n_experts, tid);
    }
    const float v = __isnanf(wt[0]) ? -FLT_MAX : wt[0];
    float vs = v;
    if constexpr (has_bias) {
        vs = v + b;
        vs = __isnanf(vs) ? -FLT_MAX : vs;
    }
    const int kv = topk_moe_rank_key(vs);

    // the same code ranks the experts of a group, in warp q the 2^q-th best of the groups, and in warp 0 the candidates left
    //   (their positions as lanes): it is cold in the instruction cache only once
    int  r     = 0;
    int  k     = kv;
    int  pos   = 0;
    int  n     = 0;
    bool left  = false;
#pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int rp = pass == 0 || warp < (pass == 1 ? 5 : 1) ? topk_moe_rank_in_warp(k, lane) : 0;
        if (pass == 0) {
            r = rp;
            if (r < max_used) {
                s_ckey[warp][r] = kv;
            }
            __syncthreads();
            k = warp < 5 && lane < n_groups ? s_ckey[lane][(1 << warp) - 1] : INT_MIN;
        } else if (pass == 1) {
            if (warp < 5) {
                const int  c    = (n_used + (1 << warp) - 1) >> warp;
                const bool here = c <= n_groups && (1 << warp) <= n_used && rp == c - 1;
                const bool any  = __any_sync(0xFFFFFFFF, here);
                if (any ? here : lane == 0) {
                    s_bound[warp] = any ? k : INT_MIN;
                }
            }
            __syncthreads();
            int bound = s_bound[0];
#pragma unroll
            for (int q = 1; q < 5; ++q) {
                bound = max(bound, s_bound[q]);
            }
            left = r < max_used && kv >= bound;
            const int cnt = __popc(__ballot_sync(0xFFFFFFFF, left));
            if (lane == 0) {
                s_cnt[warp] = cnt;
            }
            __syncthreads();
            // lane g reads the count of group g
            const int c = s_cnt[lane];
            pos = r + warp_reduce_sum(lane < warp ? c : 0);
            n   = warp_reduce_sum(c);
            if (left) {
                s_key[pos] = kv;
                s_pos[pos] = tid;
                s_wt[pos]  = v;
            }
            __syncthreads();
            if (n > WARP_SIZE) {
                break;
            }
            k = s_key[lane];
        } else if (warp == 0 && lane < n && rp < n_used) {
            s_sel[rp]    = s_pos[lane];
            s_sel_wt[rp] = s_wt[lane];
        }
    }
    // ties, or a group with most of the picks
    if (n > WARP_SIZE && left) {
        int g = 0;
#pragma unroll 1
        for (int o = 0; o < n; o += 4) {
            const int4 q = *(const int4 *) &s_key[o];
            g += (q.x > kv - (o + 0 < pos)) + (q.y > kv - (o + 1 < pos)) + (q.z > kv - (o + 2 < pos)) + (q.w > kv - (o + 3 < pos));
        }
        if (g < n_used) {
            s_sel[g]    = tid;
            s_sel_wt[g] = v;
        }
    }
    __syncthreads();
    if (warp > 0) {
        return;
    }

    float w = lane < n_used ? s_sel_wt[lane] : 0.0f;
    if (lane < n_used) {
        ids[lane] = s_sel[lane];
    }
    if (config.with_norm) {
        // a lane sums the weights of the experts it owns in topk_moe_select, in the order they are picked
        float wt_sum = 0.0f;
#pragma unroll 16
        for (int k = 0; k < max_used; ++k) {
            if (k < n_used && s_sel[k] % WARP_SIZE == lane) {
                wt_sum += s_sel_wt[k];
            }
        }
        wt_sum              = warp_reduce_sum(wt_sum);
        wt_sum              = max(wt_sum + config.norm_bias, clamp_val);
        const float inv_sum = 1.0f / wt_sum;
        w *= inv_sum;
    }
    if (lane < n_used) {
        weights[lane] = w * scale_val;
    }
}
