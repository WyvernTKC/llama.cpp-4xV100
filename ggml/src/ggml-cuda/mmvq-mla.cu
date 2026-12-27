#include "common-context.cuh"
#include "common-launch.cuh"
#include "allreduce-p2p.cuh"
#include "convert.cuh"
#include "mmvq-chain-kernel.cuh"
#include "mmvq-mla.cuh"
#include "rope-mla.cuh"

#include <algorithm>

GGML_CUDA_SPIN_SETTER(mmvq_mla)

// The values of an attention at one token and its output projection, gated by sigmoid(gate) in between (MLA: a matvec per head), as
//   one launch: the blocks of the output load their rows while the others still sum the values, which go from stage to stage as in
//   mmvq-chain.cu. The sums are those of mul_mat_vec_q for the K at hand
struct mmvq_value_out_args {
    const void       * v;
    const block_q8_1 * y;
    const float      * gate; // nullptr: none
    const void       * out;
    block_q8_1         * q8;
    unsigned long long * slots;
    unsigned int       * flags; // the groups of 32 values that are done, the blocks of the output that are
    int      type_v, type_out;
    int      nb_v;     // blocks of a row of v
    int      rows_v;   // rows of a head
    uint32_t stride_row_v, stride_head_v, stride_head_y, stride_row_out; // blocks
    uint32_t end_v, end_q8;
    int      n_groups; // of 32 values
    int      n_out;    // blocks of the output
    int      zero;     // see mmvq_chain_ahead_paced
    bool     wide_out;
};

#define MMVQ_VALUE_ROWS 8  // a warp or two sum them
#define MMVQ_VALUE_OUT_ROWS 4

template <ggml_type type>
static __device__ __forceinline__ void mmvq_value_rows(const mmvq_value_out_args & a, const uint32_t b, float (*s)[MMVQ_VALUE_ROWS][WARP_SIZE]) {
    constexpr int rows      = MMVQ_VALUE_ROWS;
    constexpr int per_block = ggml_cuda_type_traits<type>::qi/mmvq_chain_vdr<type, false>();
    constexpr int warps     = 16*per_block/WARP_SIZE; // up to 16 blocks a row
    constexpr int teams     = MMVQ_GROUP_NWARPS/warps;
    const int lane = threadIdx.x;
    const int team = threadIdx.y/warps;
    const int row  = (b*teams + team)*rows;
    if (row >= a.n_groups*QK8_1) {
        return;
    }
    const int tid  = (threadIdx.y % warps)*WARP_SIZE + lane;
    const int kqs  = mmvq_chain_vdr<type, false>()*(tid % per_block);
    const int kb   = tid/per_block;
    const int head = row/a.rows_v;
    const bool  first = threadIdx.y % warps == 0;
    const float g     = first && lane < rows && a.gate != nullptr ? a.gate[row + lane] : 0.0f;
    float t[rows] = { 0.0f };
    if (kb < a.nb_v) {
        const int k = head*a.stride_head_v + (row - head*a.rows_v)*a.stride_row_v + kb;
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            t[i] += mmvq_chain_dot<type, false>(a.v, a.y + head*a.stride_head_y + kb, k + i*a.stride_row_v, kqs);
        }
    }
    if constexpr (warps > 1) {
        static_assert(warps == 2, "one other warp");
        if (!first) {
#pragma unroll
            for (int i = 0; i < rows; ++i) {
                s[team][i][lane] = t[i];
            }
        }
        __syncthreads();
        if (!first) {
            return;
        }
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            t[i] += s[team][i][lane];
        }
    }
#pragma unroll
    for (int i = 0; i < rows; ++i) {
        float v = warp_reduce_sum(t[i]);
        if (lane == i) {
            if (a.gate != nullptr) {
                v = v*ggml_cuda_op_sigmoid_single(g);
            }
            mmvq_q8_1_slot_store(a.slots + row + i, MMVQ_Q8_1_SLOT_TAG | __float_as_uint(v));
        }
    }
}

template <bool ar>
static __global__ void __launch_bounds__(MMVQ_GROUP_NWARPS*WARP_SIZE) mul_mat_vec_q_value_out(const mmvq_value_out_args a, float * __restrict__ dst,
        const ggml_cuda_ar_fold_args fold) {
    constexpr int rows = MMVQ_VALUE_OUT_ROWS;
    __shared__ union {
        float v[MMVQ_GROUP_NWARPS/2][MMVQ_VALUE_ROWS][WARP_SIZE];
        float out[MMVQ_GROUP_NWARPS - 1][MMVQ_VALUE_OUT_ROWS][WARP_SIZE];
    } sm;
    const int lane = threadIdx.x;
    if (blockIdx.x < a.end_v) {
        if (a.type_v == GGML_TYPE_Q8_0) {
            mmvq_value_rows<GGML_TYPE_Q8_0>(a, blockIdx.x, sm.v);
        } else if (a.type_v == GGML_TYPE_Q4_1) {
            mmvq_value_rows<GGML_TYPE_Q4_1>(a, blockIdx.x, sm.v);
        } else {
            mmvq_value_rows<GGML_TYPE_Q5_1>(a, blockIdx.x, sm.v);
        }
        return;
    }
    if (blockIdx.x < a.end_q8) {
        const int j = (blockIdx.x - a.end_v)*MMVQ_GROUP_NWARPS + threadIdx.y;
        if (j < a.n_groups) {
            mmvq_chain_q8(a.slots + j*QK8_1 + lane, nullptr, a.q8 + j);
            mmvq_chain_flag_add(a.flags);
        }
        return;
    }
    const int row0   = rows*(blockIdx.x - a.end_q8);
    const int stride = a.stride_row_out;
    [[maybe_unused]] uint32_t seq = 0;
    if constexpr (ar) {
        if (threadIdx.y == 0 && lane < rows/2) {
            seq = ggml_cuda_ar_seq(fold, row0/4 + lane/2);
        }
    }
    int w[rows][MMVQ_CHAIN_X_INTS];
    mmvq_chain_ahead_paced<rows>(a.type_out, a.wide_out, w, a.out, a.n_groups, row0*stride, stride, a.zero);
    if (threadIdx.y == 0 && lane == 0) {
        mmvq_chain_flag_poll(a.flags, a.n_groups);
    }
    __syncthreads();
    float t[rows] = { 0.0f };
    mmvq_chain_ahead<rows, true>(a.type_out, a.wide_out, w, a.out, a.q8, a.n_groups, row0*stride, stride, t);
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            sm.out[threadIdx.y - 1][i][lane] = t[i];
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
            t[i] += sm.out[l][i][lane];
        }
        t[i] = warp_reduce_sum(t[i]);
    }
    if constexpr (ar) {
#pragma unroll
        for (int l = 0; l < rows/2; ++l) {
            if (lane == l) {
                const int r = row0 + 2*l;
                ggml_cuda_ar_fold_push(fold, seq, r/4, (r/2) % 2, t[2*l], t[2*l + 1]);
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            if (lane == i) {
                dst[row0 + i] = t[i];
            }
        }
    }
    if (lane == 0 && atomicAdd(a.flags + 1, 1u) == (unsigned int) a.n_out - 1) {
        ((volatile unsigned int *) a.flags)[0] = 0;
        ((volatile unsigned int *) a.flags)[1] = 0;
    }
}

size_t ggml_cuda_mmvq_value_out_work(const ggml_cuda_mmvq_values & v) {
    return mmvq_chain_q8_bytes(v.nrows*v.n_head);
}

bool ggml_cuda_mmvq_value_out_ok(const ggml_cuda_mmvq_values & v, const ggml_cuda_mmvq_sum_part & out, const int64_t nrows) {
    const int64_t n = v.nrows*v.n_head;
    return ggml_cuda_mmvq_group_device_ok() && ggml_cuda_mmvq_group_type(v.type) && ggml_cuda_mmvq_group_type(out.type) && v.ncols % QK8_1 == 0 && v.ncols > 256 && v.ncols <= 512 &&
        v.nrows % (MMVQ_GROUP_NWARPS*MMVQ_VALUE_ROWS) == 0 && n == out.ncols && n > MMVQ_GROUP_WIDE_MIN_K && n <= QK8_1*(GGML_CUDA_Q8_1_GROUP_COUNT - 1) &&
        nrows % MMVQ_VALUE_OUT_ROWS == 0 && v.stride_row % ggml_type_size(v.type) == 0 && v.stride_head % ggml_type_size(v.type) == 0 &&
        out.stride_row_x % ggml_type_size(out.type) == 0;
}

void ggml_cuda_mmvq_value_out(const ggml_cuda_mmvq_values & v, const block_q8_1 * y, const int64_t stride_head_y, const float * gate,
        const ggml_cuda_mmvq_sum_part & out, const int64_t nrows, float * dst, const ggml_cuda_ar_fold_args * fold, void * work, unsigned int * flags,
        cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_mmvq_value_out_ok(v, out, nrows));
    const int64_t n = v.nrows*v.n_head;
    mmvq_value_out_args a = {};
    a.v     = v.x;
    a.y     = y;
    a.gate  = gate;
    a.out   = out.x;
    a.q8    = (block_q8_1 *) work;
    a.slots = (unsigned long long *) (flags + GGML_CUDA_Q8_1_SLOTS);
    a.flags = (unsigned int *) (a.slots + QK8_1*(GGML_CUDA_Q8_1_GROUP_COUNT - 1));
    a.type_v         = v.type;
    a.type_out       = out.type;
    a.nb_v           = v.ncols/QK8_1;
    a.rows_v         = v.nrows;
    a.stride_row_v   = v.stride_row/ggml_type_size(v.type);
    a.stride_head_v  = v.stride_head/ggml_type_size(v.type);
    a.stride_head_y  = stride_head_y;
    a.stride_row_out = out.stride_row_x/ggml_type_size(out.type);
    a.n_groups       = n/QK8_1;
    a.n_out          = nrows/MMVQ_VALUE_OUT_ROWS;
    a.wide_out       = true;
    // q8_0 rows take two warps
    const int rows_block = MMVQ_VALUE_ROWS*(v.type == GGML_TYPE_Q8_0 ? MMVQ_GROUP_NWARPS/2 : MMVQ_GROUP_NWARPS);
    a.end_v  = n/rows_block;
    a.end_q8 = a.end_v + (a.n_groups + MMVQ_GROUP_NWARPS - 1)/MMVQ_GROUP_NWARPS;
    const auto launch = [&](auto kernel) {
        kernel<<<a.end_q8 + a.n_out, dim3(WARP_SIZE, MMVQ_GROUP_NWARPS, 1), 0, stream>>>(a, dst, fold != nullptr ? *fold : ggml_cuda_ar_fold_args{});
    };
    fold != nullptr ? launch(mul_mat_vec_q_value_out<true>) : launch(mul_mat_vec_q_value_out<false>);
    CUDA_CHECK(cudaGetLastError());
}

// The start of an attention of MLA at one token as one launch: the down projections of the query and of the latent cache row,
//   with a gate that reads the same input, then
//     query:     RMS norm times its weight, the up projection, the absorbed keys (a matvec per head) and the rope part rotated
//     cache row: RMS norm of the latent times its weight, the rope part rotated
//   Apart these are launches that wait for each other, each too short to keep the memory busy. Here the blocks that wait have
//   their weights loaded when the values come, and the rows of the gate, which nothing here waits for, fill the time. They also
//   go once through their arithmetic with other values before they wait: the first pass over a piece of code on an SM fetches it,
//   which took up to 4 us a stage. The rows go from stage to stage as in mmvq-chain.cu, the values are those of the launches apart.
enum mmvq_mla_stage {
    MMVQ_MLA_QUERY_DOWN,
    MMVQ_MLA_QUERY_NORM, // and its q8_1 copy
    MMVQ_MLA_QUERY_UP,
    MMVQ_MLA_NOPE_Q8,    // the q8_1 copy of the part of a head that is not rotated
    MMVQ_MLA_NOPE_UP,    // the absorbed keys
    MMVQ_MLA_QUERY_ROPE,
    MMVQ_MLA_CACHE_DOWN,
    MMVQ_MLA_CACHE_ROW,  // norm, rope and the store to the cache
    MMVQ_MLA_GATE,
};

#define MMVQ_MLA_SEGMENTS 11
// The blocks of the gate that go before those of the absorbed keys, so that the memory has work until the values these wait for
//   are there: at 8 blocks per SM the waiting ones would else be all that is resident
#define MMVQ_MLA_FILL 128
#define MMVQ_MLA_FILL_FIRST 768 // and before the blocks that wait for the query, while it is normed

#define MMVQ_MLA_DOWN_ROWS 4 // of a block
#define MMVQ_MLA_UP_ROWS   4 // of a team of warps, or of lanes
#define MMVQ_MLA_MAX_COLS  1024 // of a norm

struct mmvq_mla_args {
    // the blocks: a segment has those of a stage, or a part of them from block first on
    uint32_t end[MMVQ_MLA_SEGMENTS]; // the first block past it
    uint32_t first[MMVQ_MLA_SEGMENTS];
    uint8_t  stage[MMVQ_MLA_SEGMENTS];
    uint32_t n_up; // blocks of the up projection
    int      zero; // see mmvq_chain_ahead_paced
    const void * down[3]; // of the query, the cache row and the gate
    int          down_type[3];
    uint32_t     down_stride[3]; // blocks
    const block_q8_1 * y;
    int          nb_y;
    float      * gate;
    unsigned long long * slots;
    int          slot_cache, slot_up;
    // the query: how many blocks that read the norm are done, and per head those of the absorbed keys, each past the units they
    //   wait for; the last one empties the counter
    unsigned int * flags;
    const float * q_weight;
    float         q_eps;
    int           n_q;
    float       * q_dst; // nullptr: only the q8_1 copy
    block_q8_1  * q8_q;
    const void  * up, * keys;
    int           up_type, keys_type;
    uint32_t      up_stride, keys_stride_row, keys_stride_head;
    block_q8_1  * q8_nope;
    int           n_head, n_head_dim, nb_nope, n_keys;
    int           nope_stride; // blocks of q8_nope from one head to the next
    float       * query;
    int           query_stride;
    bool          has_scale;
    float         scale;
    mla_rope_params q_rope;
    // the cache row
    const float   * c_weight;
    float           c_eps;
    int             n_c;
    bool            c_has_scale;
    float           c_scale;
    mla_rope_params c_rope;
    void          * cache;
    const int64_t * cache_idx;
    int64_t         cache_stride;
    bool            cache_f16;
};

union mmvq_mla_smem {
    float rows[MMVQ_GROUP_NWARPS - 1][MMVQ_MLA_DOWN_ROWS][WARP_SIZE];
    float sums[WARP_SIZE];
};

// this thread's slots p[i], once all of the warp hold a row, empty again
template <int n>
static __device__ __forceinline__ void mmvq_mla_slots_take(unsigned long long * const * p, float * v) {
    unsigned long long s[n];
    if (!ggml_cuda_spin_until([&]() {
            bool ready = true;
#pragma unroll
            for (int i = 0; i < n; ++i) {
                s[i]  = p[i] != nullptr ? mmvq_q8_1_slot_load(p[i]) : MMVQ_Q8_1_SLOT_TAG;
                ready = ready && s[i] >= MMVQ_Q8_1_SLOT_TAG;
            }
            return __all_sync(0xFFFFFFFF, ready);
        })) {
        ggml_cuda_spin_trap(GGML_CUDA_SPIN_SITE_MMVQ_CHAIN, -1, GGML_CUDA_SPIN_PEER_BLOCKS);
    }
#pragma unroll
    for (int i = 0; i < n; ++i) {
        v[i] = __uint_as_float((unsigned int) s[i]);
        if (p[i] != nullptr) {
            mmvq_q8_1_slot_store(p[i], 0);
        }
    }
}

// a block that has read what it waited for: the last of n_blocks empties the counter, on which the n_units it waited for are too
static __device__ __forceinline__ void mmvq_mla_flag_done(unsigned int * p, const unsigned int n_units, const unsigned int n_blocks) {
    if (atomicAdd(p, 1u) == n_units + n_blocks - 1) {
        *(volatile unsigned int *) p = 0;
    }
}

// the sums of 4 rows from row0 on in the lanes of the first warp; wide: see mmvq_group_sum
template <bool wide>
static __device__ __forceinline__ bool mmvq_mla_sums(const void * x, const int type, const int stride, const block_q8_1 * y, const int nb, const int row0,
        float * t, float (*s)[MMVQ_MLA_DOWN_ROWS][WARP_SIZE]) {
    constexpr int rows = MMVQ_MLA_DOWN_ROWS;
#pragma unroll
    for (int i = 0; i < rows; ++i) {
        t[i] = 0.0f;
    }
    switch (type) {
        case GGML_TYPE_Q8_0: mmvq_group_sum<GGML_TYPE_Q8_0, wide, rows>(x, y, nb, row0*stride, stride, t); break;
        case GGML_TYPE_Q4_1: mmvq_group_sum<GGML_TYPE_Q4_1, wide, rows>(x, y, nb, row0*stride, stride, t); break;
        default:             mmvq_group_sum<GGML_TYPE_Q5_1, wide, rows>(x, y, nb, row0*stride, stride, t); break;
    }
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            s[threadIdx.y - 1][i][threadIdx.x] = t[i];
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return false;
    }
#pragma unroll
    for (int i = 0; i < rows; ++i) {
#pragma unroll
        for (int l = 0; l < MMVQ_GROUP_NWARPS - 1; ++l) {
            t[i] += s[l][i][threadIdx.x];
        }
        t[i] = warp_reduce_sum(t[i]);
    }
    return true;
}

// 4 rows of a down projection, to the slots or to dst
static __device__ __forceinline__ void mmvq_mla_down(const void * x, const int type, const int stride, const block_q8_1 * y, const int nb, const uint32_t b,
        unsigned long long * slots, float * dst, float (*s)[MMVQ_MLA_DOWN_ROWS][WARP_SIZE]) {
    const int row = MMVQ_MLA_DOWN_ROWS*b + threadIdx.x;
    float t[MMVQ_MLA_DOWN_ROWS];
    if (!mmvq_mla_sums<true>(x, type, stride, y, nb, MMVQ_MLA_DOWN_ROWS*b, t, s)) {
        return;
    }
#pragma unroll
    for (int i = 0; i < MMVQ_MLA_DOWN_ROWS; ++i) {
        if (threadIdx.x == i) {
            if (slots != nullptr) {
                mmvq_q8_1_slot_store(slots + row, MMVQ_Q8_1_SLOT_TAG | __float_as_uint(t[i]));
            } else {
                dst[row] = t[i];
            }
        }
    }
}

// rms_norm_mul_q8_f32 of the query: a warp has the columns of 8 of its warps
static __device__ __forceinline__ void mmvq_mla_query_norm(const mmvq_mla_args & a, mmvq_mla_smem & sm) {
    constexpr int n = MMVQ_MLA_MAX_COLS/(MMVQ_GROUP_NWARPS*WARP_SIZE);
    const int lane = threadIdx.x;
    unsigned long long * p[n];
    float w[n];
#pragma unroll
    for (int i = 0; i < n; ++i) {
        const int  c  = (i*MMVQ_GROUP_NWARPS + threadIdx.y)*WARP_SIZE + lane;
        const bool in = c < a.n_q;
        p[i] = in ? a.slots + c : nullptr;
        w[i] = in ? a.q_weight[c] : 0.0f;
    }
    // what the first pass writes, the second one writes over
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        float v[n];
        if (pass > 0) {
            mmvq_mla_slots_take<n>(p, v);
        } else {
#pragma unroll
            for (int i = 0; i < n; ++i) {
                v[i] = w[i];
            }
        }
#pragma unroll
        for (int i = 0; i < n; ++i) {
            const float s = warp_reduce_sum(p[i] != nullptr ? v[i]*v[i] : 0.0f);
            if (lane == 0) {
                sm.sums[i*MMVQ_GROUP_NWARPS + threadIdx.y] = s;
            }
        }
        __syncthreads();
        const float mean  = warp_reduce_sum(sm.sums[lane]) / a.n_q;
        const float scale = rsqrtf(mean + a.q_eps);
#pragma unroll
        for (int i = 0; i < n; ++i) {
            const int g = i*MMVQ_GROUP_NWARPS + threadIdx.y;
            if (g < a.n_q/QK8_1) {
                const float u = scale * v[i] * w[i];
                if (a.q_dst != nullptr) {
                    a.q_dst[g*QK8_1 + lane] = u;
                }
                quantize_q8_1_lane(u, a.q8_q + g, lane);
            }
        }
        __syncthreads();
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.y == 0 && lane == 0) {
        atomicAdd(a.flags, 1u);
    }
}

// 4 rows of the query per team of warps, which holds a row of 32 blocks
template <ggml_type type>
static __device__ __forceinline__ void mmvq_mla_query_up(const mmvq_mla_args & a, const uint32_t b, mmvq_mla_smem & sm) {
    constexpr int rows      = MMVQ_MLA_UP_ROWS;
    constexpr int per_block = ggml_cuda_type_traits<type>::qi/mmvq_chain_vdr<type, false>();
    constexpr int warps     = MMVQ_MLA_MAX_COLS/QK8_1*per_block/WARP_SIZE;
    constexpr int teams     = MMVQ_GROUP_NWARPS/warps;
    static_assert(warps == 2 || warps == 4, "one or two teams");
    const int lane  = threadIdx.x;
    const int team  = threadIdx.y/warps;
    const int row0  = (b*teams + team)*rows;
    const int tid   = (threadIdx.y % warps)*WARP_SIZE + lane;
    const int kqs   = mmvq_chain_vdr<type, false>()*(tid % per_block);
    const int kb    = tid/per_block;
    const bool in   = kb < a.n_q/QK8_1;
    int w[rows][MMVQ_CHAIN_X_INTS];
    if (in) {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            mmvq_chain_x_load<type, false>(w[i], a.up, (row0 + i)*a.up_stride + kb + (i > 0 ? w[i - 1][0] & a.zero : 0), kqs);
        }
    }
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        if (pass > 0 && threadIdx.y == 0 && lane == 0) {
            mmvq_chain_flag_poll(a.flags, 1);
        }
        __syncthreads();
        float t[rows] = { 0.0f };
        if (in) {
#pragma unroll
            for (int i = 0; i < rows; ++i) {
                t[i] += mmvq_chain_x_dot<type, false>(w[i], a.up, (pass > 0 ? a.q8_q : a.y) + kb, (row0 + i)*a.up_stride + kb, kqs);
            }
        }
        const int r = threadIdx.y % warps;
        // the shared memory: warp r > 0 of a team
        float (*s)[WARP_SIZE] = sm.rows[teams == 1 ? (r > 0 ? r - 1 : 0) : team];
        if (r > 0) {
#pragma unroll
            for (int i = 0; i < rows; ++i) {
                s[i][lane] = t[i];
            }
        }
        __syncthreads();
        if (r > 0) {
            continue;
        }
#pragma unroll
        for (int i = 0; i < rows; ++i) {
#pragma unroll
            for (int l = 0; l < warps - 1; ++l) {
                t[i] += sm.rows[teams == 1 ? l : team][i][lane];
            }
            const float sum = warp_reduce_sum(t[i]);
            if (pass > 0 && lane == i) {
                mmvq_q8_1_slot_store(a.slots + a.slot_up + row0 + i, MMVQ_Q8_1_SLOT_TAG | __float_as_uint(sum));
            }
        }
    }
    if (threadIdx.y == 0 && lane == 0) {
        mmvq_mla_flag_done(a.flags, 1, a.n_up);
    }
}

// the lanes of a row of the absorbed keys, up to 8 blocks
template <ggml_type type> static constexpr __host__ __device__ int mmvq_mla_keys_lanes() {
    return type == GGML_TYPE_Q8_0 ? WARP_SIZE : WARP_SIZE/2;
}

template <ggml_type type>
static __device__ __forceinline__ void mmvq_mla_nope_up(const mmvq_mla_args & a, const uint32_t b) {
    constexpr int rows      = MMVQ_MLA_UP_ROWS;
    constexpr int per_block = ggml_cuda_type_traits<type>::qi/mmvq_chain_vdr<type, false>();
    constexpr int lanes     = mmvq_mla_keys_lanes<type>();
    constexpr int teams     = MMVQ_GROUP_NWARPS*WARP_SIZE/lanes;
    static_assert(lanes == 8*per_block, "8 blocks");
    const int tid  = threadIdx.y*WARP_SIZE + threadIdx.x;
    const int lane = tid % lanes;
    const int n    = b*teams*rows;
    const int head = n/a.n_keys;
    const int row0 = n - head*a.n_keys + tid/lanes*rows;
    const int kqs  = mmvq_chain_vdr<type, false>()*(lane % per_block);
    const int kb   = lane/per_block;
    const int k    = head*a.keys_stride_head + row0*a.keys_stride_row + kb;
    int w[rows][MMVQ_CHAIN_X_INTS];
    if (kb < a.nb_nope) {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            mmvq_chain_x_load<type, false>(w[i], a.keys, k + i*a.keys_stride_row + (i > 0 ? w[i - 1][0] & a.zero : 0), kqs);
        }
    }
    unsigned int * flag = a.flags + 1 + head;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        if (pass > 0 && tid == 0) {
            mmvq_chain_flag_poll(flag, a.nb_nope);
        }
        __syncthreads();
        float t[rows] = { 0.0f };
        if (kb < a.nb_nope) {
#pragma unroll
            for (int i = 0; i < rows; ++i) {
                t[i] += mmvq_chain_x_dot<type, false>(w[i], a.keys, (pass > 0 ? a.q8_nope + head*a.nope_stride : a.y) + kb, k + i*a.keys_stride_row, kqs);
            }
        }
        float * dst = a.query + head*a.query_stride + row0;
#pragma unroll
        for (int i = 0; i < rows; ++i) {
#pragma unroll
            for (int o = lanes/2; o > 0; o >>= 1) {
                t[i] += __shfl_xor_sync(0xFFFFFFFF, t[i], o);
            }
            if (pass > 0 && lane == i) {
                dst[i] = a.has_scale ? a.scale * t[i] : t[i];
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        mmvq_mla_flag_done(flag, a.nb_nope, a.n_keys/(teams*rows));
    }
}

template <bool mrope>
static __device__ __forceinline__ void mmvq_mla_query_rope(const mmvq_mla_args & a, const int head) {
    if (head >= a.n_head) {
        return;
    }
    const int  i0 = 2*threadIdx.x;
    const bool in = i0 < a.q_rope.n_dims;
    int ix0 = 0, ix1 = 0, is0 = 0, is1 = 0;
    float cos_theta = 0.0f, sin_theta = 0.0f;
    if (in) {
        mla_rope_columns(i0, a.q_rope, ix0, ix1, is0, is1);
        mla_rope_angle<mrope>(i0, 0, a.q_rope, cos_theta, sin_theta);
    }
    unsigned long long * slots = a.slots + a.slot_up + head*a.n_head_dim + a.nb_nope*QK8_1;
    unsigned long long * p[2]  = { in ? slots + is0 : nullptr, in ? slots + is1 : nullptr };
    float x[2];
    mmvq_mla_slots_take<2>(p, x);
    if (in) {
        float y0, y1;
        mla_rope_rotate(x[0], x[1], cos_theta, sin_theta, y0, y1);
        float * dst = a.query + head*a.query_stride + a.n_keys;
        dst[ix0] = a.has_scale ? a.scale * y0 : y0;
        dst[ix1] = a.has_scale ? a.scale * y1 : y1;
    }
}

// mla_kv_row_block: a thread has the columns of two of its 256
template <bool mrope>
static __device__ __forceinline__ void mmvq_mla_cache_row(const mmvq_mla_args & a, mmvq_mla_smem & sm) {
    constexpr int nt = MMVQ_GROUP_NWARPS*WARP_SIZE;
    constexpr int n  = MMVQ_MLA_MAX_COLS/nt;
    const int tid = threadIdx.y*WARP_SIZE + threadIdx.x;
    unsigned long long * slots = a.slots + a.slot_cache;
    unsigned long long * p[n];
    float w[n];
#pragma unroll
    for (int i = 0; i < n; ++i) {
        const int  c  = i*nt + tid;
        const bool in = c < a.n_c;
        p[i] = in ? slots + c : nullptr;
        w[i] = in ? a.c_weight[c] : 0.0f;
    }
    const int  i0 = 2*tid;
    const bool in = i0 < a.c_rope.n_dims;
    int ix0 = 0, ix1 = 0, is0 = 0, is1 = 0;
    float cos_theta = 0.0f, sin_theta = 0.0f;
    if (in) {
        mla_rope_columns(i0, a.c_rope, ix0, ix1, is0, is1);
        mla_rope_angle<mrope>(i0, 0, a.c_rope, cos_theta, sin_theta);
    }
    const int64_t row = a.cache_idx[0]*a.cache_stride;
    const auto store = [&](const int c, const float v) {
        if (a.cache_f16) {
            ((half *) a.cache)[row + c] = ggml_cuda_cast<half>(v);
        } else {
            ((float *) a.cache)[row + c] = v;
        }
    };
    unsigned long long * q[2] = { in ? slots + a.n_c + is0 : nullptr, in ? slots + a.n_c + is1 : nullptr };
    float x[2];
    mmvq_mla_slots_take<2>(q, x);
    if (in) {
        float y0, y1;
        mla_rope_rotate(x[0], x[1], cos_theta, sin_theta, y0, y1);
        store(a.n_c + ix0, y0);
        store(a.n_c + ix1, y1);
    }
    float v[n];
    mmvq_mla_slots_take<n>(p, v);
    float tmp[2] = { 0.0f };
#pragma unroll
    for (int i = 0; i < n; ++i) {
        if (p[i] != nullptr) {
            tmp[i % 2] += v[i]*v[i];
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        tmp[j] = warp_reduce_sum(tmp[j]);
        if (threadIdx.x == 0) {
            sm.sums[j*MMVQ_GROUP_NWARPS + threadIdx.y] = tmp[j];
        }
    }
    __syncthreads();
    const float mean  = warp_reduce_sum(threadIdx.x < 2*MMVQ_GROUP_NWARPS ? sm.sums[threadIdx.x] : 0.0f) / a.n_c;
    const float scale = rsqrtf(mean + a.c_eps);
#pragma unroll
    for (int i = 0; i < n; ++i) {
        if (p[i] != nullptr) {
            float u = scale * v[i] * w[i];
            if (a.c_has_scale) {
                u = a.c_scale * u;
            }
            store(i*nt + tid, u);
        }
    }
}

template <bool mrope>
static __global__ void __launch_bounds__(MMVQ_GROUP_NWARPS*WARP_SIZE) mul_mat_vec_q_mla_front(const mmvq_mla_args a) {
    __shared__ mmvq_mla_smem sm;
    int q = 0;
    while (blockIdx.x >= a.end[q]) {
        ++q;
    }
    const uint32_t b = blockIdx.x - (q > 0 ? a.end[q - 1] : 0) + a.first[q];
    const int      j = b*MMVQ_GROUP_NWARPS + threadIdx.y; // of the stages of a warp a unit
    switch (a.stage[q]) {
        case MMVQ_MLA_QUERY_DOWN: mmvq_mla_down(a.down[0], a.down_type[0], a.down_stride[0], a.y, a.nb_y, b, a.slots, nullptr, sm.rows); break;
        case MMVQ_MLA_QUERY_NORM: mmvq_mla_query_norm(a, sm); break;
        case MMVQ_MLA_QUERY_UP:
            switch (a.up_type) {
                case GGML_TYPE_Q8_0: mmvq_mla_query_up<GGML_TYPE_Q8_0>(a, b, sm); break;
                case GGML_TYPE_Q4_1: mmvq_mla_query_up<GGML_TYPE_Q4_1>(a, b, sm); break;
                default:             mmvq_mla_query_up<GGML_TYPE_Q5_1>(a, b, sm); break;
            }
            break;
        case MMVQ_MLA_NOPE_Q8:
            if (j < a.n_head*a.nb_nope) {
                const int head = j/a.nb_nope;
                const int kb   = j - head*a.nb_nope;
                mmvq_chain_q8(a.slots + a.slot_up + head*a.n_head_dim + kb*QK8_1 + threadIdx.x, nullptr, a.q8_nope + head*a.nope_stride + kb);
                mmvq_chain_flag_add(a.flags + 1 + head);
            }
            break;
        case MMVQ_MLA_NOPE_UP:
            switch (a.keys_type) {
                case GGML_TYPE_Q8_0: mmvq_mla_nope_up<GGML_TYPE_Q8_0>(a, b); break;
                case GGML_TYPE_Q4_1: mmvq_mla_nope_up<GGML_TYPE_Q4_1>(a, b); break;
                default:             mmvq_mla_nope_up<GGML_TYPE_Q5_1>(a, b); break;
            }
            break;
        case MMVQ_MLA_QUERY_ROPE: mmvq_mla_query_rope<mrope>(a, j); break;
        case MMVQ_MLA_CACHE_DOWN: mmvq_mla_down(a.down[1], a.down_type[1], a.down_stride[1], a.y, a.nb_y, b, a.slots + a.slot_cache, nullptr, sm.rows); break;
        case MMVQ_MLA_CACHE_ROW:  mmvq_mla_cache_row<mrope>(a, sm); break;
        default:                  mmvq_mla_down(a.down[2], a.down_type[2], a.down_stride[2], a.y, a.nb_y, b, nullptr, a.gate, sm.rows); break;
    }
}

static int64_t mmvq_mla_keys_rows(const ggml_type type) {
    return MMVQ_GROUP_NWARPS*WARP_SIZE/(type == GGML_TYPE_Q8_0 ? mmvq_mla_keys_lanes<GGML_TYPE_Q8_0>() : mmvq_mla_keys_lanes<GGML_TYPE_Q5_1>())*MMVQ_MLA_UP_ROWS;
}

static int64_t mmvq_mla_query_rows(const ggml_type type) {
    return MMVQ_MLA_UP_ROWS*(type == GGML_TYPE_Q8_0 ? 1 : 2);
}

size_t ggml_cuda_mmvq_mla_front_work(const ggml_cuda_mmvq_mla_front_args & f) {
    return mmvq_chain_q8_bytes(f.n_q) + f.n_head*mmvq_chain_q8_stride(f.n_nope/QK8_1)*sizeof(block_q8_1);
}

bool ggml_cuda_mmvq_mla_front_ok(const ggml_cuda_mmvq_mla_front_args & f) {
    const auto mat_ok = [](const ggml_cuda_mmvq_group_mat & m, const int64_t rows) {
        return ggml_cuda_mmvq_group_type(m.type) && m.stride_row_x % ggml_type_size(m.type) == 0 && m.nrows % rows == 0;
    };
    const int64_t n_rope = f.n_head_dim - f.n_nope;
    // the sums of the down projections are those of the wide q8_0 dot product, the others those of the plain one
    return ggml_cuda_mmvq_group_device_ok() && f.ncols % QK8_1 == 0 && f.ncols > MMVQ_GROUP_WIDE_MIN_K && mat_ok(f.query_down, MMVQ_MLA_DOWN_ROWS) && mat_ok(f.cache_down, MMVQ_MLA_DOWN_ROWS) &&
        (f.gate.x == nullptr || mat_ok(f.gate, MMVQ_MLA_DOWN_ROWS)) && mat_ok(f.query_up, mmvq_mla_query_rows(f.query_up.type)) &&
        mat_ok(f.keys, mmvq_mla_keys_rows(f.keys.type)) && f.keys_stride_head % ggml_type_size(f.keys.type) == 0 &&
        f.query_down.nrows == f.n_q && f.n_q % QK8_1 == 0 && f.n_q <= MMVQ_MLA_MAX_COLS && f.query_up.nrows == f.n_head*f.n_head_dim &&
        f.n_nope % QK8_1 == 0 && f.n_nope > 0 && f.n_nope <= 8*QK8_1 && n_rope > 0 && n_rope <= 2*WARP_SIZE && f.q_rope->ne[0] == n_rope &&
        f.n_c % QK8_1 == 0 && f.n_c <= MMVQ_MLA_MAX_COLS && f.cache_down.nrows == f.n_c + f.c_rope->ne[0] && f.c_rope->ne[0] <= 2*MMVQ_GROUP_NWARPS*WARP_SIZE &&
        (f.cache_type == GGML_TYPE_F16 || f.cache_type == GGML_TYPE_F32) &&
        ((ggml_get_op_params_i32(f.q_rope, 2) ^ ggml_get_op_params_i32(f.c_rope, 2)) & GGML_ROPE_TYPE_MROPE) == 0 && f.n_head < 2*QK8_1 &&
        f.query_down.nrows + f.cache_down.nrows + f.query_up.nrows <= QK8_1*(GGML_CUDA_Q8_1_GROUP_COUNT - 1);
}

void ggml_cuda_mmvq_mla_front(const ggml_cuda_mmvq_mla_front_args & f, const block_q8_1 * y, block_q8_1 * q8, void * work, unsigned int * flags, cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_mmvq_mla_front_ok(f));
    mmvq_mla_args a = {};
    const ggml_cuda_mmvq_group_mat * down[3] = { &f.query_down, &f.cache_down, &f.gate };
    for (int m = 0; m < 3; ++m) {
        a.down[m]        = down[m]->x;
        a.down_type[m]   = down[m]->type;
        a.down_stride[m] = down[m]->x != nullptr ? down[m]->stride_row_x/ggml_type_size(down[m]->type) : 0;
    }
    a.y     = y;
    a.nb_y  = f.ncols/QK8_1;
    a.gate  = f.gate.dst;
    a.slots = (unsigned long long *) (flags + GGML_CUDA_Q8_1_SLOTS);
    a.flags = (unsigned int *) (a.slots + QK8_1*(GGML_CUDA_Q8_1_GROUP_COUNT - 1));
    a.slot_cache = f.query_down.nrows;
    a.slot_up    = a.slot_cache + f.cache_down.nrows;

    a.q_weight = f.q_weight;
    a.q_eps    = f.q_eps;
    a.n_q      = f.n_q;
    a.q_dst    = f.q_dst;
    a.q8_q     = q8 != nullptr ? q8 : (block_q8_1 *) work;
    a.q8_nope  = (block_q8_1 *) ((char *) work + mmvq_chain_q8_bytes(f.n_q));
    a.up        = f.query_up.x;
    a.up_type   = f.query_up.type;
    a.up_stride = f.query_up.stride_row_x/ggml_type_size(f.query_up.type);
    a.keys      = f.keys.x;
    a.keys_type = f.keys.type;
    a.keys_stride_row  = f.keys.stride_row_x/ggml_type_size(f.keys.type);
    a.keys_stride_head = f.keys_stride_head/ggml_type_size(f.keys.type);
    a.n_head       = f.n_head;
    a.n_head_dim   = f.n_head_dim;
    a.nb_nope      = f.n_nope/QK8_1;
    a.nope_stride  = mmvq_chain_q8_stride(a.nb_nope);
    a.n_keys       = f.keys.nrows;
    a.query        = f.query;
    a.query_stride = f.query_stride;
    a.has_scale    = f.has_scale;
    a.scale        = f.scale;
    a.q_rope       = mla_rope_params_of(f.q_rope);
    a.q_rope.pairs_src = f.q_pairs;

    a.c_weight     = f.c_weight;
    a.c_eps        = f.c_eps;
    a.n_c          = f.n_c;
    a.c_has_scale  = f.c_has_scale;
    a.c_scale      = f.c_scale;
    a.c_rope       = mla_rope_params_of(f.c_rope);
    a.c_rope.pairs_src = f.c_pairs;
    a.cache        = f.cache;
    a.cache_idx    = f.cache_idx;
    a.cache_stride = f.cache_stride/ggml_type_size(f.cache_type);
    a.cache_f16    = f.cache_type == GGML_TYPE_F16;

    const auto quads = [](const int64_t n) { return (n + MMVQ_GROUP_NWARPS - 1)/MMVQ_GROUP_NWARPS; };
    uint32_t n     = 0;
    int      n_seg = 0;
    const auto add = [&](const mmvq_mla_stage stage, const int64_t n_blocks, const uint32_t first = 0) {
        if (n_blocks > 0) {
            GGML_ASSERT(n_seg < MMVQ_MLA_SEGMENTS);
            n += n_blocks;
            a.end[n_seg]     = n;
            a.first[n_seg]   = first;
            a.stage[n_seg++] = stage;
        }
    };
    const int64_t n_gate = f.gate.x != nullptr ? f.gate.nrows/MMVQ_MLA_DOWN_ROWS : 0;
    const int64_t n_first = std::min<int64_t>(n_gate, MMVQ_MLA_FILL_FIRST);
    const int64_t n_fill  = std::min<int64_t>(n_gate - n_first, MMVQ_MLA_FILL);
    a.n_up = f.query_up.nrows/mmvq_mla_query_rows(f.query_up.type);
    // a block comes after those it waits for
    add(MMVQ_MLA_QUERY_DOWN, f.query_down.nrows/MMVQ_MLA_DOWN_ROWS);
    add(MMVQ_MLA_QUERY_NORM, 1);
    add(MMVQ_MLA_CACHE_DOWN, f.cache_down.nrows/MMVQ_MLA_DOWN_ROWS);
    add(MMVQ_MLA_GATE,       n_first);
    add(MMVQ_MLA_QUERY_UP,   a.n_up);
    add(MMVQ_MLA_NOPE_Q8,    quads(f.n_head*a.nb_nope));
    add(MMVQ_MLA_GATE,       n_fill, n_first);
    add(MMVQ_MLA_NOPE_UP,    f.n_head*f.keys.nrows/mmvq_mla_keys_rows(f.keys.type));
    add(MMVQ_MLA_QUERY_ROPE, quads(f.n_head));
    add(MMVQ_MLA_CACHE_ROW,  1);
    add(MMVQ_MLA_GATE,       n_gate - n_first - n_fill, n_first + n_fill);
    const auto launch = [&](auto kernel) {
        kernel<<<n, dim3(WARP_SIZE, MMVQ_GROUP_NWARPS, 1), 0, stream>>>(a);
    };
    a.q_rope.is_mrope ? launch(mul_mat_vec_q_mla_front<true>) : launch(mul_mat_vec_q_mla_front<false>);
    CUDA_CHECK(cudaGetLastError());
}

// The rows of a pooled indexer at one token as one launch: the key of the token, its norm and the rows of the value and the gate of the
//   pools that go to the cache, the query (with its rope part rotated) and the weights of its heads. Apart these are 11 launches of
//   up to 3072 columns by a few rows, none of which fills the device. Only the cache row has stages: its blocks wait for the key with
//   their weights loaded, and have gone through their code once (see above).
struct mmvq_index_args {
    uint32_t end_key, end_cache, end_weights; // the first block past each stage, the query has the others
    unsigned long long * slots; // the key
    unsigned int       * flags; // how many blocks have read it
    const block_q8_1 * y;
    const float      * yf;
    int                ncols;
    const void * key;
    int          key_type;
    uint32_t     key_stride; // blocks
    const float * k_weight;
    float         k_eps;
    int           n_k;
    const void * row[2];
    int          row_type[2];
    uint32_t     row_stride[2];
    void          * cache;
    const int64_t * cache_idx;
    int64_t         cache_stride;
    bool            cache_f16;
    const float * w;
    int           w_stride; // values
    float         w_scale, w_bias;
    float       * w_dst;
    const block_q8_1 * y_q;
    int                nb_q;
    const void * up;
    int          up_type;
    uint32_t     up_stride;
    int          n_head_dim, n_nope;
    float      * query;
    int64_t      query_stride;
    mla_rope_params rope;
};

#define MMVQ_INDEX_ROW_LANES   16 // of a row of up to 4 blocks
#define MMVQ_INDEX_ROW_ROWS    8  // of these lanes
#define MMVQ_INDEX_CACHE_ROWS  (MMVQ_GROUP_NWARPS*WARP_SIZE/MMVQ_INDEX_ROW_LANES*MMVQ_INDEX_ROW_ROWS) // of a block
#define MMVQ_INDEX_WEIGHT_ROWS 2

union mmvq_index_smem {
    float rows[MMVQ_GROUP_NWARPS - 1][MMVQ_MLA_DOWN_ROWS][WARP_SIZE];
    float part[MMVQ_INDEX_WEIGHT_ROWS][2*MMVQ_GROUP_NWARPS];
    struct {
        block_q8_1 q8[MMVQ_GROUP_NWARPS];
        float      sums[MMVQ_GROUP_NWARPS];
        bool       last;
    } cache;
};

// 64 values of the cache row
template <ggml_type type>
static __device__ __forceinline__ void mmvq_index_cache(const mmvq_index_args & a, const int row0, const int m, mmvq_index_smem & smem) {
    constexpr int rows      = MMVQ_INDEX_ROW_ROWS;
    constexpr int lanes     = MMVQ_INDEX_ROW_LANES;
    constexpr int per_block = ggml_cuda_type_traits<type>::qi/mmvq_chain_vdr<type, false>();
    static_assert(lanes >= MMVQ_GROUP_NWARPS*per_block, "a row of 4 blocks");
    auto & sm = smem.cache;
    const int  lane = threadIdx.x;
    const int  tid  = threadIdx.y*WARP_SIZE + lane;
    const int  l    = tid % lanes;
    const int  kqs  = mmvq_chain_vdr<type, false>()*(l % per_block);
    const int  kb   = l/per_block;
    const int  k    = (row0 - m*a.n_k + tid/lanes*rows)*a.row_stride[m] + kb;
    const bool in   = tid < a.n_k; // the thread has a column of the key
    int w[rows][MMVQ_CHAIN_X_INTS];
    if (kb < a.n_k/QK8_1) {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            mmvq_chain_x_load<type, false>(w[i], a.row[m], k + i*a.row_stride[m], kqs);
        }
    }
    const float   kw  = in ? a.k_weight[tid] : 0.0f;
    const int64_t col = a.cache_idx[0]*a.cache_stride + row0 + tid/lanes*rows + l;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        float v = kw;
        if (pass > 0) {
            unsigned long long s = MMVQ_Q8_1_SLOT_TAG;
            if (!ggml_cuda_spin_until([&]() {
                    s = in ? mmvq_q8_1_slot_load(a.slots + tid) : MMVQ_Q8_1_SLOT_TAG;
                    return __all_sync(0xFFFFFFFF, s >= MMVQ_Q8_1_SLOT_TAG);
                })) {
                ggml_cuda_spin_trap(GGML_CUDA_SPIN_SITE_MMVQ_CHAIN, -1, GGML_CUDA_SPIN_PEER_BLOCKS);
            }
            v = __uint_as_float((unsigned int) s);
        }
        // rms_norm_f32<256>
        const float sum = warp_reduce_sum(in ? v*v : 0.0f);
        if (lane == 0) {
            sm.sums[threadIdx.y] = sum;
        }
        __syncthreads();
        const float mean  = warp_reduce_sum(lane < MMVQ_GROUP_NWARPS ? sm.sums[lane] : 0.0f) / a.n_k;
        const float scale = rsqrtf(mean + a.k_eps);
        quantize_q8_1_lane(in ? scale * v * kw : 0.0f, sm.q8 + threadIdx.y, lane);
        __syncthreads();
        float t[rows] = { 0.0f };
        if (kb < a.n_k/QK8_1) {
#pragma unroll
            for (int i = 0; i < rows; ++i) {
                t[i] += mmvq_chain_x_dot<type, false>(w[i], a.row[m], sm.q8 + kb, k + i*a.row_stride[m], kqs);
            }
        }
#pragma unroll
        for (int i = 0; i < rows; ++i) {
#pragma unroll
            for (int o = lanes/2; o > 0; o >>= 1) {
                t[i] += __shfl_xor_sync(0xFFFFFFFF, t[i], o);
            }
            if (pass > 0 && l == i) {
                if (a.cache_f16) {
                    ((half *) a.cache)[col] = ggml_cuda_cast<half>(t[i]);
                } else {
                    ((float *) a.cache)[col] = t[i];
                }
            }
        }
        __syncthreads();
    }
    // the last block that has read the key empties its slots
    if (tid == 0) {
        sm.last = atomicAdd(a.flags, 1u) == (unsigned int) (2*a.n_k/MMVQ_INDEX_CACHE_ROWS - 1);
    }
    __syncthreads();
    if (sm.last) {
        if (in) {
            mmvq_q8_1_slot_store(a.slots + tid, 0);
        }
        if (tid == 0) {
            *(volatile unsigned int *) a.flags = 0;
        }
    }
}

static __device__ __forceinline__ void mmvq_index_weights(const mmvq_index_args & a, const uint32_t b, mmvq_index_smem & sm) {
    constexpr int rows = MMVQ_INDEX_WEIGHT_ROWS;
    const int row0 = rows*b;
    float t[1] = { 0.0f };
    mmvq_group_sum_f32<rows>(a.w + (size_t) row0*a.w_stride, a.yf, a.ncols, a.w_stride, t, sm.part);
    if (threadIdx.y == 0 && threadIdx.x < rows) {
        a.w_dst[row0 + threadIdx.x] = a.w_scale * t[0] + a.w_bias;
    }
}

// two pairs of rows of a head
template <bool mrope>
static __device__ __forceinline__ void mmvq_index_query(const mmvq_index_args & a, const uint32_t b, mmvq_index_smem & sm) {
    constexpr int rows = MMVQ_MLA_DOWN_ROWS;
    const int  row0 = rows*b;
    const int  head = row0/a.n_head_dim;
    const int  p    = threadIdx.x;
    const int  c    = row0 - head*a.n_head_dim + 2*p;
    const bool out  = threadIdx.y == 0 && p < rows/2;
    const bool rot  = out && c >= a.n_nope;
    int   ix0 = c, ix1 = c + 1, is0 = 0, is1 = 0;
    float cos_theta = 0.0f, sin_theta = 0.0f;
    if (rot) {
        mla_rope_columns(c - a.n_nope, a.rope, ix0, ix1, is0, is1);
        mla_rope_angle<mrope>(c - a.n_nope, 0, a.rope, cos_theta, sin_theta);
        ix0 += a.n_nope;
        ix1 += a.n_nope;
    }
    float t[rows];
    if (!mmvq_mla_sums<false>(a.up, a.up_type, a.up_stride, a.y_q, a.nb_q, row0, t, sm.rows) || !out) {
        return;
    }
    float x0 = p == 0 ? t[0] : t[2];
    float x1 = p == 0 ? t[1] : t[3];
    if (rot) {
        float y0, y1;
        mla_rope_rotate(x0, x1, cos_theta, sin_theta, y0, y1);
        x0 = y0;
        x1 = y1;
    }
    float * dst = a.query + head*a.query_stride;
    dst[ix0] = x0;
    dst[ix1] = x1;
}

template <bool mrope>
static __global__ void __launch_bounds__(MMVQ_GROUP_NWARPS*WARP_SIZE) mul_mat_vec_q_index_rows(const mmvq_index_args a) {
    __shared__ mmvq_index_smem sm;
    const uint32_t b = blockIdx.x;
    if (b < a.end_key) {
        mmvq_mla_down(a.key, a.key_type, a.key_stride, a.y, a.ncols/QK8_1, b, a.slots, nullptr, sm.rows);
    } else if (b < a.end_cache) {
        const int row0 = (b - a.end_key)*MMVQ_INDEX_CACHE_ROWS;
        const int m    = row0 >= a.n_k;
        switch (a.row_type[m]) {
            case GGML_TYPE_Q8_0: mmvq_index_cache<GGML_TYPE_Q8_0>(a, row0, m, sm); break;
            case GGML_TYPE_Q4_1: mmvq_index_cache<GGML_TYPE_Q4_1>(a, row0, m, sm); break;
            default:             mmvq_index_cache<GGML_TYPE_Q5_1>(a, row0, m, sm); break;
        }
    } else if (b < a.end_weights) {
        mmvq_index_weights(a, b - a.end_cache, sm);
    } else {
        mmvq_index_query<mrope>(a, b - a.end_weights, sm);
    }
}

bool ggml_cuda_mmvq_index_ok(const ggml_cuda_mmvq_index_args & f) {
    const auto mat_ok = [](const ggml_cuda_mmvq_group_mat & m, const int64_t rows) {
        return ggml_cuda_mmvq_group_type(m.type) && m.stride_row_x % ggml_type_size(m.type) == 0 && m.nrows % rows == 0;
    };
    const ggml_cuda_mmvq_group_mat mats[2] = { f.key, f.weights };
    const int mode = f.rope != nullptr ? ggml_get_op_params_i32(f.rope, 2) : 0;
    // the sums over the input are those of the wide q8_0 dot product, the others those of the plain one, see ggml_cuda_mmvq_group_ok
    return ggml_cuda_mmvq_group_ok(mats, f.rope != nullptr ? 2 : 1, f.ncols) && f.key.type != GGML_TYPE_F32 &&
        f.key.nrows == f.n_k && f.n_k % MMVQ_INDEX_CACHE_ROWS == 0 && f.n_k <= MMVQ_GROUP_NWARPS*QK8_1 && mat_ok(f.row[0], 1) && mat_ok(f.row[1], 1) &&
        f.row[0].nrows == f.n_k && f.row[1].nrows == f.n_k && (f.cache_type == GGML_TYPE_F16 || f.cache_type == GGML_TYPE_F32) &&
        (f.rope == nullptr || (f.weights.type == GGML_TYPE_F32 && mat_ok(f.query_up, MMVQ_MLA_DOWN_ROWS) && f.n_q % QK8_1 == 0 && f.n_q > 512 && f.n_q <= MMVQ_GROUP_WIDE_MIN_K &&
        f.n_head_dim % MMVQ_MLA_DOWN_ROWS == 0 && f.n_nope % MMVQ_MLA_DOWN_ROWS == 0 && f.n_nope + f.rope->ne[0] == f.n_head_dim &&
        f.query_up.nrows % f.n_head_dim == 0 &&
        // the two of a pair are next to each other
        (f.pairs || (mode & (GGML_ROPE_TYPE_NEOX | GGML_ROPE_TYPE_MROPE)) == 0)));
}

void ggml_cuda_mmvq_index_rows(const ggml_cuda_mmvq_index_args & f, const block_q8_1 * y, const float * yf, const block_q8_1 * y_q, unsigned int * flags,
        cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_mmvq_index_ok(f));
    mmvq_index_args a = {};
    a.slots = (unsigned long long *) (flags + GGML_CUDA_Q8_1_SLOTS);
    a.flags = (unsigned int *) (a.slots + QK8_1*(GGML_CUDA_Q8_1_GROUP_COUNT - 1));
    a.y     = y;
    a.yf    = yf;
    a.ncols = f.ncols;
    a.key        = f.key.x;
    a.key_type   = f.key.type;
    a.key_stride = f.key.stride_row_x/ggml_type_size(f.key.type);
    a.k_weight   = f.k_weight;
    a.k_eps      = f.k_eps;
    a.n_k        = f.n_k;
    for (int m = 0; m < 2; ++m) {
        a.row[m]        = f.row[m].x;
        a.row_type[m]   = f.row[m].type;
        a.row_stride[m] = f.row[m].stride_row_x/ggml_type_size(f.row[m].type);
    }
    a.cache        = f.cache;
    a.cache_idx    = f.cache_idx;
    a.cache_stride = f.cache_stride/ggml_type_size(f.cache_type);
    a.cache_f16    = f.cache_type == GGML_TYPE_F16;
    a.w        = (const float *) f.weights.x;
    a.w_stride = f.weights.stride_row_x/sizeof(float);
    a.w_scale  = f.w_scale;
    a.w_bias   = f.w_bias;
    a.w_dst    = f.weights.dst;
    a.y_q       = y_q;
    a.nb_q      = f.n_q/QK8_1;
    a.up        = f.query_up.x;
    a.up_type   = f.query_up.type;
    a.up_stride = f.query_up.stride_row_x/ggml_type_size(f.query_up.type);
    a.n_head_dim   = f.n_head_dim;
    a.n_nope       = f.n_nope;
    a.query        = f.query;
    a.query_stride = f.query_stride;
    if (f.rope != nullptr) {
        a.rope           = mla_rope_params_of(f.rope);
        a.rope.pairs_src = f.pairs;
    }

    a.end_key     = f.n_k/MMVQ_MLA_DOWN_ROWS;
    a.end_cache   = a.end_key + 2*f.n_k/MMVQ_INDEX_CACHE_ROWS;
    a.end_weights = a.end_cache + f.weights.nrows/MMVQ_INDEX_WEIGHT_ROWS;
    const auto launch = [&](auto kernel) {
        kernel<<<a.end_weights + f.query_up.nrows/MMVQ_MLA_DOWN_ROWS, dim3(WARP_SIZE, MMVQ_GROUP_NWARPS, 1), 0, stream>>>(a);
    };
    a.rope.is_mrope ? launch(mul_mat_vec_q_index_rows<true>) : launch(mul_mat_vec_q_index_rows<false>);
    CUDA_CHECK(cudaGetLastError());
}
