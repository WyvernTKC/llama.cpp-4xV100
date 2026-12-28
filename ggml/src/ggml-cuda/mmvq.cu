#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "mmvq.cuh"
#include "mmvq-chain.cuh"
#include "mmvq-mla.cuh"
#include "mmvq-group.cuh"
#include "mmvq-q8.cuh"
#include "mmvq-ring.cuh"
#include "allreduce-p2p.cuh"
#include "quantize.cuh"
#include "spin.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <type_traits>

GGML_CUDA_SPIN_SETTER(mmvq)

// The tokens from which mul_mat_vec_q8_0_ring is faster: its time stays the same for 4 to 8, that of mul_mat_vec_q grows. An output matrix takes
//   several launches of the ring kernel (gemma-4-31B, 65536 rows per device: +5% at 5 tokens, +3% at 6, -4% at 7).
#define MMVQ_RING_MIN_COLS       5
#define MMVQ_RING_MIN_COLS_PARTS 7

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

// q3_K, 32-lane warps, mul_mat_vec_q_moe (2-8 tokens) only: the loop gives both 16-lane groups of a warp the same trip count,
//   and the 16 lanes of a block decode its 16 scales together, one each, then fetch the 4 they need with shuffles. Elsewhere
//   the per-lane 3-int decode of vec_dot_q3_K_q8_1 is faster (V100: 1 token 6-11%, dense 2-4 tokens up to 11%)
static constexpr __device__ bool mmvq_coop(ggml_type type) {
    return type == GGML_TYPE_Q3_K && ggml_cuda_get_physical_warp_size() == 32;
}

struct mmvq_q3_K_scales {
    int sc[QR3_K];
};

// all 32 lanes of the warp must call it, with iqs == threadIdx.x % 16 and the same block in each 16 lanes
static __device__ __forceinline__ mmvq_q3_K_scales mmvq_q3_K_coop_scales(const block_q3_K * bq3_K, const int iqs) {
    const int sc_low  = (bq3_K->scales[iqs % (QK_K/32)] >> (4*(iqs / (QK_K/32)))) & 0xF;
    const int sc_high = ((bq3_K->scales[(QK_K/32) + iqs % (QK_K/64)] >> (2*(iqs / (QK_K/64)))) & 3) << 4;
    const int my_sc   = (sc_low | sc_high) - 32;

    const int scale_offset = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1/2);
    const int src_lane = (threadIdx.x & 16) + scale_offset;

    mmvq_q3_K_scales s;
#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        s.sc[i] = __shfl_sync(0xFFFFFFFF, my_sc, src_lane + 2*i);
    }
    return s;
}

// vec_dot_q3_K_q8_1 with the scales of mmvq_q3_K_coop_scales. Not active: returns 0. The scale d3 is zeroed, not the result,
//   so that the caller's add contracts to the same FFMA as in the plain kernel
template <bool offset_dp4a>
static __device__ __forceinline__ float vec_dot_q3_K_q8_1_sc(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs,
    const mmvq_q3_K_scales & s, const bool active) {

    const block_q3_K * bq3_K = (const block_q3_K *) vbq + kbx;

    const int bq8_offset = QR3_K * (iqs / (QI3_K/2));

    const float d3 = active ? (float) bq3_K->d : 0.0f;

    const int vl = get_int_b2(bq3_K->qs, iqs);
    const int vh = get_int_b2(bq3_K->hmask, iqs % (QI3_K/2)) >> bq8_offset;

    float sumf = 0.0f;

#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        const int u  = get_int_b4(bq8_1[bq8_offset + i].qs, iqs % QI8_1);
        const float d8 = __low2float(bq8_1[bq8_offset + i].ds);

        const int vil = (vl >> (2*i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;

        int sumi;
        if constexpr (offset_dp4a) {
            sumi = ggml_cuda_dp4a(vil | vih, u, 0);
            sumi = ggml_cuda_dp4a(0xFCFCFCFC, u, sumi);
        } else {
            sumi = ggml_cuda_dp4a(__vsub4(vil | vih, 0x04040404), u, 0);
        }

        sumf += d8 * (sumi * s.sc[i]);
    }

    return d3 * sumf;
}

// The IQ grid types, whose vec dots can apply the signs of a grid entry as a second dp4a (vec_dot_iq*_q8_1_sign_dp4a, see
//   iq_sign_masks) where __vcmpne4 / __vsub4 cost about ten emulated integer instructions per int; the sums are the same.
//   The mmvq kernels take it unless GGML_CUDA_NO_IQ_SIGN_DP4A is set, mul_mat_vec_q up to mmvq_sign_dp4a_max_cols. CUDA
//   only, measured on V100 (4096 x 14336, one token: 4-6% faster).
// With it the MoE kernel, mul_mat_vec_q at one column and the short kernel (IQ2_XXS, IQ3_XXS) copy the codebook (1-8 KiB)
//   to shared memory first (mmvq_iq_grid_shared): the gathers of a warp then skip the L1. V100, one token: 4096 x 14336 6-13% faster, the
//   DS4.1 experts 1-8%; the DS4.1 experts at 4 and 8 tokens: IQ3_XXS 9%, IQ2_XS 20%.
static constexpr __host__ __device__ bool mmvq_sign_dp4a_type(ggml_type type) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(type);
    return false;
#else
    switch (type) {
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
            return true;
        default:
            return false;
    }
#endif
}

// mul_mat_vec_q reuses a thread's decoded weights for its ncols_dst columns, and sign_dp4a costs a second dp4a per column:
//   it pays up to 4 columns (V100, 4096 x 14336: 2 columns -4%, 4 -1%, 5 +1%, 8 +4%). The MoE and short kernels decode
//   per token and take it at any count.
static constexpr int mmvq_sign_dp4a_max_cols = 4;

// the codebook of a grid IQ type: element type, entries and the table in global memory
template <ggml_type type> struct mmvq_iq_grid { using T = uint32_t; static constexpr int n = 1; };
template <> struct mmvq_iq_grid<GGML_TYPE_IQ2_XXS> {
    using T = uint64_t; static constexpr int n =  256; static __device__ const T * table() { return iq2xxs_grid; } };
template <> struct mmvq_iq_grid<GGML_TYPE_IQ2_XS>  {
    using T = uint64_t; static constexpr int n =  512; static __device__ const T * table() { return iq2xs_grid; } };
template <> struct mmvq_iq_grid<GGML_TYPE_IQ2_S>   {
    using T = uint64_t; static constexpr int n = 1024; static __device__ const T * table() { return iq2s_grid; } };
template <> struct mmvq_iq_grid<GGML_TYPE_IQ3_XXS> {
    using T = uint32_t; static constexpr int n =  256; static __device__ const T * table() { return iq3xxs_grid; } };
template <> struct mmvq_iq_grid<GGML_TYPE_IQ3_S>   {
    using T = uint32_t; static constexpr int n =  512; static __device__ const T * table() { return iq3s_grid; } };

// the sign_dp4a vec dot of a grid IQ type reading its codebook from grid
template <ggml_type type>
static __device__ __forceinline__ float vec_dot_iq_sign_dp4a(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs,
        const typename mmvq_iq_grid<type>::T * grid) {
    if constexpr (type == GGML_TYPE_IQ2_XXS) {
        return vec_dot_iq2_xxs_q8_1_sign_dp4a(vbq, bq8_1, kbx, iqs, grid);
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        return vec_dot_iq2_xs_q8_1_sign_dp4a(vbq, bq8_1, kbx, iqs, grid);
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        return vec_dot_iq2_s_q8_1_sign_dp4a(vbq, bq8_1, kbx, iqs, grid);
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        return vec_dot_iq3_xxs_q8_1_sign_dp4a(vbq, bq8_1, kbx, iqs, grid);
    } else {
        static_assert(type == GGML_TYPE_IQ3_S, "a grid IQ type");
        return vec_dot_iq3_s_q8_1_sign_dp4a(vbq, bq8_1, kbx, iqs, grid);
    }
}

// the copy of the codebook in shared memory of the block's kernel, see mmvq_iq_grid_load
template <ggml_type type>
static __device__ __forceinline__ typename mmvq_iq_grid<type>::T * mmvq_iq_grid_shared() {
    __shared__ typename mmvq_iq_grid<type>::T grid_s[mmvq_iq_grid<type>::n];
    return grid_s;
}

// every thread of a block of nthreads copies its part of the codebook to mmvq_iq_grid_shared, then waits for the others
template <ggml_type type, int nthreads>
static __device__ __forceinline__ void mmvq_iq_grid_load(const int tid) {
    constexpr int n = mmvq_iq_grid<type>::n;
    typename mmvq_iq_grid<type>::T * grid_s = mmvq_iq_grid_shared<type>();
#pragma unroll
    for (int i0 = 0; i0 < n; i0 += nthreads) {
        if (n % nthreads == 0 || i0 + tid < n) {
            grid_s[i0 + tid] = mmvq_iq_grid<type>::table()[i0 + tid];
        }
    }
    __syncthreads();
}

// the same as a vec_dot_q_cuda_t, the table in global memory or (grid_shared) in mmvq_iq_grid_shared
template <ggml_type type, bool grid_shared>
static __device__ __forceinline__ float vec_dot_iq_sign_dp4a_table(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    if constexpr (grid_shared) {
        return vec_dot_iq_sign_dp4a<type>(vbq, bq8_1, kbx, iqs, mmvq_iq_grid_shared<type>());
    } else {
        return vec_dot_iq_sign_dp4a<type>(vbq, bq8_1, kbx, iqs, mmvq_iq_grid<type>::table());
    }
}

// the vec dot of a grid IQ type: plain, or with sign_dp4a and the table in global or (grid_shared) shared memory
template <ggml_type type>
static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_iq_grid(const vec_dot_q_cuda_t plain, const bool sign_dp4a, const bool grid_shared) {
    if (!sign_dp4a) {
        return plain;
    }
    return grid_shared ? vec_dot_iq_sign_dp4a_table<type, true> : vec_dot_iq_sign_dp4a_table<type, false>;
}

// sign_dp4a: the IQ grid types apply their signs with a second dp4a, see mmvq_sign_dp4a_type; grid_shared: their codebook
//   is in mmvq_iq_grid_shared
static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type, bool sign_dp4a = false, bool grid_shared = false) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_TQ1_0:   return vec_dot_tq1_0_q8_1;
        case GGML_TYPE_TQ2_0:   return vec_dot_tq2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1<true>;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1<true>;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1<true>;
        case GGML_TYPE_IQ2_XXS: return get_vec_dot_iq_grid<GGML_TYPE_IQ2_XXS>(vec_dot_iq2_xxs_q8_1, sign_dp4a, grid_shared);
        case GGML_TYPE_IQ2_XS:  return get_vec_dot_iq_grid<GGML_TYPE_IQ2_XS>(vec_dot_iq2_xs_q8_1,  sign_dp4a, grid_shared);
        case GGML_TYPE_IQ2_S:   return get_vec_dot_iq_grid<GGML_TYPE_IQ2_S>(vec_dot_iq2_s_q8_1,   sign_dp4a, grid_shared);
        case GGML_TYPE_IQ3_XXS: return get_vec_dot_iq_grid<GGML_TYPE_IQ3_XXS>(vec_dot_iq3_xxs_q8_1, sign_dp4a, grid_shared);
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return get_vec_dot_iq_grid<GGML_TYPE_IQ3_S>(vec_dot_iq3_s_q8_1,   sign_dp4a, grid_shared);
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ1_0:   return VDR_TQ1_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ2_0:   return VDR_TQ2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_VOLTA,  // GENERIC, except for the wide vec_dot of some types, see mmvq_wide
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2) || defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_TURING && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_TURING
    return MMVQ_PARAMETERS_VOLTA;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_TURING && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_TURING) {
        return MMVQ_PARAMETERS_VOLTA;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// On Volta a thread reads twice the ints of a block of these types, as aligned words where the blocks are only 2-byte
//   aligned: fewer load instructions per byte, and the ints of a pair share their scales. With more tokens the wider
//   loads are slower for q8_0 (from 4 tokens) and q6_K (from 2), and q2_K gains nothing from 5.
static constexpr __host__ __device__ bool mmvq_wide(ggml_type type, mmvq_parameter_table_id table_id, int ncols_dst) {
    if (table_id != MMVQ_PARAMETERS_VOLTA) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_Q8_0: return ncols_dst <= 3;
        case GGML_TYPE_Q2_K: return ncols_dst <= 4;
        case GGML_TYPE_Q4_K: return ncols_dst <= 8;
        case GGML_TYPE_Q5_K: return ncols_dst <= 8;
        case GGML_TYPE_Q6_K: return ncols_dst == 1;
        default:             return false;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq_wide(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0: return VDR_Q8_0_Q8_1_MMVQ_WIDE;
        case GGML_TYPE_Q2_K: return VDR_Q2_K_Q8_1_MMVQ_WIDE;
        case GGML_TYPE_Q4_K: return VDR_Q4_K_Q8_1_MMVQ_WIDE;
        case GGML_TYPE_Q5_K: return VDR_Q5_K_Q8_1_MMVQ_WIDE;
        case GGML_TYPE_Q6_K: return VDR_Q6_K_Q8_1_MMVQ_WIDE;
        default:             return get_vdr_mmvq(type);
    }
}

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda_wide(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0: return vec_dot_q8_0_q8_1_wide;
        case GGML_TYPE_Q2_K: return vec_dot_q2_K_q8_1_wide;
        case GGML_TYPE_Q4_K: return vec_dot_q4_K_q8_1_wide;
        case GGML_TYPE_Q5_K: return vec_dot_q5_K_q8_1_wide;
        case GGML_TYPE_Q6_K: return vec_dot_q6_K_q8_1_wide;
        default:             return get_vec_dot_q_cuda(type);
    }
}

// mul_mat_vec_q reuses a thread's weights for its ncols_dst columns: from 2 columns the q3_K / q6_K offsets cost less as one
//   __vsub4 per int than as a second dp4a per column (V100, 4096 x 14336 at 4 tokens: 3% / 2%), and q2_K keeps its byte
//   scale loads and 4x m fill
static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda_cols(ggml_type type, int ncols_dst, bool sign_dp4a = false,
        bool grid_shared = false) {
    if (ncols_dst > 1) {
        switch (type) {
            case GGML_TYPE_Q2_K: return vec_dot_q2_K_q8_1<false>;
            case GGML_TYPE_Q3_K: return vec_dot_q3_K_q8_1<false>;
            case GGML_TYPE_Q6_K: return vec_dot_q6_K_q8_1<false>;
            default:             break;
        }
    }
    return get_vec_dot_q_cuda(type, sign_dp4a, grid_shared);
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int ggml_cuda_mmvq_get_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

// The Volta kernels compile the shared expert channel out: its selects took 6-17 more registers in every fused launch
//   (q4_K gate 96 -> 113), and under -sm tensor the fusion never runs (no node moves there).
bool ggml_cuda_mmvq_shared_expert_supported(const int cc) {
    return get_device_table_id(cc) != MMVQ_PARAMETERS_VOLTA;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 6;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_VOLTA || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_TQ1_0:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_VOLTA || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN ||
            table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                if (table_id == MMVQ_PARAMETERS_TURING && (type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0)) {
                    return 4;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

// the types of the conv epilogue (ggml_cuda_mmvq_conv_epilogue_pays), the only ones its kernel is compiled for: it needs one
//   row per block, which the GENERIC and GB10 tables do not keep at one column for some low-bit types
static constexpr __host__ __device__ bool mmvq_conv_type(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
            return true;
        default:
            return false;
    }
}

// the blocks per SM of the conv epilogue: on Volta 9 keep it at the registers of the plain fused kernel where that has 56 or
//   fewer (q8_0: 64 without the bound, a block less per SM, which cost the whole convolution's time); the K-quants take
//   64+ already and would spill
static constexpr __host__ __device__ int mmvq_conv_min_blocks(const ggml_type type) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
            return 9;
        default:
            return 1;
    }
#else
    GGML_UNUSED(type);
    return 1;
#endif
}

// the blocks per SM of the paired gate/up kernel: on Volta the q8_0 wide one takes 86 registers without a bound, which leaves
//   2 blocks of 256 threads per SM; 3 fit at 80
static constexpr __host__ __device__ int mmvq_paired_min_blocks(const ggml_type type, const bool wide) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    return wide && type == GGML_TYPE_Q8_0 ? 3 : 1;
#else
    GGML_UNUSED(type);
    GGML_UNUSED(wide);
    return 1;
#endif
}

// paired: a fused gate on twice the warps, the first half summing x and the second half the gate over the same rows and
//   K slices as the plain kernel, so a thread keeps the sums of one matrix as there and each sum is the plain one
// conv: the convolution of build_conv_state in the epilogue of the rows of x (conv_args), one row per block
// ar: the rows go to the LL lines of an all-reduce folded into this launch (conv_args holds its ggml_cuda_ar_fold_args),
//   not to dst; see ggml_cuda_ar_fold_push
// sib_ch: with ids and nothing fused, the channel past the used experts is the sibling sib_x (with its own y channel, see
//   ggml_cuda_mul_mat_vec_q_moe_sibling); has_fusion's variant takes the sibling with a gate
// q8: the q8_1 copy of dst (conv_args holds its ggml_cuda_mmvq_q8_args); one column and sample, a contiguous dst whose
//   channels are whole groups of 32 rows, each channel's blocks from block0 on waiting for one group each
// sib_type: with ids and a gate, the type of the sibling pair if not type (q8_0 beside q4_0 / q4_1 experts); its rows sum
//   as in its own plain launch (sib_wide: the wide one), see ggml_cuda_mul_mat_vec_q_glu_sibling
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, bool wide = false,
          bool paired = false, bool conv = false, bool ar = false, bool sib_ch = false, bool sign_dp4a = false, bool q8 = false,
          ggml_type sib_type = type, bool sib_wide = false>
__launch_bounds__((paired ? 2 : 1)*calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(),
    conv ? mmvq_conv_min_blocks(type) : paired ? mmvq_paired_min_blocks(type, wide) : 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride,
        const std::conditional_t<conv, ggml_cuda_mmvq_conv_args, std::conditional_t<ar, ggml_cuda_ar_fold_args,
            std::conditional_t<q8, ggml_cuda_mmvq_q8_args, ggml_cuda_no_args>>> conv_args) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int vdr = wide ? get_vdr_mmvq_wide(type) : get_vdr_mmvq(type);
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    // sign_dp4a, one column: the codebook in shared memory, see mmvq_sign_dp4a_type
    constexpr bool grid_shared = sign_dp4a && ncols_dst == 1 && mmvq_sign_dp4a_type(type);
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = wide ? get_vec_dot_q_cuda_wide(type) :
        get_vec_dot_q_cuda_cols(type, ncols_dst, sign_dp4a, grid_shared);

    static_assert(!paired || (has_fusion && ncols_dst == 1), "paired needs a fused gate and one column");
    const     int half = paired ? threadIdx.y / nwarps : 0; // 1: the warps of the gate
    const     int wy   = paired ? threadIdx.y % nwarps : threadIdx.y;
    const     int tid = warp_size*wy + threadIdx.x;

    // without ids, sib_x: the blocks from sib_block0 on compute the rows of the sibling sib_x, which reads the same y,
    //   and those from sib2_block0 on the rows of a second one, sib2_x (for any ncols_dst, a sibling's dst holding its
    //   columns one after the other); gdn_x: the blocks from gdn_block0 on, at one column the rows of a gated delta net gate
    //   (with fusion.gate and its epilogue), past it those of a third sibling
    const bool gdn_rows  = ids_ptr == nullptr && fusion.gdn_x  != nullptr && blockIdx.x >= fusion.gdn_block0;
    const bool sib2_rows = ids_ptr == nullptr && fusion.sib2_x != nullptr && blockIdx.x >= fusion.sib2_block0 && !gdn_rows;
    const bool sib_rows  = ids_ptr == nullptr && fusion.sib_x  != nullptr && blockIdx.x >= fusion.sib_block0 && !gdn_rows &&
        !sib2_rows;
    if (sib_rows) {
        vx = fusion.sib_x;
    }
    if (sib2_rows) {
        vx = fusion.sib2_x;
    }
    if (gdn_rows) {
        vx = fusion.gdn_x;
    }
    const     int row0 = rows_per_cuda_block*(blockIdx.x - (gdn_rows ? fusion.gdn_block0 : sib2_rows ? fusion.sib2_block0 :
        sib_rows ? fusion.sib_block0 : 0));
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    // not on Volta, see ggml_cuda_mmvq_shared_expert_supported
    const bool shared_expert = has_fusion && get_device_table_id() != MMVQ_PARAMETERS_VOLTA && fusion.shared_up &&
        blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // with ids, a gate and sib_x: the channel past the used experts is the sibling pair sib_x/sib_gate, see
    //   ggml_cuda_mm_fusion_args_host
    bool sib = false;
    if constexpr (has_fusion && ncols_dst == 1) {
        sib = ids && fusion.sib_x != nullptr && channel_dst == gridDim.y - 1;
    }
    static_assert(!sib_ch || (!has_fusion && ncols_dst == 1 && !paired && !conv && !ar), "sib_ch is the plain one-column kernel");
    if constexpr (sib_ch) {
        sib = channel_dst == gridDim.y - 1;
        if (sib) {
            vx = fusion.sib_x;
        }
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();

    // q8: the waiting blocks
    static_assert(!q8 || (ncols_dst == 1 && !paired && !conv && !ar && !sib_ch), "q8 copies the rows of one column");
    if constexpr (q8) {
        if (blockIdx.x >= conv_args.block0) {
            if (threadIdx.y == 0) {
                mul_mat_vec_q_q8_1_wait(conv_args, (channel_dst*stride_channel_dst)/QK8_1 + blockIdx.x - conv_args.block0, threadIdx.x);
            }
            return;
        }
    }

    sample_dst = blockIdx.z;
    // a negative id skips the slot: the block reads expert 0 and writes zeros, so no load waits on a branch over the id
    bool skip = false;
    if (ncols_dst == 1 && ids) {
        // the shared expert and the sibling channel have no id
        const int32_t id = shared_expert || sib ? 0 : ids[channel_dst];
        skip      = id < 0;
        channel_x = skip ? 0 : id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    // ar: the sequence number of the call, loaded while the dot product runs; a block's rows are in one LL block
    //   (or, at several columns, its two rows are one line of each)
    static_assert(!ar || (!has_fusion && !paired && !conv && (ncols_dst == 1 || rows_per_cuda_block == 2)), "the fold pushes whole lines");
    [[maybe_unused]] uint32_t ar_seq = 0;
    if constexpr (ar && ncols_dst > 1) {
        if (threadIdx.y == 0 && threadIdx.x < ncols_dst) {
            ar_seq = ggml_cuda_ar_seq(conv_args, (threadIdx.x*stride_col_dst + row0)/4);
        }
    } else if constexpr (ar) {
        if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block/2) {
            ar_seq = ggml_cuda_ar_seq(conv_args, row0/4);
        }
    }

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;
    const float * gdn_dt = nullptr;
    const float * gdn_a = nullptr;
    float * gdn_beta = nullptr;

    if constexpr (has_fusion) {
        // with gdn_x only its blocks have the gate and the gated delta net epilogue
        const bool gdn_here = fusion.gdn_x == nullptr || gdn_rows;
        gdn_dt        = gdn_here ? fusion.gdn_dt   : nullptr;
        gdn_a         = gdn_here ? fusion.gdn_a    : nullptr;
        gdn_beta      = gdn_here ? fusion.gdn_beta : nullptr;
        use_gate      = fusion.gate      != nullptr && gdn_here;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
        if (sib) {
            vx    = fusion.sib_x;
            vgate = fusion.sib_gate;
        }
        // gate_ids: the gate's expert sits at its own channel, so its rows are offset from x's
        if constexpr (ncols_dst == 1) {
            if (ids && fusion.gate_ids != nullptr && !sib && !skip) {
                vgate = (const char *) vgate + ((int64_t) fusion.gate_ids[channel_dst] - (int64_t) channel_x)*
                    stride_channel_x*ggml_cuda_type_traits<type>::bs;
            }
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    [[maybe_unused]] float x_sig = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < (ncols_dst == 1 && ids ? stride_channel_dst : stride_col_dst))) {
            if (use_bias) {
                x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if (fusion.x_sigmoid) {
                x_sig = ggml_cuda_op_sigmoid_single(*fusion.x_sigmoid);
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    [[maybe_unused]] float row_gate = 0.0f;
    if constexpr (q8) {
        if (conv_args.gate != nullptr && threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block) {
            row_gate = conv_args.gate[channel_dst*stride_channel_dst + row0 + threadIdx.x];
        }
    }

    // the state columns and weights of the channel of this block's row, loaded while the dot product runs
    static_assert(!conv || (has_fusion && ncols_dst == 1 && rows_per_cuda_block == 1 && !paired), "conv needs one row per block");
    [[maybe_unused]] const bool conv_row = conv && !sib_rows && !sib2_rows && !gdn_rows;
    [[maybe_unused]] float conv_win[4];
    [[maybe_unused]] float conv_wv[4];
    if constexpr (conv) {
        if (conv_row && threadIdx.x == 0 && threadIdx.y == 0) {
            const float * s = conv_args.states + int64_t(conv_args.ids[0])*conv_args.row_stride + int64_t(row0)*3;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                conv_win[k] = s[k];
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                conv_wv[k] = conv_args.w[int64_t(row0)*conv_args.w_stride + k];
            }
        }
    }

    // after the loads above are issued; no thread has returned yet
    if constexpr (grid_shared) {
        mmvq_iq_grid_load<type, (paired ? 2 : 1)*nwarps*warp_size>(threadIdx.y*warp_size + threadIdx.x);
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    [[maybe_unused]] const void * vsum = paired && half ? vgate : vx;

    // sib_type: the sibling pair's loop, that of the plain kernel of its type (the same warps and one row a block)
    bool sib_summed = false;
    if constexpr (sib_type != type) {
        constexpr int qk_s  = ggml_cuda_type_traits<sib_type>::qk;
        constexpr int qi_s  = ggml_cuda_type_traits<sib_type>::qi;
        constexpr int vdr_s = sib_wide ? get_vdr_mmvq_wide(sib_type) : get_vdr_mmvq(sib_type);
        constexpr vec_dot_q_cuda_t vec_dot_s = sib_wide ? get_vec_dot_q_cuda_wide(sib_type) : get_vec_dot_q_cuda(sib_type);
        constexpr int blocks_per_iter_s = vdr_s * nwarps*warp_size / qi_s;
        static_assert(has_fusion && ncols_dst == 1 && !small_k && !halve_iters && !wide && !paired && !conv && !ar && !sib_ch &&
            !sign_dp4a && !q8 && rows_per_cuda_block == 1 && qk_s == qk, "a sibling pair of another type: the plain fused kernel");
        if (sib) {
            // only where the sibling's own kernel has the same warps (Volta), see ggml_cuda_mul_mat_vec_q_glu_sibling
            if constexpr (calc_nwarps(sib_type, ncols_dst, table_id) == nwarps) {
                for (int kbx = tid / (qi_s/vdr_s); kbx < (int) (ncols_x / qk_s); kbx += blocks_per_iter_s) {
                    const int kby = kbx * (qk_s/QK8_1);
                    const int kqs = vdr_s * (tid % (qi_s/vdr_s));
                    tmp[0][0]      += vec_dot_s(vx,    &y[kby], kbx_offset + kbx, kqs);
                    tmp_gate[0][0] += vec_dot_s(vgate, &y[kby], kbx_offset + kbx, kqs);
                }
            } else {
                NO_DEVICE_CODE;
            }
            sib_summed = true;
        }
    }

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x && !sib_summed; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            constexpr int pf_dist = 2; // loop iterations, not blocks
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                if constexpr (paired) {
                    tmp[j][i] += vec_dot_q_cuda(
                        vsum, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    continue;
                }
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    // paired: the partial sums of all gate warps, the first of them taking the place of the plain kernel's own
    [[maybe_unused]] __shared__ float tmp_shared_gate[paired ? nwarps : (has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if constexpr (paired) {
        if (half || wy > 0) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                if (half) {
                    tmp_shared_gate[wy][0][i][threadIdx.x] = tmp[0][i];
                } else {
                    tmp_shared[wy-1][0][i][threadIdx.x] = tmp[0][i];
                }
            }
        }
    } else if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst = gdn_rows ? fusion.gdn_dst + row0 : sib2_rows ? fusion.sib2_dst + row0 : sib || sib_rows ? fusion.sib_dst + row0 :
        dst + sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // bound for the rows of a block past the last one; with ids the channels are the used experts, a row stride apart
    const uint32_t nrows_dst = gdn_rows ? fusion.gdn_nrows : sib2_rows ? fusion.sib2_nrows : sib_rows ? fusion.sib_nrows :
        ncols_dst == 1 && ids ? stride_channel_dst : stride_col_dst;
    const uint32_t col_stride_dst = fusion.cat_stride != 0 ? fusion.cat_stride :
        sib_rows || sib2_rows || gdn_rows ? nrows_dst : stride_col_dst;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            if constexpr (paired) {
                tmp_gate[j][i] = tmp_shared_gate[0][j][i][threadIdx.x];
#pragma unroll
                for (int l = 1; l < nwarps; ++l) {
                    tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                }
            }
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                if constexpr (has_fusion && !paired) {
                    if (use_gate) {
                        tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                    }
                }
            }

            // lane i writes row i, or lane j pushes the rows of column j
            tmp[j][i] = i == 0 && !(ar && ncols_dst > 1) ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                }
            }

            if (!ar && threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_dst)) {
                float result = tmp[j][i];
                if constexpr (has_fusion) {
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        result *= x_scales;
                    }
                    if (fusion.x_sigmoid) {
                        // rounded on its own, as the MUL before the ADD of the unfused ops
                        result = __fmul_rn(result, x_sig);
                    }
                    result += x_biases[j];
                    if (gdn_beta) {
                        // the gate and beta of a gated delta net layer, x and gate being its alpha and beta
                        //   projections; a single token, so beta is offset by the row alone
                        result = ggml_cuda_op_softplus_single(result + gdn_dt[row0 + i]) * gdn_a[row0 + i];
                        gdn_beta[row0 + i] = ggml_cuda_op_sigmoid_single(tmp_gate[j][i]);
                    } else if (use_gate) {
                        float gate_value = tmp_gate[j][i];
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            gate_value *= gate_scales;
                        }
                        gate_value += gate_biases[j];
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI:
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                break;
                            case GGML_GLU_OP_SWIGLU_CLAMP:
                                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
                if constexpr (q8) {
                    if (conv_args.gate != nullptr) {
                        result = __fmul_rn(ggml_cuda_op_sigmoid_single(row_gate), result);
                    }
                }
                result = skip ? 0.0f : result;
                dst[j*col_stride_dst + i] = result;
                if constexpr (q8) {
                    mmvq_q8_1_slot_store(conv_args.slots + channel_dst*stride_channel_dst + row0 + i,
                        MMVQ_Q8_1_SLOT_TAG | __float_as_uint(result));
                }
                if constexpr (conv) {
                    // as ssm_conv_state_f32 with one token; conv_dst may sit exactly on dst, so it is written last
                    if (conv_row) {
                        conv_win[3] = result;
                        if (conv_args.slot0 != nullptr) {
#pragma unroll
                            for (int k = 0; k < 3; ++k) {
                                conv_args.slot0[int64_t(row0)*3 + k] = conv_win[k];
                            }
                        }
                        if (conv_args.slot1 != nullptr) {
#pragma unroll
                            for (int k = 0; k < 3; ++k) {
                                conv_args.slot1[int64_t(row0)*3 + k] = conv_win[1 + k];
                            }
                        }
                        conv_args.dst[row0] = ggml_cuda_ssm_conv_silu<4>(conv_win, conv_wv, 0.0f);
                    }
                }
            }
        }
    }

    // ar: every lane holds the sums of the block's rows; lane p pushes rows 2p and 2p + 1 (the host only folds whole
    //   blocks of rows), plus a fused bias (another partial sum added to this one: LongCat's MoE to its dense FFN)
    if constexpr (ar && ncols_dst > 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            if (threadIdx.x == j) {
                const int r = j*stride_col_dst + row0;
                ggml_cuda_ar_fold_push(conv_args, ar_seq, r/4, (r/2) % 2, tmp[j][0], tmp[j][1]);
            }
        }
    } else if constexpr (ar && rows_per_cuda_block % 2 == 0) {
        const float * ar_bias = (const float *) fusion.x_bias;
#pragma unroll
        for (int p = 0; p < rows_per_cuda_block/2; ++p) {
            if (threadIdx.x == p) {
                const int r = row0 + 2*p;
                float v0 = skip ? 0.0f : tmp[0][2*p];
                float v1 = skip ? 0.0f : tmp[0][2*p + 1];
                if (ar_bias != nullptr) {
                    v0 += ar_bias[r];
                    v1 += ar_bias[r + 1];
                }
                ggml_cuda_ar_fold_push(conv_args, ar_seq, r/4, (r/2) % 2, v0, v1);
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate,
            gdn_dt, gdn_a, gdn_beta);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// One token, rows whose K takes at most MMVQ_SHORT_LANES lanes, e.g. the experts of a split MoE: in mul_mat_vec_q such a
// row leaves all but those lanes of a block idle and is bound by the block reduction. Here a warp sums several rows,
// each over its own lanes with the same per-lane K slices and the same xor tree, so a row sums as there (the idle lanes
// add zeros). Optional epilogue: dst = x_bias + sigmoid(x_sigmoid)*(x*y).
// quant_y (q8_0): y is f32 and each lane quantizes its own ints of it as quantize_q8_1 does. The scale and the values do
// not depend on the order of the lanes, and the q8_0 dot product reads no block sum, so the result is the same.
// lanes = WARP_SIZE: a warp per row for K up to MMVQ_SHORT_MAX_LANES lanes. Lane l takes in turn the K slices of lane l of
// each of mul_mat_vec_q's warps and adds them in that kernel's warp order (zeros past K, as there), so the partial sums,
// and with the same xor tree the row, are the same. There the rows of a K-quant expert slice of 2-3 super-blocks (a
// split DeepSeek down projection) keep one or two warps of a block busy at up to 229 registers.
#define MMVQ_SHORT_LANES 16
#define MMVQ_SHORT_NWARPS 4
#define MMVQ_SHORT_MAX_LANES (2*WARP_SIZE)

// the types of quant_y: q8_0, and q4_0 / q4_1 / q5_0 / q5_1, whose dot products also read the sum of a q8_1 block:
//   quantize_q8_1 sums its quants as ints, so the lanes of a block can add their parts in any order. The q5 types share
//   the q4 types' lane layout (qi 4, vdr 2: low nibbles kqs, kqs + 1, high nibbles kqs + 4, kqs + 5), plus the fifth bits
static constexpr __host__ __device__ bool mmvq_quant_y_type(const ggml_type type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 ||
        type == GGML_TYPE_Q5_1;
}

// quant_y: the dot products of a lane of a short row (one of lanes) with the rows row0, row0 + row_step, ... below nrows_x.
//   The lane quantizes its own ints of y (f32) as quantize_q8_1 does, with the scale (and sum) of the block's lanes, and
//   then reads the same ints and scales as the vec dot does from a q8_1 copy, so each product is the same.
// coop: a row of 4*WARP_SIZE (or 2*WARP_SIZE) floats, whose ints the lanes of the warp quantize one each (each twice), the
//   block's 8 lanes sharing its scale and sum, each lane then taking its own ints by shuffles: a quarter of the divisions
//   (q4_0 / q4_1) or half (q8_0)
template <ggml_type type, int rows_per_thread, bool coop = false>
static __device__ __forceinline__ void mmvq_quant_y_dot(float (&tmp)[rows_per_thread], const void * __restrict__ vx,
        const float * __restrict__ y, const int lane, const uint32_t ncols_x, const uint32_t channel_x,
        const uint32_t stride_channel_x, const uint32_t stride_row_x, const int row0, const int row_step, const int nrows_x) {
    constexpr int  qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int  qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int  vdr = get_vdr_mmvq(type);
    constexpr bool q4  = type != GGML_TYPE_Q8_0;
    // the floats of the lane's ints kqs, kqs + 1 and for q4 those of their high nibbles, 16 floats on
    constexpr int  nf  = q4 ? 16 : 8;
    static_assert(mmvq_quant_y_type(type) && vdr == 2 && qk == QK8_1, "quant_y is for q8_0, q4_0, q4_1, q5_0 and q5_1");
    static_assert(type == GGML_TYPE_Q8_0 || qi == 4, "the q4 / q5 lane layout");

    const int  kbx    = lane / (qi/vdr);
    const int  kqs    = vdr * (lane % (qi/vdr));
    const bool active = kbx < (int) (ncols_x / qk);

    int   packed[nf/4];
    [[maybe_unused]] int sumq = 0;
    float d;
    if constexpr (coop) {
        const int    t  = (threadIdx.x % WARP_SIZE) & (ncols_x/4 - 1);
        const float4 yt = ((const float4 *) y)[t];
        const float  ys[4] = { yt.x, yt.y, yt.z, yt.w };
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            amax = fmaxf(amax, fabsf(ys[k]));
        }
#pragma unroll
        for (int offset = 1; offset < QI8_1; offset <<= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset, QI8_1));
        }
        const float dt = amax / 127.0f;
        uint32_t p = 0;
        int      s = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int8_t q = amax == 0.0f ? 0 : roundf(ys[b] / dt);
            p |= (uint32_t) (uint8_t) q << (8*b);
            s += q;
        }
        // the lane of int kqs of block kbx; the ints kqs + qi on are the high nibbles' floats
        const int src = kbx*QI8_1 + kqs;
        packed[0] = __shfl_sync(0xffffffff, (int) p, src);
        packed[1] = __shfl_sync(0xffffffff, (int) p, src + 1);
        if constexpr (q4) {
            packed[2] = __shfl_sync(0xffffffff, (int) p, src + qi);
            packed[3] = __shfl_sync(0xffffffff, (int) p, src + qi + 1);
#pragma unroll
            for (int offset = 1; offset < QI8_1; offset <<= 1) {
                s += __shfl_xor_sync(0xffffffff, s, offset, QI8_1);
            }
            sumq = __shfl_sync(0xffffffff, s, src);
        }
        d = __shfl_sync(0xffffffff, dt, src);
    } else {
        float4 yv[nf/4];
#pragma unroll
        for (int k = 0; k < nf/4; ++k) {
            yv[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (active) {
            const float4 * yf = (const float4 *) (y + kbx*QK8_1 + 4*kqs);
            yv[0] = yf[0];
            yv[1] = yf[1];
            if constexpr (q4) {
                yv[2] = yf[QK8_1/8];
                yv[3] = yf[QK8_1/8 + 1];
            }
        }
        float ys[nf];
#pragma unroll
        for (int k = 0; k < nf/4; ++k) {
            ys[4*k + 0] = yv[k].x;
            ys[4*k + 1] = yv[k].y;
            ys[4*k + 2] = yv[k].z;
            ys[4*k + 3] = yv[k].w;
        }
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < nf; ++k) {
            amax = fmaxf(amax, fabsf(ys[k]));
        }
#pragma unroll
        for (int offset = 1; offset < qi/vdr; offset <<= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset, qi/vdr));
        }
        d = amax / 127.0f;
#pragma unroll
        for (int l = 0; l < nf/4; ++l) {
            uint32_t p = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int8_t q = amax == 0.0f ? 0 : roundf(ys[4*l + b] / d);
                p |= (uint32_t) (uint8_t) q << (8*b);
                sumq += q;
            }
            packed[l] = (int) p;
        }
        if constexpr (q4) {
#pragma unroll
            for (int offset = 1; offset < qi/vdr; offset <<= 1) {
                sumq += __shfl_xor_sync(0xffffffff, sumq, offset, qi/vdr);
            }
        }
    }
    if (!active) {
        return;
    }

#pragma unroll
    for (int i = 0; i < rows_per_thread; ++i) {
        const int row = row0 + i*row_step;
        if (row >= nrows_x) {
            continue;
        }
        const uint32_t ib = channel_x*stride_channel_x + row*stride_row_x + kbx;
        if constexpr (type == GGML_TYPE_Q8_0) {
            const block_q8_0 * bq8_0 = (const block_q8_0 *) vx + ib;
            int v[vdr];
#pragma unroll
            for (int l = 0; l < vdr; ++l) {
                v[l] = get_int_b2(bq8_0->qs, kqs + l);
            }
            tmp[i] += vec_dot_q8_0_q8_1_impl<float, vdr>(v, packed, __half2float(bq8_0->d), __half2float(__float2half_rn(d)));
        } else {
            // the q8_1 ints in the order of the vec dot: kqs + l, then kqs + l + qi
            const int   u[2*vdr] = { packed[0], packed[2], packed[1], packed[3] };
            const half2 ds8      = make_half2(d, d * sumq);
            int v[vdr];
            if constexpr (type == GGML_TYPE_Q4_0) {
                const block_q4_0 * bq4_0 = (const block_q4_0 *) vx + ib;
#pragma unroll
                for (int l = 0; l < vdr; ++l) {
                    v[l] = get_int_b2(bq4_0->qs, kqs + l);
                }
                tmp[i] += vec_dot_q4_0_q8_1_impl<vdr>(v, u, bq4_0->d, ds8);
            } else if constexpr (type == GGML_TYPE_Q4_1) {
                const block_q4_1 * bq4_1 = (const block_q4_1 *) vx + ib;
#pragma unroll
                for (int l = 0; l < vdr; ++l) {
                    v[l] = get_int_b4(bq4_1->qs, kqs + l);
                }
                tmp[i] += vec_dot_q4_1_q8_1_impl<vdr>(v, u, bq4_1->dm, ds8);
            } else if constexpr (type == GGML_TYPE_Q5_0) {
                // as vec_dot_q5_0_q8_1
                const block_q5_0 * bq5_0 = (const block_q5_0 *) vx + ib;
                const int qh = get_int_b2(bq5_0->qh, 0);
                int vh[vdr];
#pragma unroll
                for (int l = 0; l < vdr; ++l) {
                    v[l]  = get_int_b2(bq5_0->qs, kqs + l);
                    vh[l] = qh >> (4 * (kqs + l));
                }
                tmp[i] += vec_dot_q5_0_q8_1_impl<vdr>(v, vh, u, bq5_0->d, ds8);
            } else {
                // as vec_dot_q5_1_q8_1
                static_assert(type == GGML_TYPE_Q5_1, "q5_1");
                const block_q5_1 * bq5_1 = (const block_q5_1 *) vx + ib;
                const int qh = get_int_b4(bq5_1->qh, 0);
                int vh[vdr];
#pragma unroll
                for (int l = 0; l < vdr; ++l) {
                    v[l]  = get_int_b4(bq5_1->qs, kqs + l);
                    vh[l] = qh >> (4 * (kqs + l));
                }
                tmp[i] += vec_dot_q5_1_q8_1_impl<vdr>(v, vh, u, bq5_1->dm, ds8);
            }
        }
    }
}

// sib_type: with quant_y, the type of the sibling (its own or q8_0), whose rows take the same lanes. quant_y: lanes 8 for
//   rows of 8 ints (q4_0 / q4_1 of K 128, q8_0 of K 64), see mul_mat_vec_q_short_ar_moe; coop: rows of K 128 or 64, whose
//   warps quantize y together (see mmvq_quant_y_dot)
template <ggml_type type, int rows_per_thread, bool has_fusion, bool quant_y = false, int lanes = MMVQ_SHORT_LANES,
          bool sign_dp4a = false, ggml_type sib_type = type, bool coop = false>
__launch_bounds__(MMVQ_SHORT_NWARPS*WARP_SIZE, 1)
static __global__ void mul_mat_vec_q_short(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr, const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y, const uint32_t stride_row_x,
        const uint3 channel_ratio, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    [[maybe_unused]] constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int rows_per_warp  = WARP_SIZE / lanes;
    constexpr int rows_per_slice = MMVQ_SHORT_NWARPS*rows_per_warp;

    // sign_dp4a: the codebook in shared memory, see mmvq_sign_dp4a_type; only the 256-entry ones, the bigger ones cost some
    //   variants a block per SM (V100: registers or 8 KiB a block), not measured
    constexpr bool grid_shared = sign_dp4a && mmvq_sign_dp4a_type(type) && mmvq_iq_grid<type>::n <= 256;
    [[maybe_unused]] constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type, sign_dp4a, grid_shared);
    static_assert(lanes == MMVQ_SHORT_LANES || lanes == WARP_SIZE || (quant_y && lanes == MMVQ_SHORT_LANES/2 && sib_type == type),
        "a row takes 16 lanes or a warp, quant_y rows of its own type 8");
    static_assert(!coop || (quant_y && lanes <= MMVQ_SHORT_LANES), "coop is for quant_y rows of K 128");
    static_assert(lanes % (qi/vdr) == 0, "a block's ints must not straddle two rows");

    const uint32_t channel_dst = blockIdx.y;

    // quant_y with ids and sib_x: the channel past the used experts is the sibling sib_x with its own input sib_y
    const bool sib = quant_y && ids && fusion.sib_x != nullptr && channel_dst == gridDim.y - 1;
    if (sib) {
        vx  = fusion.sib_x;
        vy  = fusion.sib_y;
        dst = fusion.sib_dst;
    }

    // a negative id skips the slot: the block reads expert 0 and writes zeros, so no load waits on a branch over the id
    const int32_t  id          = ids && !sib ? ids[channel_dst] : 0;
    const bool     skip        = id < 0;
    const uint32_t channel_x   = ids ? (uint32_t) (skip ? 0 : id)                       : fastdiv(channel_dst, channel_ratio);
    const uint32_t channel_y   = ids ? (sib ? 0 : fastmodulo(channel_dst, nchannels_y)) : channel_dst;

    const int lane = threadIdx.x % lanes;
    const int row0 = rows_per_thread*rows_per_slice*blockIdx.x + rows_per_warp*threadIdx.y + threadIdx.x / lanes;
    [[maybe_unused]] const int kbx  = lane / (qi/vdr);
    const int kqs  = vdr * (lane % (qi/vdr));

    [[maybe_unused]] const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y;
    if (!sib) {
        dst += channel_dst*stride_channel_dst;
    }

    [[maybe_unused]] float x_biases[rows_per_thread] = { 0.0f };
    [[maybe_unused]] float x_sig = 1.0f;
    if constexpr (has_fusion) {
        if (lane == 0) {
            const float * x_bias = (const float *) fusion.x_bias + channel_dst*stride_channel_dst;
#pragma unroll
            for (int i = 0; i < rows_per_thread; ++i) {
                const int row = row0 + i*rows_per_slice;
                if (x_bias && row < (int) nrows_x) {
                    x_biases[i] = x_bias[row];
                }
            }
            if (fusion.x_sigmoid) {
                x_sig = ggml_cuda_op_sigmoid_single(*fusion.x_sigmoid);
            }
        }
    }

    if constexpr (grid_shared) {
        mmvq_iq_grid_load<type, MMVQ_SHORT_NWARPS*WARP_SIZE>(threadIdx.y*WARP_SIZE + threadIdx.x);
    }

    float tmp[rows_per_thread] = { 0.0f };
    if constexpr (quant_y) {
        static_assert(sib_type == type || sib_type == GGML_TYPE_Q8_0, "a sibling of its own type or q8_0");
        static_assert(lanes % (ggml_cuda_type_traits<sib_type>::qi/get_vdr_mmvq(sib_type)) == 0, "a block's ints in one row");
        const float * yf = (const float *) vy + channel_y*stride_channel_y;
        if (sib_type != type && sib) {
            mmvq_quant_y_dot<sib_type, rows_per_thread, coop>(tmp, vx, yf, lane, ncols_x, channel_x, stride_channel_x,
                stride_row_x, row0, rows_per_slice, (int) nrows_x);
        } else {
            mmvq_quant_y_dot<type, rows_per_thread, coop>(tmp, vx, yf, lane, ncols_x, channel_x, stride_channel_x,
                stride_row_x, row0, rows_per_slice, (int) nrows_x);
        }
    } else if constexpr (lanes == WARP_SIZE) {
        // the slices of mul_mat_vec_q's warps in its order, each started from zero as that warp's sum is
        constexpr int kbx_per_warp = WARP_SIZE/(qi/vdr);
#pragma unroll
        for (int w = 0; w < MMVQ_SHORT_NWARPS; ++w) {
            const int kbx_w = kbx + w*kbx_per_warp;
#pragma unroll
            for (int i = 0; i < rows_per_thread; ++i) {
                const int row = row0 + i*rows_per_slice;
                float tmp_w = 0.0f;
                if (row < (int) nrows_x && kbx_w < (int) (ncols_x / qk)) {
                    tmp_w += vec_dot_q_cuda(vx, &y[kbx_w*(qk/QK8_1)], channel_x*stride_channel_x + row*stride_row_x + kbx_w, kqs);
                }
                tmp[i] = w == 0 ? tmp_w : tmp[i] + tmp_w;
            }
        }
    } else if (kbx < (int) (ncols_x / qk)) {
#pragma unroll
        for (int i = 0; i < rows_per_thread; ++i) {
            const int row = row0 + i*rows_per_slice;
            if (row < (int) nrows_x) {
                tmp[i] += vec_dot_q_cuda(vx, &y[kbx*(qk/QK8_1)], channel_x*stride_channel_x + row*stride_row_x + kbx, kqs);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < rows_per_thread; ++i) {
        tmp[i] = warp_reduce_sum<lanes>(tmp[i]);
    }

    if (lane != 0) {
        return;
    }
#pragma unroll
    for (int i = 0; i < rows_per_thread; ++i) {
        const int row = row0 + i*rows_per_slice;
        if (row >= (int) nrows_x) {
            break;
        }
        float result = tmp[i];
        if constexpr (has_fusion) {
            if (fusion.x_sigmoid) {
                result = __fmul_rn(result, x_sig);
            }
            result += x_biases[i];
        }
        dst[row] = skip ? 0.0f : result;
    }
}

// The MoE all-reduce folded into the one-token q8_0 expert down projection (quant_y, ids and the sibling). A block takes
//   MMVQ_SHORT_AR_ROWS rows (one float4 of the all-reduce) of every expert and of the sibling, a warp each. A warp sums its
//   rows as mul_mat_vec_q_short does, then the block adds them as moe_weighted_reduction_f32 does and pushes the sums:
//   no ticket per group of rows and no read back of dst (Ornith-122B: 20.9 -> 18.2 us a launch).
#define MMVQ_SHORT_AR_ROWS 4
// the rows a block takes past two tokens
#define MMVQ_SHORT_AR_MT_ROWS 16

// the rows_per_block rows from r0 of one matrix in a warp, lanes a row, into dst (not with dst_rows false) and sums; coop: see
//   mmvq_quant_y_dot
template <ggml_type type, int lanes, bool coop, int rows_per_block, bool dst_rows>
static __device__ __forceinline__ void mmvq_short_ar_moe_rows(float * sums, float * dst, const void * __restrict__ vx,
        const float * __restrict__ vy, const uint32_t ncols_x, const uint32_t channel_x, const uint32_t stride_channel_x,
        const uint32_t stride_row_x, const int r0, const int nrows, const bool skip) {
    constexpr int rows_per_warp   = WARP_SIZE / lanes;
    constexpr int rows_per_thread = rows_per_block / rows_per_warp;
    const int lane = threadIdx.x % lanes;

    // y quantized and the rows summed as the quant_y path of mul_mat_vec_q_short does
    float tmp[rows_per_thread] = { 0.0f };
    mmvq_quant_y_dot<type, rows_per_thread, coop>(tmp, vx, vy, lane, ncols_x, channel_x, stride_channel_x, stride_row_x,
        r0 + threadIdx.x / lanes, rows_per_warp, nrows);
#pragma unroll
    for (int i = 0; i < rows_per_thread; ++i) {
        tmp[i] = warp_reduce_sum<lanes>(tmp[i]);
        if (lane == 0) {
            const int r = threadIdx.x / lanes + i*rows_per_warp;
            if constexpr (dst_rows) {
                dst[r0 + r] = skip ? 0.0f : tmp[i];
            }
            sums[r] = skip ? 0.0f : tmp[i];
        }
    }
}

// nwarps: the experts and the sibling at most, 9 (7 blocks per SM) or 11 (5); sib_type: see mul_mat_vec_q_short. lanes,
//   sib_lanes: those of a row of the experts and of the sibling; 8 for rows of 8 ints (q4_0 / q4_1 of K 128, q8_0 of K
//   64): the 16-lane tree only adds the idle lanes' zeros first, so the sums are the same. coop: rows of K 128 or 64,
//   whose warps quantize y together (see mmvq_quant_y_dot). rows_per_block: MMVQ_SHORT_AR_ROWS at one token; more for the
//   tokens of a verify batch (blockIdx.y), so that their blocks still run at once and share the quantized y, and then the
//   rows of the experts, which nothing reads, are not written. Those blocks need more registers than 7 of them leave
template <ggml_type type, ggml_type sib_type, int lanes, int sib_lanes, bool coop, int nwarps, int rows_per_block>
__launch_bounds__(nwarps*WARP_SIZE, rows_per_block > MMVQ_SHORT_AR_ROWS ? 1 : 64/nwarps)
static __global__ void mul_mat_vec_q_short_ar_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const ggml_cuda_ar_fold_moe_args m) {
    constexpr bool mt = rows_per_block != MMVQ_SHORT_AR_ROWS;
    static_assert(rows_per_block <= WARP_SIZE, "a thread per row adds the experts");
    static_assert(sib_type == type || sib_type == GGML_TYPE_Q8_0, "a sibling of its own type or q8_0");
    static_assert(sib_type != type || sib_lanes == lanes, "a sibling of its own type takes its lanes");

    // warp n_used is the sibling
    const int  channel = threadIdx.y;
    const bool sib     = channel == m.n_used;
    const int  token   = mt ? blockIdx.y : 0;

    const void  * GGML_CUDA_RESTRICT vx  = sib ? fusion.sib_x : vx_ptr;
    const float * GGML_CUDA_RESTRICT vy  = sib ? fusion.sib_y + token*ncols_x :
        (const float *) vy_ptr + token*m.stride_token_y + fastmodulo(channel, nchannels_y)*stride_channel_y;
    float       * GGML_CUDA_RESTRICT dst = sib ? fusion.sib_dst : dst_ptr + channel*stride_channel_dst;
    // a negative id skips the slot: the warp reads expert 0, its rows of dst are zero and it adds nothing to the sums
    const int32_t  id        = sib ? 0 : ids[token*m.stride_token_ids + channel];
    const bool     skip      = id < 0;
    const uint32_t channel_x = skip ? 0 : id;

    const int r0    = rows_per_block*blockIdx.x;
    const int nrows = rows_per_block*gridDim.x;

    __shared__ float sums[nwarps][rows_per_block];
    if (sib_type != type && sib) {
        mmvq_short_ar_moe_rows<sib_type, sib_lanes, coop, rows_per_block, !mt>(sums[channel], dst, vx, vy, ncols_x, channel_x, stride_channel_x,
            stride_row_x, r0, nrows, skip);
    } else {
        mmvq_short_ar_moe_rows<type, lanes, coop, rows_per_block, !mt>(sums[channel], dst, vx, vy, ncols_x, channel_x, stride_channel_x,
            stride_row_x, r0, nrows, skip);
    }
    __syncthreads();

    // the products in expert order, then the gated sibling; the even row's thread pushes the pair
    if (threadIdx.y != 0) {
        return;
    }
    float v = 0.0f;
    if (threadIdx.x < rows_per_block) {
        const float * weights = m.weights + token*m.n_used;
        v = __fmul_rn(sums[0][threadIdx.x], weights[0]);
        for (int e = 1; e < m.n_used; ++e) {
            v = __fadd_rn(v, __fmul_rn(sums[e][threadIdx.x], weights[e]));
        }
        v = __fadd_rn(v, __fmul_rn(sums[m.n_used][threadIdx.x], ggml_cuda_op_sigmoid_single(m.gate[token])));
    }
    const float v1 = __shfl_down_sync(0xFFFFFFFF, v, 1);
    if (threadIdx.x < rows_per_block && threadIdx.x % 2 == 0) {
        const int r = token*nrows + r0 + threadIdx.x;
        ggml_cuda_ar_fold_push(m.ar, ggml_cuda_ar_seq(m.ar, r/4), r/4, (r/2) % 2, v, v1);
    }
}

// One token, q8_0 rows of 9 to 16 blocks (K 288..512, e.g. the expert down projection of a MoE split 4 ways: mul_mat_vec_q_short
//   takes 8 blocks a row at most, mul_mat_vec_q keeps a few threads of a block busy on 4 rows each). A warp stages
//   MMVQ_STAGED_ROWS rows of one matrix, stored one after the other, in shared memory with 16-byte loads (every 8 rows of
//   q8_0 blocks start on a 16-byte boundary), then 4 lanes sum each row over its blocks lane, lane + 4, ... and the xor
//   tree of the 4 lanes adds them. y is the q8_1 copy, as for mul_mat_vec_q. Inkling-2-Mini's down projection per device,
//   2304 x 288 x 8 experts: 13.7 -> 11.6 us in situ (one test-backend-ops run with the experts in L2: 13.3 -> 8.2 us); 16, 32
//   or 64 rows a block 12.1-12.2 us.
#define MMVQ_STAGED_ROWS       8
#define MMVQ_STAGED_MAX_BLOCKS 16

static __global__ void __launch_bounds__(MMVQ_STAGED_ROWS/8*WARP_SIZE) mul_mat_vec_q8_0_staged(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ ids, float * __restrict__ dst,
        const int nb, const int nrows_x, const uint3 nchannels_y, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst) {
    extern __shared__ int4 xs[]; // MMVQ_STAGED_ROWS rows of nb blocks: the blocks of the launch resident at once

    const uint32_t channel   = blockIdx.y;
    const int32_t  id        = ids ? ids[channel] : (int32_t) channel;
    const uint32_t channel_x = id;
    const uint32_t channel_y = ids ? fastmodulo(channel, nchannels_y) : channel;

    const int row0 = blockIdx.x*MMVQ_STAGED_ROWS;
    const int nr   = min(MMVQ_STAGED_ROWS, nrows_x - row0); // a multiple of 8
    const int tid  = threadIdx.y*WARP_SIZE + threadIdx.x;

    // a negative id skips the slot, its rows of dst are zero (the whole block, before the barrier)
    if (id < 0) {
        if (tid < nr) {
            dst[channel*stride_channel_dst + row0 + tid] = 0.0f;
        }
        return;
    }

    const int4 * src = (const int4 *) ((const block_q8_0 *) vx + (int64_t) channel_x*stride_channel_x + (int64_t) row0*nb);
    const int    n16 = nr*nb*(int) sizeof(block_q8_0)/(int) sizeof(int4);
    for (int i = tid; i < n16; i += MMVQ_STAGED_ROWS/8*WARP_SIZE) {
        xs[i] = src[i];
    }
    __syncthreads();

    // warp w takes rows 8w..8w+7 of the chunk, 4 lanes a row
    const int r   = threadIdx.y*8 + threadIdx.x/4;
    const int sub = threadIdx.x % 4;
    const block_q8_1 * y  = (const block_q8_1 *) vy + channel_y*stride_channel_y;
    const block_q8_0 * xr = (const block_q8_0 *) xs + r*nb;

    float sum = 0.0f;
    if (r < nr) {
        for (int kb = sub; kb < nb; kb += 4) {
            int v[QI8_0];
            int u[QI8_0];
#pragma unroll
            for (int l = 0; l < QI8_0; ++l) {
                v[l] = get_int_b2(xr[kb].qs, l);
                u[l] = get_int_b4(y[kb].qs, l);
            }
            sum += vec_dot_q8_0_q8_1_impl<float, QI8_0>(v, u, __half2float(xr[kb].d), __low2float(y[kb].ds));
        }
    }
    sum = warp_reduce_sum<4>(sum);
    if (sub == 0 && r < nr) {
        dst[channel*stride_channel_dst + row0 + r] = sum;
    }
}

// whether mul_mat_vec_q8_0_staged takes the matmul: one token, rows of 9..16 q8_0 blocks one after the other, a multiple of
//   8 of them, the matrices 16-byte aligned, no fused op and no fold offered; measured on Volta only.
//   GGML_CUDA_NO_MMVQ_STAGED=1 off.
template <ggml_type type>
static bool mmvq_staged(const mmvq_parameter_table_id table_id, const void * vx, const int ncols_x, const int nrows_x,
        const int stride_row_x, const int stride_channel_x, const int nsamples_dst, const bool has_ids, const int nchannels_dst,
        const ggml_cuda_mm_fusion_args_launch & fusion) {
    static const bool disabled = getenv("GGML_CUDA_NO_MMVQ_STAGED") != nullptr;
    const int nb = ncols_x / QK8_0;
    return type == GGML_TYPE_Q8_0 && !disabled && table_id == MMVQ_PARAMETERS_VOLTA && nsamples_dst == 1 && nb >= 9 &&
        nb <= MMVQ_STAGED_MAX_BLOCKS && stride_row_x == nb && nrows_x % 8 == 0 && (uintptr_t) vx % 16 == 0 &&
        ((int64_t) stride_channel_x*(int64_t) sizeof(block_q8_0)) % 16 == 0 && (has_ids || nchannels_dst == 1) &&
        fusion.x_bias == nullptr && fusion.gate == nullptr && fusion.gate_bias == nullptr && fusion.x_scale == nullptr &&
        fusion.gate_scale == nullptr && fusion.gdn_beta == nullptr && fusion.gdn_x == nullptr && fusion.sib_x == nullptr &&
        fusion.sib2_x == nullptr && fusion.x_sigmoid == nullptr && fusion.shared_up == nullptr && fusion.conv.w == nullptr &&
        fusion.ar_pushed == nullptr && !fusion.ar_moe && fusion.q8.dst == nullptr;
}

// the lanes of a row in the one-token kernel for short rows (MMVQ_SHORT_LANES, or a warp for K up to MMVQ_SHORT_MAX_LANES
//   lanes), 0 when it does not take the matmul; the same rule for all of its callers
template <ggml_type type>
static int mmvq_short_lanes(const mmvq_parameter_table_id table_id, const int ncols_x, const int ncols_dst, const int nsamples_dst,
        const bool has_ids, const ggml_cuda_mm_fusion_args_device & fusion) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    if constexpr (qi/vdr > WARP_SIZE) {
        GGML_UNUSED_VARS(table_id, ncols_x, ncols_dst, nsamples_dst, has_ids, fusion);
        return 0;
    } else {
        const bool short_fusion = fusion.gate == nullptr && fusion.shared_up == nullptr && fusion.gate_bias == nullptr && fusion.x_scale == nullptr &&
            fusion.gate_scale == nullptr && fusion.gdn_beta == nullptr && (fusion.sib_x == nullptr || fusion.sib_y != nullptr) &&
            (fusion.x_bias == nullptr || !has_ids);
        // measured on Volta only
        if (table_id != MMVQ_PARAMETERS_VOLTA || ncols_dst != 1 || nsamples_dst != 1 || !short_fusion) {
            return 0;
        }
        const int k_lanes = (ncols_x/qk)*(qi/vdr);
        if (qi/vdr <= MMVQ_SHORT_LANES && k_lanes <= MMVQ_SHORT_LANES) {
            return MMVQ_SHORT_LANES;
        }
        // the warp-per-row kernel has no sibling input (quant_y); a cheap dot product (q8_0: 4 lanes a block) only gains
        //   while a row is one pass of the warp, a K-quant (16 or 32 lanes a super-block) for two
        const int max_lanes = qi/vdr >= MMVQ_SHORT_LANES ? MMVQ_SHORT_MAX_LANES : WARP_SIZE;
        return k_lanes <= max_lanes && fusion.sib_x == nullptr ? WARP_SIZE : 0;
    }
}

// the lanes of a row (mmvq_quant_y_type) in the short kernel that quantizes its own part of y (quant_y), 0 when it does not
//   take the matmul: those of mmvq_short_lanes, also with a MoE sibling, which only quant_y reads (Qwen3.8-Flash's down
//   projections of 160 columns a device take a warp). A warp per row sums as the warp-per-row kernel on a quantize_q8_1 copy
//   does.
static int mmvq_short_quant_y_lanes(const mmvq_parameter_table_id table_id, const ggml_type type, const int ncols_x,
        const int ncols_dst, const int nsamples_dst, const bool has_ids, const ggml_cuda_mm_fusion_args_device & fusion) {
    ggml_cuda_mm_fusion_args_device plain = fusion;
    if (fusion.sib_y != nullptr) {
        plain.sib_x = nullptr;
        plain.sib_y = nullptr;
    }
    switch (type) {
        case GGML_TYPE_Q8_0: return mmvq_short_lanes<GGML_TYPE_Q8_0>(table_id, ncols_x, ncols_dst, nsamples_dst, has_ids, plain);
        case GGML_TYPE_Q4_0: return mmvq_short_lanes<GGML_TYPE_Q4_0>(table_id, ncols_x, ncols_dst, nsamples_dst, has_ids, plain);
        case GGML_TYPE_Q4_1: return mmvq_short_lanes<GGML_TYPE_Q4_1>(table_id, ncols_x, ncols_dst, nsamples_dst, has_ids, plain);
        case GGML_TYPE_Q5_0: return mmvq_short_lanes<GGML_TYPE_Q5_0>(table_id, ncols_x, ncols_dst, nsamples_dst, has_ids, plain);
        case GGML_TYPE_Q5_1: return mmvq_short_lanes<GGML_TYPE_Q5_1>(table_id, ncols_x, ncols_dst, nsamples_dst, has_ids, plain);
        default:             return 0;
    }
}

// the types that take quant_y: q8_0, and with ids q4_0 / q4_1 / q5_0 / q5_1 (the experts' down projection of a mixed file,
//   measured with ids only); GGML_CUDA_NO_MMVQ_Q4_QUANT_Y: q8_0 only, as before
static bool mmvq_quant_y_takes(const ggml_type type, const bool has_ids) {
    static const bool no_q4 = getenv("GGML_CUDA_NO_MMVQ_Q4_QUANT_Y") != nullptr;
    return type == GGML_TYPE_Q8_0 || (has_ids && !no_q4 && mmvq_quant_y_type(type));
}

// the partial sums of a thread over rows of x and gate, a warp a row, as mul_mat_vec_q_moe takes them
template <ggml_type type, int rows>
static __device__ __forceinline__ void mmvq_moe_glu_rows(const void * vx, const void * vgate, const block_q8_1 * y, const int kbx_offset,
        const uint32_t stride_row_x, const uint32_t ncols_x, float * sum, float * sum_gate) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr vec_dot_q_cuda_t vec_dot = get_vec_dot_q_cuda(type, false, false);
    const int kqs = vdr * (threadIdx.x % (qi/vdr));
    for (int kbx = threadIdx.x / (qi/vdr); kbx < (int) ncols_x / qk; kbx += vdr*WARP_SIZE/qi) {
        const int kby = kbx * (qk/QK8_1);
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            sum[i]      += vec_dot(vx,    &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            sum_gate[i] += vec_dot(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
        }
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
// sib_ch: channel 0 is the GLU of the sibling pair sib_x / sib_gate of sib_type, which reads the experts' input (a shared
//   expert, see ggml_cuda_try_defer_glu); first, as a q8_0 pair takes longer than the q4 experts
template <ggml_type type, int c_rows_per_block, bool has_fusion = false, bool sign_dp4a = false, bool sib_ch = false, ggml_type sib_type = type>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    // sign_dp4a: the codebook in shared memory, see mmvq_sign_dp4a_type; every thread copies before any can return
    constexpr bool grid_shared = sign_dp4a && mmvq_sign_dp4a_type(type);
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type, sign_dp4a, grid_shared);
    if constexpr (grid_shared) {
        typename mmvq_iq_grid<type>::T * grid_s = mmvq_iq_grid_shared<type>();
        const int tid = threadIdx.y*blockDim.x + threadIdx.x;
        for (int i = tid; i < mmvq_iq_grid<type>::n; i += blockDim.x*blockDim.y) {
            grid_s[i] = mmvq_iq_grid<type>::table()[i];
        }
        __syncthreads();
    }

    // not on Volta, see ggml_cuda_mmvq_shared_expert_supported
    const bool shared_expert = has_fusion && get_device_table_id() != MMVQ_PARAMETERS_VOLTA && fusion.shared_up &&
        blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const bool sib = sib_ch && blockIdx.y == 0;
    if (sib) {
        vgate          = fusion.sib_gate;
        dst            = fusion.sib_dst;
        stride_col_dst = nrows_x;
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert || sib ? 0 : blockIdx.y - (sib_ch ? 1 : 0);

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    // a negative id skips the expert: the warp reads expert 0 and writes zeros, so no load waits on a branch over the id
    const int32_t  id        = shared_expert || sib ? 0 : ids[channel_dst + token_idx * ids_stride];
    const bool     skip      = id < 0;
    const uint32_t channel_x = skip ? 0 : id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);
    if constexpr (has_fusion) {
        if (fusion.gate_ids != nullptr && !skip) {
            vgate = (const char *) vgate + ((int64_t) fusion.gate_ids[channel_dst + token_idx * ids_stride] - (int64_t) channel_x)*
                stride_channel_x*ggml_cuda_type_traits<type>::bs;
        }
    }

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    // coop: the group past K reads the last block and adds 0
    if constexpr (sib_ch) {
        if (sib) {
            mmvq_moe_glu_rows<sib_type, c_rows_per_block>(fusion.sib_x, vgate, y, kbx_offset, stride_row_x, ncols_x, tmp, tmp_gate);
        } else {
            mmvq_moe_glu_rows<type, c_rows_per_block>(vx, vgate, y, kbx_offset, stride_row_x, ncols_x, tmp, tmp_gate);
        }
    } else if constexpr (mmvq_coop(type)) {
        static_assert(qi/vdr == 16, "two 16-lane groups per warp");
        const int group = threadIdx.x / (qi/vdr);
        for (int kb = threadIdx.x / (qi/vdr) - group; kb < blocks_per_row_x; kb += blocks_per_iter) {
            const bool kb_active = kb + group < blocks_per_row_x;
            const int kbx = kb_active ? kb + group : blocks_per_row_x - 1;
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                const int kbx_i = kbx_offset + i*stride_row_x + kbx;
                const mmvq_q3_K_scales sc = mmvq_q3_K_coop_scales((const block_q3_K *) vx + kbx_i, kqs);
                tmp[i] += vec_dot_q3_K_q8_1_sc<true>(vx, &y[kby], kbx_i, kqs, sc, kb_active);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        const mmvq_q3_K_scales sc_gate = mmvq_q3_K_coop_scales((const block_q3_K *) vgate + kbx_i, kqs);
                        tmp_gate[i] += vec_dot_q3_K_q8_1_sc<true>(vgate, &y[kby], kbx_i, kqs, sc_gate, kb_active);
                    }
                }
            }
        }
    } else {
        for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        // picked with constant indices: indexed by threadIdx.x, tmp and tmp_gate would live in local memory
        float result = tmp[0];
#pragma unroll
        for (int i = 1; i < c_rows_per_block; ++i) {
            if ((int) threadIdx.x == i) {
                result = tmp[i];
            }
        }
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[0];
#pragma unroll
                for (int i = 1; i < c_rows_per_block; ++i) {
                    if ((int) threadIdx.x == i) {
                        gate_value = tmp_gate[i];
                    }
                }
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = skip ? 0.0f : result;
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

// the types whose one-token launches can take an all-reduce fold (each one more kernel per layout); q6_K: the attention
//   output of MiniMax-M3.1, whose all-reduce and norm were two launches in each of its 60 layers; q4_1 and q5_1: dense
//   models quantized for Volta (v100quant --low)
static constexpr bool ggml_cuda_mmvq_ar_fold_type(const ggml_type type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_1;
}

// those whose launches of 2-8 columns can (the verify batch of a draft), with the kernels of small_k and halve_iters off
static constexpr bool ggml_cuda_mmvq_ar_fold_mt_type(const ggml_type type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_1;
}

// the types whose one-token launches can write the q8_1 copy of their output (q8 of mul_mat_vec_q); q8_0: LongCat-Next's
//   dense gate/up GLU before its down projection and MLA's V up-projection before the attention output
static constexpr bool ggml_cuda_mmvq_q8_type(const ggml_type type) {
    return type == GGML_TYPE_Q8_0;
}

// the launch of a q8 kernel: the blocks of a channel (rpb rows each, all of them whole) and then one waiting block per
//   group of 32 rows; false (nothing launched) if the rows do not fill the blocks
template <typename kernel_t, typename... Args>
static bool mul_mat_vec_q_launch_q8(kernel_t kernel, const ggml_cuda_mm_fusion_args_launch & fusion, const int rpb,
        const uint32_t stride_channel_dst, dim3 grid, const dim3 & block_dims, const int nbytes_shared, cudaStream_t stream,
        Args &&... args) {
    if (grid.x*rpb != stride_channel_dst || grid.z != 1) {
        return false;
    }
    ggml_cuda_mmvq_q8_args q8 = fusion.q8;
    q8.block0 = grid.x;
    grid.x += stride_channel_dst/QK8_1;
    ggml_cuda_kernel_launch(kernel, ggml_cuda_kernel_launch_params(grid, block_dims, nbytes_shared, stream), std::forward<Args>(args)..., q8);
    *fusion.q8_written = true;
    return true;
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false, bool wide = false, bool paired = false,
         bool sign_dp4a = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_launch & fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;

    // an all-reduce folded into the launch: one column, whole blocks of an even number of rows, nothing else fused but a
    //   bias, which the pushed rows include
    bool ar_fold = false;
    if constexpr (c_ncols_dst == 1 && small_k && ggml_cuda_mmvq_ar_fold_type(type)) {
        constexpr int rpb = calc_rows_per_block(type, c_ncols_dst, MMVQ_PARAMETERS_VOLTA, small_k,
            calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_VOLTA, small_k, halve_iters));
        const bool bias_only = fusion.gate == nullptr && fusion.gate_bias == nullptr && fusion.x_scale == nullptr &&
            fusion.gate_scale == nullptr && fusion.conv.w == nullptr;
        ar_fold = fusion.ar_pushed != nullptr && ids == nullptr && fusion.sib_x == nullptr && fusion.sib2_x == nullptr &&
                fusion.gdn_x == nullptr && fusion.shared_up == nullptr && bias_only && block_dims.y == (unsigned) rpb && rpb % 2 == 0 &&
                block_nums.x*rpb == stride_col_dst && block_nums.y == 1 && block_nums.z == 1 &&
                get_device_table_id(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) == MMVQ_PARAMETERS_VOLTA;
    }
    // or of 2-8 columns, each pushed by a lane of its own (GGML_CUDA_NO_AR_FOLD_PUSH_MT=1 leaves them to the push kernel)
    constexpr bool ar_fold_mt = c_ncols_dst > 1 && c_ncols_dst <= 8 && !small_k && !halve_iters && !paired && !sign_dp4a &&
        ggml_cuda_mmvq_ar_fold_mt_type(type);
    if constexpr (ar_fold_mt) {
        static const bool disabled = getenv("GGML_CUDA_NO_AR_FOLD_PUSH_MT") != nullptr;
        static_assert(calc_rows_per_block(type, c_ncols_dst, MMVQ_PARAMETERS_VOLTA) == 2, "a line of each column");
        ar_fold = !disabled && fusion.ar_pushed != nullptr && ids == nullptr && fusion.sib_x == nullptr && fusion.sib2_x == nullptr &&
            fusion.gdn_x == nullptr && fusion.shared_up == nullptr && !has_fusion && fusion.conv.w == nullptr && fusion.cat_stride == 0 &&
            block_nums.x*2 == stride_col_dst && stride_col_dst % 4 == 0 && block_nums.y == 1 && block_nums.z == 1 &&
            get_device_table_id(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) == MMVQ_PARAMETERS_VOLTA;
    }

    if constexpr (c_ncols_dst == 1) {
        if (has_fusion && !ar_fold) {
            dim3 grid = block_nums;
            if (ids && fusion.sib_x) {
                grid.y += 1; // the sibling pair, see mul_mat_vec_q
            }
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid, block_dims, nbytes_shared, stream);
            if constexpr (!small_k && !halve_iters && !paired && mmvq_conv_type(type)) {
                if (fusion.conv.w != nullptr) {
                    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, false, false, wide, false, true>, launch_params,
                         vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                         channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                         sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, fusion.conv);
                    return;
                }
            }
            GGML_ASSERT(fusion.conv.w == nullptr);
            if constexpr (!small_k && !halve_iters && !paired && ggml_cuda_mmvq_q8_type(type)) {
                constexpr int rpb = calc_rows_per_block(type, c_ncols_dst, MMVQ_PARAMETERS_VOLTA, false,
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_VOLTA));
                if (fusion.q8.dst != nullptr && !ids && mul_mat_vec_q_launch_q8(
                        mul_mat_vec_q<type, c_ncols_dst, true, false, false, wide, false, false, false, false, false, true>,
                        fusion, rpb, stride_channel_dst, grid, block_dims, nbytes_shared, stream,
                        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride)) {
                    return;
                }
            }
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, wide, paired, false, false, false, sign_dp4a>,
                 launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, fusion.conv);
            return;
        }
    }

    GGML_ASSERT((!has_fusion || ar_fold) && "fusion only supported for ncols_dst=1");
    if constexpr (paired) {
        GGML_ABORT("the paired layout needs a fused gate");
    }

    // an ungated sibling of the experts (the shared expert of a q8_0 down projection) as one more channel
    if constexpr (c_ncols_dst == 1 && type == GGML_TYPE_Q8_0) {
        if (ids && fusion.sib_x != nullptr) {
            dim3 grid = block_nums;
            grid.y += 1;
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, wide, false, false, false, true>,
                launch_params, vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, fusion.conv);
            return;
        }
    }
    GGML_ASSERT(!(ids && fusion.sib_x != nullptr));

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);

    if constexpr ((c_ncols_dst == 1 && small_k && ggml_cuda_mmvq_ar_fold_type(type)) || ar_fold_mt) {
        if (ar_fold) {
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, wide, false, false, true>, launch_params,
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, fusion.ar);
            *fusion.ar_pushed = true;
            return;
        }
    }

    if constexpr (c_ncols_dst == 1 && small_k && !halve_iters && ggml_cuda_mmvq_q8_type(type)) {
        constexpr int rpb = calc_rows_per_block(type, c_ncols_dst, MMVQ_PARAMETERS_VOLTA, true,
            calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_VOLTA, true));
        if (fusion.q8.dst != nullptr && !ids && mul_mat_vec_q_launch_q8(
                mul_mat_vec_q<type, c_ncols_dst, false, true, false, wide, false, false, false, false, false, true>,
                fusion, rpb, stride_channel_dst, block_nums, block_dims, nbytes_shared, stream,
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride)) {
            return;
        }
    }

    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, wide, false, false, false, false, sign_dp4a>,
        launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, fusion.conv);
}

// The wide kernel is compiled only where mmvq_wide can pick it.
template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false, bool paired = false, bool sign_dp4a = false,
         typename... Args>
static void mul_mat_vec_q_switch_wide(const bool wide, Args &&... args) {
    if constexpr (mmvq_wide(type, MMVQ_PARAMETERS_VOLTA, c_ncols_dst)) {
        if (wide) {
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst, small_k, halve_iters, true, paired>(std::forward<Args>(args)...);
            return;
        }
    }
    GGML_UNUSED(wide);
    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, small_k, halve_iters, false, paired, sign_dp4a>(std::forward<Args>(args)...);
}

template <ggml_type type, int rows_per_thread, bool quant_y, int lanes, bool sign_dp4a, ggml_type sib_type, bool coop>
static void mul_mat_vec_q_short_launch_rpt(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y, const uint32_t stride_row_x,
        const uint3 channel_ratio, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const int nchannels_dst, cudaStream_t stream) {
    constexpr int rows_per_block = rows_per_thread*MMVQ_SHORT_NWARPS*(WARP_SIZE/lanes);
    // and the sibling, see mul_mat_vec_q_short
    const dim3 block_nums((nrows_x + rows_per_block - 1) / rows_per_block, nchannels_dst + (ids && fusion.sib_x ? 1 : 0), 1);
    const dim3 block_dims(WARP_SIZE, MMVQ_SHORT_NWARPS, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
    // a sibling of another type comes with ids, which take no fused op
    if constexpr (sib_type == type) {
        if (fusion.x_bias != nullptr || fusion.x_sigmoid != nullptr) {
            ggml_cuda_kernel_launch(mul_mat_vec_q_short<type, rows_per_thread, true, quant_y, lanes, sign_dp4a, type, coop>, launch_params,
                vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, stride_row_x, channel_ratio, stride_channel_x,
                stride_channel_y, stride_channel_dst);
            return;
        }
    }
    GGML_ASSERT(fusion.x_bias == nullptr && fusion.x_sigmoid == nullptr);
    ggml_cuda_kernel_launch(mul_mat_vec_q_short<type, rows_per_thread, false, quant_y, lanes, sign_dp4a, sib_type, coop>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, stride_row_x, channel_ratio, stride_channel_x,
        stride_channel_y, stride_channel_dst);
}

// as many rows per thread as keep 8 blocks per SM (Ornith experts, 8 x 2048 rows of K 128: 1/2/4/8 rows 6.3/6.0/6.3/7.8 us)
template <ggml_type type, bool quant_y, int lanes, bool sign_dp4a, ggml_type sib_type>
static void mul_mat_vec_q_short_launch_lanes(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y, const uint32_t stride_row_x,
        const uint3 channel_ratio, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const int nchannels_dst, const int nsm, cudaStream_t stream,
        const ggml_cuda_mm_fusion_args_launch * fold = nullptr) {
    using coop_t = std::true_type;
    using lane_t = std::false_type;
    // quant_y rows of 8 ints (q4_0 / q4_1 of K 128, q8_0 of K 64) take 8 lanes: 4 rows a warp pass, no idle lanes. Those and
    //   the q8_0 rows of K 128 quantize y as a warp, see mmvq_quant_y_dot; GGML_CUDA_NO_MMVQ_COOP: each lane its own floats
    static const bool no_coop = getenv("GGML_CUDA_NO_MMVQ_COOP") != nullptr;
    constexpr int half_lanes = MMVQ_SHORT_LANES/2;
    constexpr int lanes_qk   = ggml_cuda_type_traits<type>::qi/get_vdr_mmvq(type);
    constexpr int k_half     = quant_y ? half_lanes/lanes_qk*ggml_cuda_type_traits<type>::qk : 0;
    [[maybe_unused]] const bool half = quant_y && lanes == MMVQ_SHORT_LANES && (int) ncols_x == k_half;
    [[maybe_unused]] const bool coop = quant_y && lanes == MMVQ_SHORT_LANES && (half || ncols_x == 4*WARP_SIZE) && !no_coop;
    static_assert(!quant_y || k_half == (type == GGML_TYPE_Q8_0 ? 2 : 4)*WARP_SIZE, "rows of 8 ints of K 64 or 128");
    // the MoE all-reduce folded in: the sibling (the shared expert) and nothing else fused
    if constexpr (quant_y) {
        if (fold != nullptr && fold->ar_moe && fold->ar_pushed != nullptr && ids != nullptr && fusion.sib_x != nullptr &&
                fusion.x_bias == nullptr && fusion.x_sigmoid == nullptr && nrows_x % MMVQ_SHORT_AR_ROWS == 0 &&
                fold->ar_n_used == nchannels_dst && nchannels_dst <= MMVQ_SHORT_AR_MAX_EXPERTS) {
            ggml_cuda_ar_fold_moe_args m;
            m.ar      = fold->ar;
            m.weights = fold->ar_weights;
            m.gate    = fold->ar_gate;
            m.n_used  = fold->ar_n_used;
            m.stride_token_y   = fold->ar_stride_token_y;
            m.stride_token_ids = fold->ar_stride_token_ids;
            const int  n_tokens = fold->ar_n_tokens;
            const dim3 block_dims(WARP_SIZE, nchannels_dst + 1, 1);
            const auto launch_rows = [&](auto lanes_tag, auto sib_lanes_tag, auto coop_tag, auto rows_tag) {
                constexpr int  l = decltype(lanes_tag)::value;
                constexpr int  s = decltype(sib_lanes_tag)::value;
                constexpr bool c = decltype(coop_tag)::value;
                constexpr int  r = decltype(rows_tag)::value;
                GGML_ASSERT(nrows_x % r == 0);
                const dim3 block_nums(nrows_x / r, n_tokens, 1);
                const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
                if (nchannels_dst + 1 <= 9) {
                    ggml_cuda_kernel_launch(mul_mat_vec_q_short_ar_moe<type, sib_type, l, s, c, 9, r>, launch_params, vx, vy, ids,
                        fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_channel_x, stride_channel_y, stride_channel_dst, m);
                } else {
                    ggml_cuda_kernel_launch(mul_mat_vec_q_short_ar_moe<type, sib_type, l, s, c, MMVQ_SHORT_AR_MAX_EXPERTS + 1, r>,
                        launch_params, vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_channel_x,
                        stride_channel_y, stride_channel_dst, m);
                }
            };
            const auto launch = [&](auto lanes_tag, auto sib_lanes_tag, auto coop_tag) {
                if (n_tokens == 1) {
                    launch_rows(lanes_tag, sib_lanes_tag, coop_tag, std::integral_constant<int, MMVQ_SHORT_AR_ROWS>{});
                } else if (n_tokens == 2) {
                    launch_rows(lanes_tag, sib_lanes_tag, coop_tag, std::integral_constant<int, 2*MMVQ_SHORT_AR_ROWS>{});
                } else {
                    launch_rows(lanes_tag, sib_lanes_tag, coop_tag, std::integral_constant<int, MMVQ_SHORT_AR_MT_ROWS>{});
                }
            };
            // the experts' and the sibling's warps take their own lanes (a q8_0 sibling of q4 rows of K 128: 16)
            bool launched = false;
            if constexpr (lanes == MMVQ_SHORT_LANES) {
                if (half) {
                    constexpr int sl = sib_type == type ? half_lanes : lanes;
                    if (coop) {
                        launch(std::integral_constant<int, half_lanes>{}, std::integral_constant<int, sl>{}, coop_t{});
                    } else {
                        launch(std::integral_constant<int, half_lanes>{}, std::integral_constant<int, sl>{}, lane_t{});
                    }
                    launched = true;
                } else if constexpr (type == GGML_TYPE_Q8_0) {
                    if (coop) {
                        launch(std::integral_constant<int, lanes>{}, std::integral_constant<int, lanes>{}, coop_t{});
                        launched = true;
                    }
                }
            }
            if (!launched) {
                launch(std::integral_constant<int, lanes>{}, std::integral_constant<int, lanes>{}, lane_t{});
            }
            *fold->ar_pushed = true;
            return;
        }
    }
    const auto launch = [&](auto lanes_tag, auto coop_tag) {
        constexpr int  l = decltype(lanes_tag)::value;
        constexpr bool c = decltype(coop_tag)::value;
        constexpr int rows_per_slice = MMVQ_SHORT_NWARPS*(WARP_SIZE/l);
        const auto nblocks = [&](int rpt) {
            return int64_t((nrows_x + rpt*rows_per_slice - 1) / (rpt*rows_per_slice)) * nchannels_dst;
        };
        if (nblocks(4) >= 8*nsm) {
            mul_mat_vec_q_short_launch_rpt<type, 4, quant_y, l, sign_dp4a, sib_type, c>(vx, vy, ids, fusion, dst, ncols_x, nrows_x,
                nchannels_y, stride_row_x, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, nchannels_dst, stream);
        } else if (nblocks(2) >= 8*nsm) {
            mul_mat_vec_q_short_launch_rpt<type, 2, quant_y, l, sign_dp4a, sib_type, c>(vx, vy, ids, fusion, dst, ncols_x, nrows_x,
                nchannels_y, stride_row_x, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, nchannels_dst, stream);
        } else {
            mul_mat_vec_q_short_launch_rpt<type, 1, quant_y, l, sign_dp4a, sib_type, c>(vx, vy, ids, fusion, dst, ncols_x, nrows_x,
                nchannels_y, stride_row_x, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, nchannels_dst, stream);
        }
    };
    // a q8_0 sibling takes the q4 rows' lanes here: 16
    if constexpr (lanes == MMVQ_SHORT_LANES && quant_y) {
        if constexpr (sib_type == type) {
            if (half) {
                if (coop) {
                    launch(std::integral_constant<int, half_lanes>{}, coop_t{});
                } else {
                    launch(std::integral_constant<int, half_lanes>{}, lane_t{});
                }
                return;
            }
        }
        if constexpr (type == GGML_TYPE_Q8_0 || sib_type != type) {
            if (coop) {
                launch(std::integral_constant<int, lanes>{}, coop_t{});
                return;
            }
        }
    }
    launch(std::integral_constant<int, lanes>{}, lane_t{});
}

// lanes from mmvq_short_lanes; sib_type: see mul_mat_vec_q_short
template <ggml_type type, bool quant_y = false, bool sign_dp4a = false, ggml_type sib_type = type>
static void mul_mat_vec_q_short_launch(const int lanes,
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y, const uint32_t stride_row_x,
        const uint3 channel_ratio, const uint32_t stride_channel_x, const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst, const int nchannels_dst, const int nsm, cudaStream_t stream,
        const ggml_cuda_mm_fusion_args_launch * fold = nullptr) {
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    if (lanes == WARP_SIZE) {
        mul_mat_vec_q_short_launch_lanes<type, quant_y, WARP_SIZE, sign_dp4a, sib_type>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y,
            stride_row_x, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, nchannels_dst, nsm, stream, fold);
        return;
    }
    if constexpr (qi/vdr <= MMVQ_SHORT_LANES) {
        GGML_ASSERT(lanes == MMVQ_SHORT_LANES);
        mul_mat_vec_q_short_launch_lanes<type, quant_y, MMVQ_SHORT_LANES, sign_dp4a, sib_type>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y,
            stride_row_x, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, nchannels_dst, nsm, stream, fold);
    } else {
        GGML_ABORT("no 16-lane short kernel for this type");
    }
}

// the quant_y launch of src0's type, with a sibling of sib_type (its own or, for q4_0 / q4_1, q8_0)
template <typename... Args>
static void mul_mat_vec_q_short_quant_y_launch(const ggml_type type, const ggml_type sib_type, const int lanes, Args &&... args) {
    switch (type) {
        case GGML_TYPE_Q8_0:
            GGML_ASSERT(sib_type == type);
            mul_mat_vec_q_short_launch<GGML_TYPE_Q8_0, true>(lanes, std::forward<Args>(args)...);
            break;
        case GGML_TYPE_Q4_0:
            if (sib_type == GGML_TYPE_Q8_0) {
                mul_mat_vec_q_short_launch<GGML_TYPE_Q4_0, true, false, GGML_TYPE_Q8_0>(lanes, std::forward<Args>(args)...);
            } else {
                GGML_ASSERT(sib_type == type);
                mul_mat_vec_q_short_launch<GGML_TYPE_Q4_0, true>(lanes, std::forward<Args>(args)...);
            }
            break;
        case GGML_TYPE_Q4_1:
            if (sib_type == GGML_TYPE_Q8_0) {
                mul_mat_vec_q_short_launch<GGML_TYPE_Q4_1, true, false, GGML_TYPE_Q8_0>(lanes, std::forward<Args>(args)...);
            } else {
                GGML_ASSERT(sib_type == type);
                mul_mat_vec_q_short_launch<GGML_TYPE_Q4_1, true>(lanes, std::forward<Args>(args)...);
            }
            break;
        case GGML_TYPE_Q5_0:
            if (sib_type == GGML_TYPE_Q8_0) {
                mul_mat_vec_q_short_launch<GGML_TYPE_Q5_0, true, false, GGML_TYPE_Q8_0>(lanes, std::forward<Args>(args)...);
            } else {
                GGML_ASSERT(sib_type == type);
                mul_mat_vec_q_short_launch<GGML_TYPE_Q5_0, true>(lanes, std::forward<Args>(args)...);
            }
            break;
        case GGML_TYPE_Q5_1:
            if (sib_type == GGML_TYPE_Q8_0) {
                mul_mat_vec_q_short_launch<GGML_TYPE_Q5_1, true, false, GGML_TYPE_Q8_0>(lanes, std::forward<Args>(args)...);
            } else {
                GGML_ASSERT(sib_type == type);
                mul_mat_vec_q_short_launch<GGML_TYPE_Q5_1, true>(lanes, std::forward<Args>(args)...);
            }
            break;
        default:
            GGML_ABORT("no quant_y kernel for this type");
    }
}

bool ggml_cuda_mul_mat_vec_q_moe_glu_sibling(const ggml_type type) {
    return get_device_table_id(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) == MMVQ_PARAMETERS_VOLTA &&
        (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1);
}

// several tokens of the experts' GLU with that of a sibling pair, 2 rows per block (see sib_ch of mul_mat_vec_q_moe)
template <typename... Args>
static void mul_mat_vec_q_moe_glu_sibling_launch(const ggml_type type, const ggml_type sib_type, const int nrows_x, const int n_used,
        const int n_tokens, cudaStream_t stream, Args... args) {
    GGML_ASSERT(nrows_x % 2 == 0 && ggml_cuda_mul_mat_vec_q_moe_glu_sibling(type) && (sib_type == type || sib_type == GGML_TYPE_Q8_0));
    const ggml_cuda_kernel_launch_params launch_params = {dim3(nrows_x/2, n_used + 1, 1), dim3(WARP_SIZE, n_tokens, 1), 0, stream};
    const auto launch = [&](auto type_tag) {
        constexpr ggml_type t = (ggml_type) decltype(type_tag)::value;
        if (sib_type == t) {
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe<t, 2, true, false, true, t>, launch_params, args...);
        } else {
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe<t, 2, true, false, true, GGML_TYPE_Q8_0>, launch_params, args...);
        }
    };
    switch (type) {
        case GGML_TYPE_Q8_0: launch(std::integral_constant<int, GGML_TYPE_Q8_0>{}); break;
        case GGML_TYPE_Q4_0: launch(std::integral_constant<int, GGML_TYPE_Q4_0>{}); break;
        case GGML_TYPE_Q4_1: launch(std::integral_constant<int, GGML_TYPE_Q4_1>{}); break;
        case GGML_TYPE_Q5_0: launch(std::integral_constant<int, GGML_TYPE_Q5_0>{}); break;
        case GGML_TYPE_Q5_1: launch(std::integral_constant<int, GGML_TYPE_Q5_1>{}); break;
        default: GGML_ABORT("fatal error");
    }
}

template <ggml_type type, bool sign_dp4a>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;

    const auto launch = [&](auto rows_per_block_tag) {
        constexpr int rows_per_block = decltype(rows_per_block_tag)::value;
        const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
        const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
        const dim3 block_dims(warp_size, ncols_dst);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        if (has_fusion) {
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, true, sign_dp4a>, launch_params,
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, ids_stride);
        } else {
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, false, sign_dp4a>, launch_params,
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, ids_stride);
        }
    };

    // 2 rows per block gives best perf based on tuning. A row that one pass of a warp covers (a split expert's K slice:
    //   Qwen3.8-Flash's down projection, 160 columns) leaves a block of 2 rows a vec_dot or two per lane, and the grid is
    //   bound by block launches; there 8 rows per block (each row sums as with 2). The kernel reads its rows unbounded,
    //   so only for whole blocks of rows.
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    static const bool no_short = getenv("GGML_CUDA_MMVQ_MOE_NO_SHORT") != nullptr;
    if (!no_short && (int64_t) (ncols_x/qk) <= vdr*warp_size/qi && nrows_x % 8 == 0) {
        launch(std::integral_constant<int, 8>{});
    } else {
        launch(std::integral_constant<int, 2>{});
    }
}

// On Volta the rows sharing a block reuse the activations and keep more loads in flight at any K, and
// each row still sums in the same order. It only loses once the grid drops below ~8 blocks per SM
// (measured, one token: q4_K 17408x5120 -17%, MoE mxfp4 512x4096 x6 -17%, q8_0 256x4096 +15%).
static bool mmvq_volta_multi_row(const int cc, const int nwarps, const int64_t nrows_x, const int64_t nchannels_dst,
        const int64_t nsamples_dst, const int min_blocks_per_sm = 8) {
    const bool is_nvidia_volta = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA && cc < GGML_CUDA_CC_TURING;
    if (!is_nvidia_volta || nwarps <= 1) {
        return false;
    }
    const int64_t nblocks = int64_t((nrows_x + nwarps - 1) / nwarps) * nchannels_dst * nsamples_dst;
    return nblocks >= min_blocks_per_sm*ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
}

// Where several rows in a block are slower, by type and arch.
static bool mmvq_small_k_is_slow(const ggml_type type, const int cc, const int64_t ncols_dst) {
    constexpr std::array<ggml_type, 2> iq_slow_turing = {
        GGML_TYPE_IQ3_XXS,
        GGML_TYPE_IQ3_S,
    };
    constexpr std::array<ggml_type, 8> iq_slow_other = {
        GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
        GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
    };
    constexpr std::array<ggml_type, 3> slow_pascal = {
        GGML_TYPE_IQ3_S,
        GGML_TYPE_Q2_K,
        GGML_TYPE_Q3_K,
    };

    const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
    const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

    if (is_nvidia_turing_plus) {
        return ncols_dst == 1 && std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end();
    }
    return (ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
        (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
        GGML_CUDA_CC_IS_RDNA(cc);
}

// whether the conv epilogue keeps the occupancy of the plain fused kernel, see mmvq_conv_min_blocks: on Volta for the types
//   whose plain kernel fits 56 registers (q4_K, 72 -> 80 registers, a block less per SM: tg -0.3% with the fold)
bool ggml_cuda_mmvq_conv_epilogue_pays(enum ggml_type type, int cc) {
    const bool is_nvidia_volta = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA && cc < GGML_CUDA_CC_TURING;
    return is_nvidia_volta && mmvq_conv_type(type);
}

bool ggml_cuda_should_fuse_mmvq_gate(enum ggml_type type, int cc, int64_t nrows_x, int64_t nchannels_dst, int64_t nsamples_dst,
        bool mul_mat_id) {
    const int nwarps = calc_nwarps(type, 1, get_device_table_id(cc));
    if (!mmvq_volta_multi_row(cc, nwarps, nrows_x, nchannels_dst, nsamples_dst) || mmvq_small_k_is_slow(type, cc, 1)) {
        return true;
    }
    // Here the plain kernel keeps 4 rows per block. A dense GEMV then fuses in the paired layout, which keeps them (with
    //   one row per block it was slower than two launches: one token, q4_K 15360x3840 +11%). A MUL_MAT_ID fuses with one
    //   row per block, which wins on small grids, where the saved launches weigh the most (qwen35moe 512x2048 x8 experts:
    //   -1% ms/token end to end), and loses on big ones (q4_K 2048x4096 x6 +9%). Q3_K is slower so at any size.
    if (!mul_mat_id) {
        return true;
    }
    if (type == GGML_TYPE_Q3_K) {
        return false;
    }
    const int64_t nblocks = (nrows_x + nwarps - 1)/nwarps * nchannels_dst * nsamples_dst;
    return nblocks <= 16*ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
}

template <ggml_type type, bool sign_dp4a = false>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_launch & fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    // the wider threads only pay where the plain kernel takes 2 or more iterations of K: on shorter rows, such as the
    //   experts of a split MoE, they leave most of the block idle
    const auto use_wide = [&](int c_ncols_dst) {
        return mmvq_wide(type, table_id, c_ncols_dst) && blocks_per_row_x > calc_nwarps(type, c_ncols_dst, table_id) * blocks_per_iter_1warp;
    };

    // the rows of the launch: those of the siblings run in the same blocks
    const int64_t nrows_launch = nrows_x + (has_ids ? 0 :
        (fusion.sib_x ? fusion.sib_nrows : 0) + (fusion.sib2_x ? fusion.sib2_nrows : 0) + (fusion.gdn_x ? fusion.gdn_nrows : 0));

    // Whether the plain kernel puts several rows in a block.
    const auto multi_row = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        const int  bpi    = use_wide(c_ncols_dst) ? get_vdr_mmvq_wide(type) * warp_size / qi : blocks_per_iter_1warp;
        bool       use    = nwarps > 1 && blocks_per_row_x < nwarps * bpi;

        // a row of one K iteration loads too little per block alone, which pays down to 4 blocks per SM (q8_0 2048x1024,
        //   Ornith's ssm_out and attn_output per device: 7.0 -> 5.8 us in situ)
        const int min_blocks_per_sm = blocks_per_row_x <= nwarps * bpi ? 4 : 8;
        if (c_ncols_dst == 1 && mmvq_volta_multi_row(cc, nwarps, nrows_launch, nchannels_dst, nsamples_dst, min_blocks_per_sm)) {
            use = true;
        }

        return use && !mmvq_small_k_is_slow(type, cc, ncols_dst);
    };

    // On Volta a fused gate never keeps several rows per block in one thread: it doubles the sums each row keeps live,
    //   several rows then cut the occupancy (q4_K: 91 registers at 4 rows, 64 at 2, 48 at 1; qwen35moe experts 512x2048
    //   x8, ms/token end to end: 1 row -1.1% vs 2 rows, -3.9% vs 4 rows). A dense one takes the paired layout instead,
    //   with the rows of the plain kernel; the experts of a MUL_MAT_ID keep one row per block.
    const bool is_nvidia_volta = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA && cc < GGML_CUDA_CC_TURING;
    const bool volta_gate      = is_nvidia_volta && fusion.gate != nullptr;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        return multi_row(c_ncols_dst) && !volta_gate && fusion.conv.w == nullptr;
    };
    const bool use_paired = volta_gate && !has_ids && ncols_dst == 1 && multi_row(1) && fusion.gdn_x == nullptr;

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids || fusion.conv.w != nullptr) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    // the siblings' rows after those of x in a launch of 2 to 8 columns, see mul_mat_vec_q
    const auto sibling_rows = [&](std::pair<dim3, dim3> & dims, const int c_ncols_dst) {
        ggml_cuda_mm_fusion_args_launch fusion_rows = fusion;
        const int rpb = calc_rows_per_block(type, c_ncols_dst, table_id);
        if (!has_ids && fusion.sib_x != nullptr) {
            fusion_rows.sib_block0 = dims.first.x;
            dims.first.x += (fusion.sib_nrows + rpb - 1) / rpb;
        }
        if (!has_ids && fusion.sib2_x != nullptr) {
            fusion_rows.sib2_block0 = dims.first.x;
            dims.first.x += (fusion.sib2_nrows + rpb - 1) / rpb;
        }
        if (!has_ids && fusion.gdn_x != nullptr) {
            fusion_rows.gdn_block0 = dims.first.x;
            dims.first.x += (fusion.gdn_nrows + rpb - 1) / rpb;
        }
        return fusion_rows;
    };

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type, sign_dp4a>(
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    switch (ncols_dst) {
        case 1: {
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag, auto paired_tag) {
                constexpr bool c_small_k = decltype(small_k_tag)::value;
                constexpr bool c_paired  = decltype(paired_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, false);

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;

                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                        nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                if constexpr (c_paired) {
                    dims.second.y *= 2;
                }
                // the sibling's rows after those of x, see mul_mat_vec_q
                ggml_cuda_mm_fusion_args_launch fusion_rows = fusion;
                const int rpb = calc_rows_per_block(type, c_ncols_dst, table_id, c_small_k,
                    calc_nwarps(type, c_ncols_dst, table_id, c_small_k, c_halve_iters));
                if (!has_ids && fusion.sib_x != nullptr) {
                    fusion_rows.sib_block0 = dims.first.x;
                    dims.first.x += (fusion.sib_nrows + rpb - 1) / rpb;
                }
                if (!has_ids && fusion.sib2_x != nullptr) {
                    fusion_rows.sib2_block0 = dims.first.x;
                    dims.first.x += (fusion.sib2_nrows + rpb - 1) / rpb;
                }
                if (!has_ids && fusion.gdn_x != nullptr) {
                    fusion_rows.gdn_block0 = dims.first.x;
                    dims.first.x += (fusion.gdn_nrows + rpb - 1) / rpb;
                }
                mul_mat_vec_q_switch_wide<type, c_ncols_dst, c_small_k, c_halve_iters, c_paired, sign_dp4a>(use_wide(c_ncols_dst),
                    vx, vy, ids, fusion_rows, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            };

            if constexpr (type == GGML_TYPE_Q8_0) {
                if (mmvq_staged<type>(table_id, vx, ncols_x, nrows_x, stride_row_x, stride_channel_x, nsamples_dst, has_ids,
                        nchannels_dst, fusion)) {
                    const dim3   block_nums((nrows_x + MMVQ_STAGED_ROWS - 1)/MMVQ_STAGED_ROWS, nchannels_dst, 1);
                    const dim3   block_dims(WARP_SIZE, MMVQ_STAGED_ROWS/8, 1);
                    const size_t smem = MMVQ_STAGED_ROWS*(ncols_x/QK8_0)*sizeof(block_q8_0);
                    mul_mat_vec_q8_0_staged<<<block_nums, block_dims, smem, stream>>>(vx, vy, ids, dst, ncols_x/QK8_0, nrows_x,
                        nchannels_y_fd, stride_channel_x, stride_channel_y, stride_channel_dst);
                    CUDA_CHECK(cudaGetLastError());
                    break;
                }
            }

            if (const int short_lanes = mmvq_short_lanes<type>(table_id, ncols_x, c_ncols_dst, nsamples_dst, has_ids, fusion)) {
                mul_mat_vec_q_short_launch<type, false, sign_dp4a>(short_lanes, vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, nchannels_dst,
                    ggml_cuda_info().devices[device].nsm, stream);
                break;
            }

            if (use_paired) {
                launch(std::true_type{},  std::false_type{}, std::true_type{});
            } else if (should_use_small_k(c_ncols_dst)) {
                launch(std::true_type{},  std::false_type{}, std::false_type{});
            } else if (should_halve_iters()) {
                launch(std::false_type{}, std::true_type{},  std::false_type{});
            } else {
                launch(std::false_type{}, std::false_type{}, std::false_type{});
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            const ggml_cuda_mm_fusion_args_launch fusion_rows = sibling_rows(dims, c_ncols_dst);
            mul_mat_vec_q_switch_wide<type, c_ncols_dst, false, false, false, sign_dp4a && c_ncols_dst <= mmvq_sign_dp4a_max_cols>(use_wide(c_ncols_dst), vx, vy, ids, fusion_rows, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            const ggml_cuda_mm_fusion_args_launch fusion_rows = sibling_rows(dims, c_ncols_dst);
            mul_mat_vec_q_switch_wide<type, c_ncols_dst, false, false, false, sign_dp4a && c_ncols_dst <= mmvq_sign_dp4a_max_cols>(use_wide(c_ncols_dst), vx, vy, ids, fusion_rows, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            const ggml_cuda_mm_fusion_args_launch fusion_rows = sibling_rows(dims, c_ncols_dst);
            mul_mat_vec_q_switch_wide<type, c_ncols_dst, false, false, false, sign_dp4a && c_ncols_dst <= mmvq_sign_dp4a_max_cols>(use_wide(c_ncols_dst), vx, vy, ids, fusion_rows, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            const ggml_cuda_mm_fusion_args_launch fusion_rows = sibling_rows(dims, c_ncols_dst);
            mul_mat_vec_q_switch_wide<type, c_ncols_dst, false, false, false, sign_dp4a && c_ncols_dst <= mmvq_sign_dp4a_max_cols>(use_wide(c_ncols_dst), vx, vy, ids, fusion_rows, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            const ggml_cuda_mm_fusion_args_launch fusion_rows = sibling_rows(dims, c_ncols_dst);
            mul_mat_vec_q_switch_wide<type, c_ncols_dst, false, false, false, sign_dp4a && c_ncols_dst <= mmvq_sign_dp4a_max_cols>(use_wide(c_ncols_dst), vx, vy, ids, fusion_rows, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            const ggml_cuda_mm_fusion_args_launch fusion_rows = sibling_rows(dims, c_ncols_dst);
            mul_mat_vec_q_switch_wide<type, c_ncols_dst, false, false, false, sign_dp4a && c_ncols_dst <= mmvq_sign_dp4a_max_cols>(use_wide(c_ncols_dst), vx, vy, ids, fusion_rows, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            const ggml_cuda_mm_fusion_args_launch fusion_rows = sibling_rows(dims, c_ncols_dst);
            mul_mat_vec_q_switch_wide<type, c_ncols_dst, false, false, false, sign_dp4a && c_ncols_dst <= mmvq_sign_dp4a_max_cols>(use_wide(c_ncols_dst), vx, vy, ids, fusion_rows, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

// GGML_CUDA_NO_IQ_SIGN_DP4A: the IQ grid types negate the bytes of a grid entry as before, see mmvq_sign_dp4a_type
static bool mmvq_sign_dp4a_enabled() {
    static const bool enabled = getenv("GGML_CUDA_NO_IQ_SIGN_DP4A") == nullptr;
    return enabled;
}

template <ggml_type type, typename... Args>
static void mul_mat_vec_q_switch_sign_dp4a(Args &&... args) {
    if constexpr (mmvq_sign_dp4a_type(type)) {
        if (mmvq_sign_dp4a_enabled()) {
            mul_mat_vec_q_switch_ncols_dst<type, true>(std::forward<Args>(args)...);
            return;
        }
    }
    mul_mat_vec_q_switch_ncols_dst<type, false>(std::forward<Args>(args)...);
}

// one token of q4_0 / q4_1 experts with a gate and a q8_0 sibling pair (the shared expert's GLU, see
//   ggml_cuda_mul_mat_vec_q_glu_sibling): the plain fused kernel, whose sibling channel sums as the q8_0 one would
template <ggml_type type>
static void mul_mat_vec_q_glu_sibling_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_launch & fusion, float * dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_y, const int nchannels_dst, const int stride_channel_x, const int stride_channel_y,
        const int stride_channel_dst, const int ids_stride, cudaStream_t stream) {
    const int device    = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id = get_device_table_id(ggml_cuda_info().devices[device].cc);
    GGML_ASSERT(table_id == MMVQ_PARAMETERS_VOLTA && ids && fusion.gate && fusion.sib_x && fusion.sib_gate);
    GGML_ASSERT(!mmvq_wide(type, table_id, 1) && fusion.conv.w == nullptr && fusion.shared_up == nullptr);

    std::pair<dim3, dim3> dims = calc_launch_params<type>(1, nrows_x, nchannels_dst, 1, warp_size, table_id);
    dims.first.y += 1; // the sibling pair, see mul_mat_vec_q

    // the q8_0 rows take the wide threads where its own launch does, see use_wide in mul_mat_vec_q_switch_ncols_dst
    constexpr ggml_type ts = GGML_TYPE_Q8_0;
    const bool sib_wide = mmvq_wide(ts, table_id, 1) &&
        ncols_x/QK8_0 > calc_nwarps(ts, 1, table_id) * (get_vdr_mmvq(ts)*warp_size/QI8_0);

    const uint3 nchannels_y_fd = init_fastdiv_values(nchannels_y);
    const uint3 one_fd         = init_fastdiv_values(1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(dims.first, dims.second, 0, stream);
    const auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, launch_params, vx, vy, ids, fusion, dst, (uint32_t) ncols_x, nchannels_y_fd,
            (uint32_t) stride_row_x, (uint32_t) stride_col_y, (uint32_t) stride_col_dst, make_uint3(0, 0, 0),
            (uint32_t) stride_channel_x, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst, one_fd,
            (uint32_t) 0, (uint32_t) 0, (uint32_t) 0, (uint32_t) ids_stride, fusion.conv);
    };
    if (sib_wide) {
        launch(mul_mat_vec_q<type, 1, true, false, false, false, false, false, false, false, false, false, ts, true>);
    } else {
        launch(mul_mat_vec_q<type, 1, true, false, false, false, false, false, false, false, false, false, ts, false>);
    }
}

bool ggml_cuda_mul_mat_vec_q_glu_sibling(const ggml_tensor * x, const ggml_tensor * sib) {
    if (sib->type == x->type) {
        return sib->ne[0] == x->ne[0] && sib->ne[1] == x->ne[1] && sib->nb[1] == x->nb[1];
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return (x->type == GGML_TYPE_Q4_0 || x->type == GGML_TYPE_Q4_1 || x->type == GGML_TYPE_Q5_0 || x->type == GGML_TYPE_Q5_1) &&
        sib->type == GGML_TYPE_Q8_0 &&
        get_device_table_id(cc) == MMVQ_PARAMETERS_VOLTA && sib->ne[0] == x->ne[0] && sib->ne[1] == x->ne[1] &&
        sib->nb[1]/ggml_type_size(sib->type) == x->nb[1]/ggml_type_size(x->type) && sib->nb[0] == ggml_type_size(sib->type);
}

static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_launch & fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_sign_dp4a<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_sign_dp4a<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_sign_dp4a<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_sign_dp4a<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_sign_dp4a<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// the q8_1 copy of src1 that the matvecs read, at the padded row length: made here unless a matmul before or the kernel that wrote
//   src1 left it
static const char * mmvq_src1_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, cudaStream_t stream) {
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    const int64_t ts   = ggml_type_size(src1->type);
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1;

    // quantize_row_q8_1_cuda does not take src0, so the result only depends on src1 and the padded
    // width: reuse it when a later matmul reads the same input, e.g. the q/k/v projections. A view of
    // the same rows of the same tensor reads the same bytes, e.g. the MUL_MAT_ID reshape of a norm
    // that the shared expert reads as it is.
    //   Several tokens: [ne0, 1, T] (MUL_MAT_ID) and [ne0, T] are the same rows in the same order, as is the copy.
    const ggml_tensor * src1_owner = src1->view_src ? src1->view_src : src1;
    auto & cached = ctx.q8_1_inputs[src1->data];
    const auto rows_in_order = [](const auto * ne, const auto * nb) {
        return int64_t(nb[2]) == int64_t(ne[1])*int64_t(nb[1]) && int64_t(nb[3]) == int64_t(ne[2])*int64_t(nb[2]);
    };
    const bool same_rows = cached.ne[0] == src1->ne[0] && int64_t(cached.nb[0]) == int64_t(src1->nb[0]) &&
        int64_t(cached.nb[1]) == int64_t(src1->nb[1]) &&
        cached.ne[1]*cached.ne[2]*cached.ne[3] == src1->ne[1]*src1->ne[2]*src1->ne[3] &&
        rows_in_order(cached.ne, cached.nb) && rows_in_order(src1->ne, src1->nb);
    const bool reuse = cached.buf && cached.src1 == src1_owner && cached.ne_padded == ne10_padded &&
        cached.stream_no == ctx.curr_stream_no &&
        ((std::equal(std::begin(cached.ne), std::end(cached.ne), src1->ne) &&
          std::equal(std::begin(cached.nb), std::end(cached.nb), src1->nb)) || same_rows);

    if (!reuse) {
        cached.buf = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), nbytes_src1_q8_1);
        cached.src1      = src1_owner;
        cached.ne_padded = ne10_padded;
        cached.stream_no = ctx.curr_stream_no;
        std::copy_n(src1->ne, GGML_MAX_DIMS, cached.ne);
        std::copy_n(src1->nb, GGML_MAX_DIMS, cached.nb);

        const int64_t s11 = src1->nb[1] / ts;
        const int64_t s12 = src1->nb[2] / ts;
        const int64_t s13 = src1->nb[3] / ts;
        quantize_row_q8_1_cuda(src1->data, src1->type, cached.buf->get(), ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
    }

    return cached.buf->get();
}

static void ggml_cuda_mul_mat_vec_q_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, const int src1_rot) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_launch fusion_local{};

    // with ids, the input of a sibling channel read by the plain kernel (ggml_cuda_mul_mat_vec_q_moe_sibling)
    const ggml_tensor * sib_y_row = nullptr;

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= ggml_cuda_mmvq_get_mmid_max_batch(src0->type, cc));
        // past one column only sibling rows
        GGML_ASSERT(  ids || dst->ne[1] == 1 || (fusion->sib && !fusion->gate && !fusion->x_bias && !fusion->gate_bias &&
            !fusion->x_scale && !fusion->gate_scale && !fusion->x_sigmoid && !fusion->gdn_beta && !fusion->sib_gate &&
            !fusion->sib_y && !fusion->shared_up));
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            // the shared expert takes the channel past the used experts, which the sibling pair also uses
            GGML_ASSERT(!fusion->sib && !fusion->sib2 && !fusion->gdn_x && !fusion->gate_ids && !fusion->x_sigmoid);
            GGML_ASSERT(ggml_cuda_mmvq_shared_expert_supported(cc));
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = (float *) fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, fusion->gdn_x ? fusion->gdn_x : src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
        if (fusion->gate_ids) {
            // a bias or scale would be read at x's channel
            GGML_ASSERT(ids && fusion->gate && !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale &&
                !fusion->x_sigmoid && !fusion->gdn_beta);
            GGML_ASSERT(fusion->gate_ids->type == GGML_TYPE_I32 && ggml_are_same_shape(fusion->gate_ids, ids) &&
                fusion->gate_ids->nb[0] == ids->nb[0] && fusion->gate_ids->nb[1] == ids->nb[1]);
            fusion_local.gate_ids = (const int32_t *) fusion->gate_ids->data;
        }
        if (fusion->x_sigmoid) {
            GGML_ASSERT(!ids && fusion->x_bias && !fusion->gate && !fusion->x_scale);
            GGML_ASSERT(fusion->x_sigmoid->type == GGML_TYPE_F32 && ggml_nelements(fusion->x_sigmoid) == 1);
            fusion_local.x_sigmoid = (const float *) fusion->x_sigmoid->data;
        }
        if (fusion->sib_gate) {
            // one input row a token for all experts, a GLU and nothing else
            GGML_ASSERT(ids && fusion->sib && fusion->sib_dst && fusion->gate && src1->ne[1] == 1 && src1->ne[3] == 1 &&
                ggml_nrows(fusion->sib_dst) == dst->ne[2] && (dst->ne[2] == 1 || !fusion->gate_ids));
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale && !fusion->x_sigmoid);
            GGML_ASSERT(fusion->sib_gate->type == fusion->sib->type);
            for (const ggml_tensor * t : { fusion->sib, fusion->sib_gate }) {
                GGML_ASSERT(ggml_cuda_mul_mat_vec_q_glu_sibling(src0, t));
            }
            GGML_ASSERT(fusion->sib_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->sib_dst) && fusion->sib_dst->ne[0] == ne0);
            fusion_local.sib_x    = fusion->sib->data;
            fusion_local.sib_gate = fusion->sib_gate->data;
            fusion_local.sib_dst  = (float *) fusion->sib_dst->data;
        }
        if (fusion->sib && !ids) {
            // the sibling's rows after those of src0 and nothing else fused (but at one token a gate's rows after them);
            //   past one token the rows go in pairs, so they are whole pairs
            GGML_ASSERT(fusion->sib_dst && !fusion->sib_gate && !fusion->sib_y && !fusion->x_bias &&
                !fusion->x_scale && !fusion->x_sigmoid && ggml_nrows(src1) == src1->ne[1]);
            GGML_ASSERT((!fusion->gate && !fusion->gdn_beta) || (fusion->gdn_x && src1->ne[1] == 1));
            GGML_ASSERT(src1->ne[1] == 1 || (ne01 % 2 == 0 && fusion->sib->ne[1] % 2 == 0 && ggml_is_contiguous(dst)));
            GGML_ASSERT(fusion->sib->type == src0->type && fusion->sib->ne[0] == ne00 && fusion->sib->nb[1] == nb01 &&
                ggml_nrows(fusion->sib) == fusion->sib->ne[1]);
            GGML_ASSERT(fusion->sib_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->sib_dst) &&
                ggml_nelements(fusion->sib_dst) == fusion->sib->ne[1]*src1->ne[1]);
            fusion_local.sib_x     = fusion->sib->data;
            fusion_local.sib_dst   = (float *) fusion->sib_dst->data;
            fusion_local.sib_nrows = (uint32_t) fusion->sib->ne[1];
        }
        if (fusion->sib2) {
            GGML_ASSERT(fusion->sib && !ids && fusion->sib2_dst);
            GGML_ASSERT(fusion->sib2->type == src0->type && fusion->sib2->ne[0] == ne00 && fusion->sib2->nb[1] == nb01 &&
                ggml_nrows(fusion->sib2) == fusion->sib2->ne[1] && (src1->ne[1] == 1 || fusion->sib2->ne[1] % 2 == 0));
            GGML_ASSERT(fusion->sib2_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->sib2_dst) &&
                ggml_nelements(fusion->sib2_dst) == fusion->sib2->ne[1]*src1->ne[1]);
            fusion_local.sib2_x     = fusion->sib2->data;
            fusion_local.sib2_dst   = (float *) fusion->sib2_dst->data;
            fusion_local.sib2_nrows = (uint32_t) fusion->sib2->ne[1];
        }
        if (fusion->sib3) {
            // past one token, in the gdn_x rows of the device args
            GGML_ASSERT(fusion->sib2 && !ids && fusion->sib3_dst && src1->ne[1] > 1 && !fusion->gdn_x && !fusion->cat);
            GGML_ASSERT(fusion->sib3->type == src0->type && fusion->sib3->ne[0] == ne00 && fusion->sib3->nb[1] == nb01 &&
                ggml_nrows(fusion->sib3) == fusion->sib3->ne[1] && fusion->sib3->ne[1] % 2 == 0);
            GGML_ASSERT(fusion->sib3_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->sib3_dst) &&
                ggml_nelements(fusion->sib3_dst) == fusion->sib3->ne[1]*src1->ne[1]);
            fusion_local.gdn_x     = fusion->sib3->data;
            fusion_local.gdn_dst   = (float *) fusion->sib3_dst->data;
            fusion_local.gdn_nrows = (uint32_t) fusion->sib3->ne[1];
        }
        if (fusion->cat) {
            GGML_ASSERT(!ids && fusion->sib && !fusion->gate && !fusion->gdn_x && src1_rot == 0);
            GGML_ASSERT(fusion->cat->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->cat) && ggml_nrows(fusion->cat) == ne1 &&
                fusion->cat->ne[0] == ne0 + fusion->sib->ne[1] + (fusion->sib2 ? fusion->sib2->ne[1] : 0));
            dst_d                   = (float *) fusion->cat->data;
            fusion_local.sib_dst    = dst_d + ne0;
            fusion_local.sib2_dst   = fusion->sib2 ? fusion_local.sib_dst + fusion->sib->ne[1] : nullptr;
            fusion_local.cat_stride = (uint32_t) fusion->cat->ne[0];
        }
        if (fusion->sib_y) {
            GGML_ASSERT(fusion->sib_out && !fusion->gate && !fusion->x_bias && !fusion->x_scale && !fusion->x_sigmoid && !fusion->sib_gate);
            fusion_local.sib_x   = fusion->sib->data;
            fusion_local.sib_dst = fusion->sib_out;
            if (ggml_cuda_mul_mat_vec_q_short_sibling(src0, src1, ids, fusion->sib, fusion->sib_y)) {
                fusion_local.sib_y = (const float *) fusion->sib_y->data;
            } else {
                // its q8_1 row goes after those of src1, see below
                GGML_ASSERT(ggml_cuda_mul_mat_vec_q_moe_sibling(src0, src1, ids, fusion->sib, fusion->sib_y));
                sib_y_row = fusion->sib_y;
            }
        }
        if (fusion->gdn_beta) {
            GGML_ASSERT(!ids && fusion->gate && !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            // with gdn_x its rows go after those of src0 (and sib) into gdn_dst
            const int64_t nrows_gdn = fusion->gdn_x ? fusion->gdn_x->ne[1] : dst->ne[0];
            for (const ggml_tensor * t : { fusion->gdn_dt, fusion->gdn_a, (const ggml_tensor *) fusion->gdn_beta }) {
                GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == nrows_gdn);
            }
            if (fusion->gdn_x) {
                GGML_ASSERT(ggml_nrows(src1) == 1 && fusion->gdn_dst && ggml_is_contiguous(fusion->gdn_dst) &&
                    fusion->gdn_dst->type == GGML_TYPE_F32 && ggml_nelements(fusion->gdn_dst) == nrows_gdn);
                for (const ggml_tensor * t : { fusion->gdn_x, fusion->gate }) {
                    GGML_ASSERT(t->type == src0->type && t->ne[0] == ne00 && t->nb[1] == nb01 && t->ne[1] == nrows_gdn);
                }
                fusion_local.gdn_x     = fusion->gdn_x->data;
                fusion_local.gdn_dst   = (float *) fusion->gdn_dst->data;
                fusion_local.gdn_nrows = (uint32_t) nrows_gdn;
                if (fusion->conv_w != nullptr) {
                    GGML_ASSERT(fusion->conv_states && fusion->conv_ids && fusion->conv_dst);
                    fusion_local.conv.states     = fusion->conv_states;
                    fusion_local.conv.ids        = fusion->conv_ids;
                    fusion_local.conv.row_stride = fusion->conv_row_stride;
                    fusion_local.conv.w          = fusion->conv_w;
                    fusion_local.conv.w_stride   = fusion->conv_w_stride;
                    fusion_local.conv.dst        = fusion->conv_dst;
                    fusion_local.conv.slot0      = fusion->conv_slot[0];
                    fusion_local.conv.slot1      = fusion->conv_slot[1];
                }
            }
            GGML_ASSERT(fusion->conv_w == nullptr || fusion->gdn_x != nullptr);
            fusion_local.gdn_dt   = (const float *) fusion->gdn_dt->data;
            fusion_local.gdn_a    = (const float *) fusion->gdn_a->data;
            fusion_local.gdn_beta = (float *) fusion->gdn_beta->data;
        }
    }

    // a weight scale of dst that is not in the fusion is applied after the launch, which then may not send or copy dst
    const bool dst_scaled = ggml_get_src_scale(dst, 0) != nullptr;

    // the all-reduce of the output folded into the launch, if it can take it (see ggml_backend_cuda_context::ar_fold),
    //   not with hyper-connections (see ggml_backend_cuda_session_allreduce_next); with ar_weights that of the MoE sum
    //   of the experts this launch computes, which the caller checked is next
    if (ctx.ar_fold.next == dst && src1_rot == 0 && !ctx.ar_fold.hc && !dst_scaled) {
        fusion_local.ar        = ctx.ar_fold.next_call.args;
        fusion_local.ar_pushed = &ctx.ar_fold.pushed;
    }
    if (fusion && fusion->ar_weights && ctx.ar_fold.next != nullptr && src1_rot == 0) {
        GGML_ASSERT(ids && fusion->sib_y && fusion->ar_gate && ggml_is_contiguous(fusion->ar_weights) &&
            ggml_nelements(fusion->ar_weights) == ne1*ne2 && ggml_is_contiguous(fusion->ar_gate) && ggml_nelements(fusion->ar_gate) == ne2);
        fusion_local.ar         = ctx.ar_fold.next_call.args;
        fusion_local.ar_pushed  = &ctx.ar_fold.pushed;
        fusion_local.ar_moe     = true;
        fusion_local.ar_weights = (const float *) fusion->ar_weights->data;
        fusion_local.ar_gate    = (const float *) fusion->ar_gate->data;
        fusion_local.ar_n_used  = (int) ne1;
        fusion_local.ar_n_tokens         = (int) ne2;
        fusion_local.ar_stride_token_y   = (uint32_t) (nb12/ts_src1);
        fusion_local.ar_stride_token_ids = (uint32_t) (ids->nb[1]/ggml_type_size(ids->type));
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    if (!ids && src1_rot == 0 && !(fusion && fusion->sib3) && ggml_cuda_mul_mat_vec_q_ring(src0, src1)) {
        const int stride_dst = fusion_local.cat_stride != 0 ? (int) fusion_local.cat_stride : (int) (nb1/ts_dst);
        ggml_cuda_mmvq_ring_mat mats[3] = {{ src0->data, dst_d, (int) ne01, stride_dst }};
        int     n_mats = 1;
        int64_t nrows  = ne01;
        // it reads src1 while it writes dst
        bool ok = !ggml_cuda_tensors_overlap(fusion && fusion->cat ? fusion->cat : dst, src1);
        if (fusion) {
            const ggml_tensor * sib_dst[2] = { fusion->sib_dst, fusion->sib2_dst };
            const ggml_tensor * sib_x[2]   = { fusion->sib,     fusion->sib2 };
            float *             sib_d[2]   = { fusion_local.sib_dst, fusion_local.sib2_dst };
            for (int i = 0; i < 2 && sib_x[i] != nullptr; ++i) {
                const int n = (int) sib_x[i]->ne[1];
                mats[n_mats++] = { sib_x[i]->data, sib_d[i], n, fusion_local.cat_stride != 0 ? stride_dst : n };
                nrows += n;
                ok = ok && ggml_cuda_mul_mat_vec_q_ring(sib_x[i], src1) && !ggml_cuda_tensors_overlap(sib_dst[i], src1);
            }
        }
        if (ok && ggml_cuda_mmvq_ring_rows_ok(n_mats, nrows)) {
            ggml_cuda_mmvq_ring(mats, n_mats, nb01, (const float *) src1->data, (int) (nb11/ts_src1), (int) ne11, ctx.block_flags_get(), stream);
            return;
        }
    }

    // a short q8_0 row (and with ids q4_0 / q4_1) quantizes its own part of src1, see mul_mat_vec_q_short
    {
        const int     cc            = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        // the tokens of the MoE fold are blocks of their own
        const int64_t ncols_dst     = ids ? (fusion_local.ar_moe ? 1 : ne2) : ne1;
        const int64_t nchannels_y   = ids ? ne11 : ne12;
        const int64_t nchannels_dst = ids ? ne1  : ne2;
        const int lanes = src1_rot == 0 && mmvq_quant_y_takes(src0->type, ids != nullptr) && src1->type == GGML_TYPE_F32 ?
            mmvq_short_quant_y_lanes(get_device_table_id(cc), src0->type, ne00, ncols_dst, ne3, ids != nullptr, fusion_local) : 0;
        if (lanes != 0 && (uintptr_t) src1->data % 16 == 0 && nb11 % 16 == 0 && nb12 % 16 == 0) {
            const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
            const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0) : init_fastdiv_values(nchannels_dst / ne02);
            const ggml_type sib_type     = fusion_local.sib_y != nullptr ? fusion->sib->type : src0->type;
            mul_mat_vec_q_short_quant_y_launch(src0->type, sib_type, lanes, src0->data, src1->data, ids_d, fusion_local, dst_d,
                (uint32_t) ne00, (uint32_t) ne01, nchannels_y_fd, (uint32_t) (nb01/ts_src0), channel_ratio_fd,
                (uint32_t) (nb02/ts_src0), (uint32_t) ((ids ? nb11 : nb12)/ts_src1), (uint32_t) ((ids ? nb1 : nb2)/ts_dst),
                (int) nchannels_dst, ggml_cuda_info().devices[ggml_cuda_get_device()].nsm, stream, &fusion_local);
            return;
        }
    }
    GGML_ASSERT(fusion_local.sib_y == nullptr);

    // the q8_1 copy of one token's output for the matvec that reads it next (see ggml_cuda_q8_1_request), in the order of
    //   its elements: whole rows that need no padding, channels of whole 32-row groups. A q8 kernel writes it, else it is
    //   quantized after the launch. Measured on Volta only.
    bool q8_written = false;
    if (ctx.q8_1_emit == dst && ctx.q8_1_emit_as != nullptr && ggml_cuda_mmvq_q8_type(src0->type) && !ids && ne1 == 1 &&
            ne3 == 1 && src1_rot == 0 && !dst_scaled && ggml_is_contiguous(dst) && ne0 % QK8_1 == 0 &&
            ggml_nelements(dst) % MATRIX_ROW_PADDING == 0 && ctx.q8_1_emit_as->ne[0] % MATRIX_ROW_PADDING == 0 &&
            ggml_nelements(dst) <= QK8_1*GGML_CUDA_Q8_1_GROUP_COUNT && fusion_local.sib_x == nullptr &&
            fusion_local.sib2_x == nullptr && fusion_local.gdn_x == nullptr && fusion_local.shared_up == nullptr &&
            fusion_local.conv.w == nullptr && fusion_local.ar_pushed == nullptr &&
            get_device_table_id(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) == MMVQ_PARAMETERS_VOLTA) {
        int64_t ne_padded = 0;
        fusion_local.q8.dst = (block_q8_1 *) ctx.q8_1_emit_alloc(dst, ne_padded, ggml_nelements(dst));
        if (fusion_local.q8.dst != nullptr) {
            GGML_ASSERT(ggml_nelements(dst) % ne_padded == 0);
            unsigned int * flags = ctx.block_flags_get();
            fusion_local.q8.slots   = (unsigned long long *) (flags + GGML_CUDA_Q8_1_SLOTS);
            fusion_local.q8.gate    = fusion && fusion->row_gate ? (const float *) fusion->row_gate->data : nullptr;
            fusion_local.q8_written = &q8_written;
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1;

    ggml_cuda_pool_alloc<char> src1_q8_1_rot(ctx.pool());
    const char * src1_q8_1;

    if (sib_y_row != nullptr) {
        // one more q8_1 row past those of src1 (one token, the used experts' rows): the sibling channel's input, which
        //   the channel past the used experts reads at channel ne11 (nchannels_y below)
        GGML_ASSERT(ids && src1_rot == 0 && ne12 == 1 && ne13 == 1);
        const size_t row_q8_1 = ne10_padded * sizeof(block_q8_1)/QK8_1;
        char * buf = src1_q8_1_rot.alloc(nbytes_src1_q8_1 + row_q8_1);
        quantize_row_q8_1_cuda(src1->data, src1->type, buf, ne10, src1->nb[1] / ts_src1, src1->nb[2] / ts_src1,
            src1->nb[3] / ts_src1, ne10_padded, ne11, ne12, ne13, stream);
        quantize_row_q8_1_cuda(sib_y_row->data, sib_y_row->type, buf + nbytes_src1_q8_1, ne10,
            ne10, ne10, ne10, ne10_padded, 1, 1, 1, stream);
        src1_q8_1 = buf;
    } else if (src1_rot != 0) {
        // src1 is rotated on the way into q8_1, so the copy is not that of src1 and is not kept for reuse
        GGML_ASSERT(!ids);
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_rot_cuda(src1->data, src1->type, src1_q8_1_rot.alloc(nbytes_src1_q8_1), ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13,
            src1_rot, stream);
        src1_q8_1 = src1_q8_1_rot.get();
    } else {
        src1_q8_1 = mmvq_src1_q8_1(ctx, src1, stream);
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    // the sibling channel past the used experts reads the extra row: the kernel takes its y channel modulo this
    const int64_t nchannels_y        = ids ? ne11 + (sib_y_row != nullptr ? 1 : 0) : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    if (fusion_local.sib_gate != nullptr && ncols_dst > 1) {
        mul_mat_vec_q_moe_glu_sibling_launch(src0->type, fusion->sib->type, (int) ne01, (int) nchannels_dst, (int) ncols_dst, stream,
            src0->data, src1_q8_1, ids_d, ggml_cuda_mm_fusion_args_device(fusion_local), dst_d, (uint32_t) ne00,
            init_fastdiv_values((uint32_t) nchannels_y), (uint32_t) ne01, (uint32_t) s01, (uint32_t) stride_col_y,
            (uint32_t) stride_col_dst, (uint32_t) s02, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
            (uint32_t) ncols_dst, (uint32_t) ids_stride);
    } else if (fusion_local.sib_gate != nullptr && fusion->sib->type != src0->type) {
        switch (src0->type) {
            case GGML_TYPE_Q4_0:
                mul_mat_vec_q_glu_sibling_launch<GGML_TYPE_Q4_0>(src0->data, src1_q8_1, ids_d, fusion_local, dst_d, ne00, ne01,
                    s01, stride_col_y, stride_col_dst, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                    ids_stride, stream);
                break;
            case GGML_TYPE_Q4_1:
                mul_mat_vec_q_glu_sibling_launch<GGML_TYPE_Q4_1>(src0->data, src1_q8_1, ids_d, fusion_local, dst_d, ne00, ne01,
                    s01, stride_col_y, stride_col_dst, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                    ids_stride, stream);
                break;
            case GGML_TYPE_Q5_0:
                mul_mat_vec_q_glu_sibling_launch<GGML_TYPE_Q5_0>(src0->data, src1_q8_1, ids_d, fusion_local, dst_d, ne00, ne01,
                    s01, stride_col_y, stride_col_dst, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                    ids_stride, stream);
                break;
            case GGML_TYPE_Q5_1:
                mul_mat_vec_q_glu_sibling_launch<GGML_TYPE_Q5_1>(src0->data, src1_q8_1, ids_d, fusion_local, dst_d, ne00, ne01,
                    s01, stride_col_y, stride_col_dst, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                    ids_stride, stream);
                break;
            default:
                GGML_ABORT("a sibling pair of another type beside q4_0 / q4_1 / q5_0 / q5_1 experts only");
        }
    } else {
        mul_mat_vec_q_switch_type(
            src0->data, src0->type, src1_q8_1, ids_d, fusion_local, dst_d, ne00,
            ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
            ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
            ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
    }

    if (fusion_local.q8.gate != nullptr) {
        if (!q8_written) {
            ggml_cuda_op_sigmoid_gate(ctx, fusion_local.q8.gate, dst_d, ggml_nelements(dst), fusion_local.q8.dst);
        }
        *fusion->row_gated = true;
    } else if (fusion_local.q8.dst != nullptr && !q8_written) {
        const int64_t n = ggml_nelements(dst);
        quantize_row_q8_1_cuda(dst_d, GGML_TYPE_F32, fusion_local.q8.dst, n, n, n, n, n, 1, 1, 1, stream);
    }
}

bool ggml_cuda_mul_mat_vec_q_moe_sibling(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * sib, const ggml_tensor * sib_y) {
    // one token of q8_0 through the plain kernel (not the short one, which quantizes its own input), its rows one per
    //   expert; see sib_ch of mul_mat_vec_q
    return ids && src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        ids->ne[1] == 1 && src1->ne[1] == ids->ne[0] && src1->nb[0] == sizeof(float) &&
        sib->type == src0->type && sib->ne[0] == src0->ne[0] && sib->ne[1] == src0->ne[1] && sib->nb[1] == src0->nb[1] &&
        ggml_nrows(sib) == sib->ne[1] &&
        sib_y->type == GGML_TYPE_F32 && ggml_is_contiguous(sib_y) && ggml_nelements(sib_y) == src0->ne[0] &&
        !ggml_cuda_mul_mat_vec_q_short_sibling(src0, src1, ids, sib, sib_y);
}

// GGML_CUDA_NO_MMVQ_RING=1 turns it off
bool ggml_cuda_mul_mat_vec_q_ring(const ggml_tensor * w, const ggml_tensor * y) {
    static const bool disabled = getenv("GGML_CUDA_NO_MMVQ_RING") != nullptr;
    const auto & info = ggml_cuda_info().devices[ggml_cuda_get_device()];
    return !disabled && w->type == GGML_TYPE_Q8_0 && y->type == GGML_TYPE_F32 && w->ne[0] == GGML_CUDA_MMVQ_RING_K &&
        y->ne[1] >= (w->ne[1] <= GGML_CUDA_MMVQ_RING_MAX_ROWS ? MMVQ_RING_MIN_COLS : MMVQ_RING_MIN_COLS_PARTS) &&
        y->ne[1] <= MMVQ_MAX_BATCH_SIZE && ggml_nrows(w) == w->ne[1] && ggml_nrows(y) == y->ne[1] &&
        info.cc == GGML_CUDA_CC_VOLTA && info.nsm >= 3*GGML_CUDA_MMVQ_RING_BLOCKS && info.physical_share_count <= 1 &&
        ggml_cuda_mmvq_ring_rows_ok(1, w->ne[1]) && (uintptr_t) w->data % 16 == 0 && w->nb[1] % 16 == 0 &&
        (uintptr_t) y->data % 16 == 0 && y->nb[1] % 16 == 0;
}

bool ggml_cuda_mul_mat_vec_q_reads_f32_src1(const ggml_tensor * src0, const ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return mmvq_quant_y_takes(src0->type, false) &&
        mmvq_short_quant_y_lanes(get_device_table_id(cc), src0->type, src0->ne[0], dst->ne[1], dst->ne[3], false, {}) != 0;
}

bool ggml_cuda_mul_mat_vec_q_short_sibling(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * sib, const ggml_tensor * sib_y) {
    if (!ids || !mmvq_quant_y_takes(src0->type, true)) {
        return false;
    }
    const mmvq_parameter_table_id table_id = get_device_table_id(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
    ggml_cuda_mm_fusion_args_device fusion{};
    fusion.sib_x = sib->data;
    fusion.sib_y = (const float *) sib_y->data;
    const int lanes = mmvq_short_quant_y_lanes(table_id, src0->type, src0->ne[0], 1, 1, true, fusion);
    // a q4_0 / q4_1 expert's sibling of type q8_0 (the shared expert of a mixed file) must take the same lanes a row; it
    //   then sums as on its own (a dense q8_0 row of quant_y)
    const bool sib_type_ok = sib->type == src0->type || (sib->type == GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_Q8_0 &&
        mmvq_short_quant_y_lanes(table_id, sib->type, sib->ne[0], 1, 1, false, {}) == lanes);
    return lanes != 0 && sib_type_ok && src1->type == GGML_TYPE_F32 && src1->ne[2] <= MMVQ_SHORT_AR_MAX_TOKENS && src1->ne[3] == 1 &&
        (uintptr_t) src1->data % 16 == 0 && src1->nb[1] % 16 == 0 && src1->nb[2] % 16 == 0 &&
        sib->ne[0] == src0->ne[0] && sib->ne[1] == src0->ne[1] &&
        sib->nb[1]/ggml_type_size(sib->type) == src0->nb[1]/ggml_type_size(src0->type) && ggml_nrows(sib) == sib->ne[1] &&
        sib_y->type == GGML_TYPE_F32 && ggml_is_contiguous(sib_y) && sib_y->ne[0] == src0->ne[0] &&
        ggml_nrows(sib_y) == src1->ne[2] && (uintptr_t) sib_y->data % 16 == 0 &&
        // past one token only with the all-reduce of the MoE sum folded in, see mul_mat_vec_q_short_ar_moe
        (src1->ne[2] == 1 || (src0->ne[1] % MMVQ_SHORT_AR_MT_ROWS == 0 && src0->ne[0] % 4 == 0));
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    ggml_cuda_mul_mat_vec_q_impl(ctx, src0, src1, ids, dst, fusion, 0);
}

void ggml_cuda_mul_mat_vec_q_rot(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const int src1_rot) {
    GGML_ASSERT(src1_rot > 0);
    ggml_cuda_mul_mat_vec_q_impl(ctx, src0, src1, nullptr, dst, nullptr, src1_rot);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_launch fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}

bool ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n,
        const ggml_cuda_mmvq_group_wait * waits, const int n_waits, const ggml_cuda_mmvq_group_topk * topk, const bool dry) {
    const ggml_tensor * src1 = dsts[0]->src[1];
    if (n > GGML_CUDA_MMVQ_GROUP_MAX || src1->type != GGML_TYPE_F32 || ggml_nrows(src1) != 1 || !ggml_is_contiguous(src1) ||
            (uintptr_t) src1->data % 16 != 0) {
        return false;
    }
    ggml_cuda_mmvq_group_mat mats[GGML_CUDA_MMVQ_GROUP_MAX];
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * w = dsts[i]->src[0];
        // the padding of a weight in a compute buffer is not clear, see ggml_cuda_mul_mat_vec_q
        if (ggml_nrows(w) != w->ne[1] || ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            return false;
        }
        mats[i] = { w->data, (float *) dsts[i]->data, w->ne[1], w->nb[1], w->type };
    }
    if (!ggml_cuda_mmvq_group_ok(mats, n, src1->ne[0])) {
        return false;
    }
    if (dry) {
        return true;
    }
    const char * y = mmvq_src1_q8_1(ctx, src1, ctx.stream());
    ggml_cuda_mmvq_group(mats, n, (const block_q8_1 *) y, (const float *) src1->data, src1->ne[0], waits, n_waits, topk, ctx.block_flags_get(),
        ctx.stream());
    return true;
}

bool ggml_cuda_mul_mat_vec_q_sum2(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b, ggml_tensor * add) {
    const ggml_tensor * mm[2] = { a, b };
    ggml_cuda_mmvq_sum_part parts[2];
    for (int p = 0; p < 2; ++p) {
        const ggml_tensor * w = mm[p]->src[0];
        const ggml_tensor * y = mm[p]->src[1];
        // the padding of a weight in a compute buffer is not clear, see ggml_cuda_mul_mat_vec_q
        if (y->type != GGML_TYPE_F32 || ggml_nrows(y) != 1 || !ggml_is_contiguous(y) || ggml_nrows(w) != w->ne[1] ||
                ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE || ggml_get_src_scale(mm[p], 0) != nullptr) {
            return false;
        }
        parts[p] = { w->data, w->ne[0], w->nb[1], w->type };
    }
    const int64_t nrows = ggml_nelements(add);
    const bool    fold  = ctx.ar_fold.next == add && !ctx.ar_fold.hc;
    if (!ggml_cuda_mmvq_sum2_ok(parts, nrows, fold)) {
        return false;
    }
    const block_q8_1 * y[2];
    for (int p = 0; p < 2; ++p) {
        y[p] = (const block_q8_1 *) mmvq_src1_q8_1(ctx, mm[p]->src[1], ctx.stream());
    }
    ggml_cuda_mmvq_sum2(parts, y, nrows, (float *) add->data, fold ? &ctx.ar_fold.next_call.args : nullptr, ctx.stream());
    if (fold) {
        ctx.ar_fold.pushed = true;
    }
    return true;
}

bool ggml_cuda_mul_mat_vec_q_moe_chain(ggml_backend_cuda_context & ctx, const ggml_cuda_mm_moe_chain & m, const ggml_cuda_mmvq_group_topk & topk) {
    const ggml_tensor * src1 = m.router->src[1];
    if (src1->type != GGML_TYPE_F32 || ggml_nrows(src1) != 1 || !ggml_is_contiguous(src1) || (uintptr_t) src1->data % 16 != 0) {
        return false;
    }
    // the padding of a weight in a compute buffer is not clear, see ggml_cuda_mul_mat_vec_q
    for (const ggml_tensor * t : { m.router, m.latent, m.shexp_gate, m.shexp_up, m.gate, m.up, m.down, m.out_moe, m.out_shexp }) {
        const ggml_tensor * w = t->src[0];
        if (ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE || (t->op == GGML_OP_MUL_MAT && ggml_nrows(w) != w->ne[1])) {
            return false;
        }
    }
    const ggml_tensor * front[4] = { m.latent, m.shexp_gate, m.shexp_up, m.router };
    ggml_cuda_mmvq_group_mat mats[4];
    for (int i = 0; i < 4; ++i) {
        const ggml_tensor * w = front[i]->src[0];
        mats[i] = { w->data, nullptr, w->ne[1], w->nb[1], w->type };
    }
    ggml_cuda_mmvq_chain_experts ex;
    ex.gate            = m.gate->src[0]->data;
    ex.up              = m.up->src[0]->data;
    ex.down            = m.down->src[0]->data;
    ex.type_gu         = m.gate->src[0]->type;
    ex.type_down       = m.down->src[0]->type;
    ex.stride_row_g    = m.gate->src[0]->nb[1];
    ex.stride_row_u    = m.up->src[0]->nb[1];
    ex.stride_row_d    = m.down->src[0]->nb[1];
    ex.stride_expert_g = m.gate->src[0]->nb[2];
    ex.stride_expert_u = m.up->src[0]->nb[2];
    ex.stride_expert_d = m.down->src[0]->nb[2];
    ex.n_in            = m.gate->src[0]->ne[0];
    ex.n_ff            = m.gate->src[0]->ne[1];
    ex.n_out           = m.down->src[0]->ne[1];
    ex.n_used          = topk.n_used;
    ex.clamp           = ggml_get_glu_op(m.glu) == GGML_GLU_OP_SWIGLU_CLAMP;
    ex.limit           = ex.clamp ? ggml_get_op_params_f32(m.glu, 3) : 0.0f;
    const bool fold = ctx.ar_fold.next == m.add && !ctx.ar_fold.hc;
    ggml_cuda_mmvq_chain_out out;
    for (int p = 0; p < 2; ++p) {
        const ggml_tensor * w = (p == 0 ? m.out_moe : m.out_shexp)->src[0];
        out.parts[p] = { w->data, w->ne[0], w->nb[1], w->type };
    }
    out.nrows = ggml_nelements(m.add);
    out.dst   = (float *) m.add->data;
    out.fold  = fold ? &ctx.ar_fold.next_call.args : nullptr;
    if (!ggml_cuda_mmvq_chain_ok(mats, src1->ne[0], ex, out)) {
        return false;
    }
    const block_q8_1 * y = (const block_q8_1 *) mmvq_src1_q8_1(ctx, src1, ctx.stream());
    ggml_cuda_pool_alloc<char> work(ctx.pool(), ggml_cuda_mmvq_chain_work(mats, ex));
    ggml_cuda_mmvq_chain(mats, y, (const float *) src1->data, src1->ne[0], topk, ex, out, work.get(), ctx.block_flags_get(), ctx.stream());
    if (fold) {
        ctx.ar_fold.pushed = true;
    }
    return true;
}

bool ggml_cuda_mul_mat_vec_q_value_out(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * gate, ggml_tensor * out) {
    const ggml_tensor * w  = mm->src[0];
    const ggml_tensor * y  = mm->src[1];
    const ggml_tensor * wo = out->src[0];
    // the padding of a weight in a compute buffer is not clear, see ggml_cuda_mul_mat_vec_q
    if (y->type != GGML_TYPE_F32 || y->ne[1] != 1 || y->ne[3] != 1 || w->ne[3] != 1 || w->ne[2] != y->ne[2] || ggml_nrows(wo) != wo->ne[1] ||
            ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
            ggml_backend_buffer_get_usage(wo->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
            (gate != nullptr && (gate->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate) || ggml_nelements(gate) != wo->ne[0]))) {
        return false;
    }
    ggml_cuda_mmvq_values v;
    v.x           = w->data;
    v.type        = w->type;
    v.ncols       = w->ne[0];
    v.nrows       = w->ne[1];
    v.n_head      = w->ne[2];
    v.stride_row  = w->nb[1];
    v.stride_head = w->nb[2];
    const ggml_cuda_mmvq_sum_part o = { wo->data, wo->ne[0], wo->nb[1], wo->type };
    const int64_t nrows = ggml_nelements(out);
    if (!ggml_cuda_mmvq_value_out_ok(v, o, nrows)) {
        return false;
    }
    const bool fold = ctx.ar_fold.next == out && !ctx.ar_fold.hc;
    const block_q8_1 * yq = (const block_q8_1 *) mmvq_src1_q8_1(ctx, y, ctx.stream());
    ggml_cuda_pool_alloc<char> work(ctx.pool(), ggml_cuda_mmvq_value_out_work(v));
    ggml_cuda_mmvq_value_out(v, yq, GGML_PAD(y->ne[0], MATRIX_ROW_PADDING)/QK8_1, gate != nullptr ? (const float *) gate->data : nullptr, o, nrows,
        (float *) out->data, fold ? &ctx.ar_fold.next_call.args : nullptr, work.get(), ctx.block_flags_get(), ctx.stream());
    if (fold) {
        ctx.ar_fold.pushed = true;
    }
    return true;
}

bool ggml_cuda_mul_mat_vec_q_mla_front(ggml_backend_cuda_context & ctx, const ggml_cuda_mmvq_mla_front_args & f, const ggml_tensor * y, const ggml_tensor * query_norm) {
    if (!ggml_cuda_mmvq_mla_front_ok(f)) {
        return false;
    }
    int64_t n_padded = 0;
    block_q8_1 * q8 = query_norm != nullptr ? (block_q8_1 *) ctx.q8_1_emit_alloc(query_norm, n_padded) : nullptr;
    GGML_ASSERT(q8 == nullptr || n_padded == f.n_q);
    const block_q8_1 * yq = (const block_q8_1 *) mmvq_src1_q8_1(ctx, y, ctx.stream());
    ggml_cuda_pool_alloc<char> work(ctx.pool(), ggml_cuda_mmvq_mla_front_work(f));
    ggml_cuda_mmvq_mla_front(f, yq, q8, work.get(), ctx.block_flags_get(), ctx.stream());
    return true;
}

bool ggml_cuda_mul_mat_vec_q_index_rows(ggml_backend_cuda_context & ctx, const ggml_cuda_mmvq_index_args & f, const ggml_tensor * y, const ggml_tensor * query_norm) {
    if (!ggml_cuda_mmvq_index_ok(f)) {
        return false;
    }
    const block_q8_1 * yq = (const block_q8_1 *) mmvq_src1_q8_1(ctx, y,          ctx.stream());
    const block_q8_1 * qq = query_norm != nullptr ? (const block_q8_1 *) mmvq_src1_q8_1(ctx, query_norm, ctx.stream()) : nullptr;
    ggml_cuda_mmvq_index_rows(f, yq, (const float *) y->data, qq, ctx.block_flags_get(), ctx.stream());
    return true;
}
