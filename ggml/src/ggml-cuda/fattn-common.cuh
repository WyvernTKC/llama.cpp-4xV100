#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "convert.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <cstdint>

#define FATTN_KQ_STRIDE       256
#define HALF_MAX_HALF         __float2half(65504.0f/2) // Use neg. of this instead of -INFINITY to initialize KQ max vals to avoid NaN upon subtraction.
#define SOFTMAX_FTZ_THRESHOLD -20.0f                   // Softmax exp. of values smaller than this are flushed to zero to avoid NaNs.

// log(2) = 0.6931, by adding this to the KQ maximum used for the softmax the numerical range representable
//     by the VKQ accumulators is effectively being shifted up by a factor of 2.
// This reduces issues with numerical overflow but also causes larger values to be flushed to zero.
// However, as the output from FlashAttention will usually be used as an input for a matrix multiplication this should be negligible.
// Still, the value range should be shifted as much as necessary but as little as possible.
// The macro on the following line shifts it by a factor of 2**3=8, as was needed to fix https://github.com/ggml-org/llama.cpp/issues/18606 .
#define FATTN_KQ_MAX_OFFSET (3.0f*0.6931f)

// ggml-cpu returns zero for the 0/0 of a fully masked query (all -inf mask row: zero softmax sum and zero VKQ)
static __device__ __forceinline__ float fattn_normalize(float value, float rowsum) {
    return value == 0.0f && rowsum == 0.0f ? 0.0f : value/rowsum;
}

// the same for kernels that scale by the reciprocal: zero for an empty row, 1/rowsum otherwise
static __device__ __forceinline__ float fattn_rowsum_inv(float rowsum) {
    return rowsum == 0.0f ? 0.0f : 1.0f/rowsum;
}

// the relative-position bias of ggml_flash_attn_ext_set_rel_pos, read by the MMA kernel only (ggml_cuda_flash_attn_ext
//   materializes it into a mask per head for the others): key c of stream s for token i of head h gets
//   table[d] - table[n_row - 1] of row (h*n_q + s*n_tps + i), d = q_pos[s*n_tps + i] - kv_pos[s*n_kv + c], 0 <= d < n_row - 1 and
//   kv_pos >= 0, else -table[n_row - 1]. The kernel adds table[d] to the mask of the cells in range and the sink logit
//   table[n_row - 1] of the token to its sink (softmax(x - t) with sink S = softmax(x) with sink S + t; without a sink t
//   cancels), so a block of cells out of range of all the tokens of its stream (outside near[s], see
//   fattn_rel_pos_near_range) loads the mask as without the bias.
struct fattn_rel_pos {
    const float   * table;  // [n_row, n_q, n_head]
    const int32_t * kv_pos; // [n_kv, n_stream]
    const int32_t * q_pos;  // [n_tps, n_stream]
    const int2    * near;   // [n_stream]: the cells [x, y) hold all those within the extent of a token of the stream
    int32_t n_row;          // n_ext + 1, the last row is the sink logit of the token
    int32_t n_q;            // the tokens of all streams
    int32_t n_kv;           // the cells of a stream
    int32_t mask_pos;       // not 0: the mask is the position pack of ggml_flash_attn_ext_set_mask_pos (fattn_mask_pos_pack)
};

// ggml_flash_attn_ext_set_mask_pos: the window [lo, hi] of the cell positions that a query at position p sees, as
//   ggml_kq_mask_window gives it. lo is never negative, so a cell at a negative position is not seen.
static __device__ __forceinline__ int2 fattn_mask_pos_window(const int p, const int swa_type, const int n_swa) {
    int64_t lo = 0;
    switch (swa_type) {
        case GGML_KQ_MASK_SWA_STANDARD:  lo = (int64_t) p - n_swa + 1;   break;
        case GGML_KQ_MASK_SWA_CHUNKED:   lo = (int64_t) (p/n_swa)*n_swa; break;
        case GGML_KQ_MASK_SWA_SYMMETRIC: lo = (int64_t) p - n_swa/2;     break;
        default: break;
    }
    return make_int2(lo > 0 ? (int) lo : 0, p);
}

// The position pack of ggml_flash_attn_ext_set_mask_pos, which the MMA and Volta prefill kernels read in place of the
//   mask: per stream the n_kv cell positions, then the window (lo, hi) of each of the n_tps queries, padded to 4 ints.
//   A cell c is seen by query j iff lo_j <= pos_c <= hi_j: the mask of ggml_kq_mask is 0 there and -inf elsewhere.
static int64_t fattn_mask_pos_stride(const int64_t n_kv, const int64_t n_tps) {
    return (n_kv + 2*n_tps + 3) / 4 * 4;
}

static __global__ void fattn_mask_pos_pack(const int32_t * __restrict__ kv_pos, const int32_t * __restrict__ q_pos,
        int32_t * __restrict__ pack, const int n_kv, const int n_tps, const int64_t stride, const int swa_type, const int n_swa) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    const int s = blockIdx.y;
    int32_t * dst = pack + s*stride;
    if (i < n_kv) {
        dst[i] = kv_pos[int64_t(s)*n_kv + i];
    } else if (i < n_kv + n_tps) {
        const int  t = i - n_kv;
        const int2 w = fattn_mask_pos_window(q_pos[int64_t(s)*n_tps + t], swa_type, n_swa);
        dst[n_kv + 2*t + 0] = w.x;
        dst[n_kv + 2*t + 1] = w.y;
    } else if (i >= n_kv + 2*n_tps && i < stride) {
        dst[i] = 0; // the windows end at n_kv + 2*n_tps
    }
}

// near[s] of fattn_rel_pos: the smallest range of the cells of stream s that holds every seen cell within the extent of a
//   token of the stream, kv_pos in (q_min - n_ext, q_max], one block per stream
static __global__ void fattn_rel_pos_near_range(const int32_t * __restrict__ kv_pos, const int32_t * __restrict__ q_pos,
        int2 * __restrict__ near, const int n_kv, const int n_tps, const int n_ext) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    __shared__ int red[4][32];
    const int s = blockIdx.x;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const int n_warps = blockDim.x / warp_size;

    auto block_reduce = [&](int v, const bool is_min, const int slot) -> int {
#pragma unroll
        for (int offset = warp_size/2; offset > 0; offset >>= 1) {
            const int o = __shfl_xor_sync(0xFFFFFFFF, v, offset, warp_size);
            v = is_min ? min(v, o) : max(v, o);
        }
        if (lane == 0) {
            red[slot][warp] = v;
        }
        __syncthreads();
        v = lane < n_warps ? red[slot][lane] : (is_min ? 0x7FFFFFFF : -0x7FFFFFFF);
#pragma unroll
        for (int offset = warp_size/2; offset > 0; offset >>= 1) {
            const int o = __shfl_xor_sync(0xFFFFFFFF, v, offset, warp_size);
            v = is_min ? min(v, o) : max(v, o);
        }
        return v;
    };

    int q_min =  0x7FFFFFFF;
    int q_max = -0x7FFFFFFF;
    for (int i = threadIdx.x; i < n_tps; i += blockDim.x) {
        const int qp = q_pos[int64_t(s)*n_tps + i];
        q_min = min(q_min, qp);
        q_max = max(q_max, qp);
    }
    q_min = block_reduce(q_min, true,  0);
    q_max = block_reduce(q_max, false, 1);

    int c_lo =  0x7FFFFFFF;
    int c_hi = -1;
    for (int c = threadIdx.x; c < n_kv; c += blockDim.x) {
        const int kp = kv_pos[int64_t(s)*n_kv + c];
        if (kp >= 0 && int64_t(kp) > int64_t(q_min) - n_ext && kp <= q_max) {
            c_lo = min(c_lo, c);
            c_hi = max(c_hi, c);
        }
    }
    c_lo = block_reduce(c_lo, true,  2);
    c_hi = block_reduce(c_hi, false, 3);
    if (threadIdx.x == 0) {
        near[s] = c_hi >= 0 ? make_int2(c_lo, c_hi + 1) : make_int2(0, 0);
    }
}

typedef void (* fattn_kernel_t)(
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
        const fattn_rel_pos rel_pos);

typedef float (*vec_dot_KQ_t)(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8 , const void * GGML_CUDA_RESTRICT Q_ds);

struct ggml_cuda_flash_attn_ext_f16_extra_data {
    uintptr_t K;
    uintptr_t V;
    uintptr_t end;
};

static inline ggml_cuda_flash_attn_ext_f16_extra_data ggml_cuda_flash_attn_ext_get_f16_extra_data(
        const ggml_tensor * dst, const bool need_f16_K, const bool need_f16_V) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    ggml_cuda_flash_attn_ext_f16_extra_data data = {};
    data.end = (uintptr_t) dst->data + ggml_nbytes(dst);

    if (need_f16_K && K->type != GGML_TYPE_F16) {
        data.end = GGML_PAD(data.end, 128);
        data.K   = data.end;
        data.end += ggml_nelements(K)*ggml_type_size(GGML_TYPE_F16);
    }

    if (need_f16_V && V->type != GGML_TYPE_F16) {
        if (V_is_K_view) {
            data.V = data.K;
        } else {
            data.end = GGML_PAD(data.end, 128);
            data.V   = data.end;
            data.end += ggml_nelements(V)*ggml_type_size(GGML_TYPE_F16);
        }
    }

    return data;
}

// Whether the MMA kernel reads these K/V directly instead of converting them to FP16: q8_0/q4_0 on Volta, where the K/V
//   tiles are loaded synchronously and can be dequantized on the way into shared memory.
static inline bool ggml_cuda_fattn_mma_kv_type_direct(const int cc, const ggml_tensor * K, const ggml_tensor * V) {
    return volta_mma_available(cc) && K->type == V->type && (K->type == GGML_TYPE_Q8_0 || K->type == GGML_TYPE_Q4_0);
}

// The 8 values from column c (a multiple of 8) of a q8_0/q4_0 row as FP16, for the kernels that read quantized K/V
//   directly: each is the product q*d rounded once to FP16, bitwise what the conversion of K/V to FP16 gives.
//   0x6400 | x is exactly 1024 + x in FP16, so subtracting the bias is exact and the product rounds once.
template <ggml_type type_KV>
static __device__ __forceinline__ void ggml_cuda_fattn_dequantize_8_h2(const char * __restrict__ row, const int c, half2 * __restrict__ dst) {
    static_assert(type_KV == GGML_TYPE_Q8_0 || type_KV == GGML_TYPE_Q4_0, "bad type_KV");
    static_assert(QK8_0 == 32 && QK4_0 == 32, "bad block size");
    const int ib  = c / 32;
    const int iqs = c % 32;

    // the quants as unsigned bytes: q8_0 values + 128, q4_0 values + 8
    __align__(8) uint32_t u[2];
    half d;
    if constexpr (type_KV == GGML_TYPE_Q8_0) {
        const block_q8_0 * b = (const block_q8_0 *) row + ib;
        d = b->d;
        ggml_cuda_memcpy_1<8, 2>(u, b->qs + iqs); // the blocks are only 2-byte aligned
        u[0] ^= 0x80808080;
        u[1] ^= 0x80808080;
    } else {
        // values 0..15 are the low nibbles of qs, values 16..31 the high nibbles
        const block_q4_0 * b = (const block_q4_0 *) row + ib;
        d = b->d;
        ggml_cuda_memcpy_1<8, 2>(u, b->qs + iqs % 16);
        const int shift = iqs < 16 ? 0 : 4;
        u[0] = (u[0] >> shift) & 0x0F0F0F0F;
        u[1] = (u[1] >> shift) & 0x0F0F0F0F;
    }
    constexpr float offset = type_KV == GGML_TYPE_Q8_0 ? 128.0f : 8.0f;

    const half2 bias = make_half2(1024.0f + offset, 1024.0f + offset);
    const half2 d2   = __half2half2(d);
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const uint32_t lo = __byte_perm(u[l], 0x64646464, 0x5140);
        const uint32_t hi = __byte_perm(u[l], 0x64646464, 0x7362);
        half2 lo_h2;
        half2 hi_h2;
        memcpy(&lo_h2, &lo, sizeof(lo));
        memcpy(&hi_h2, &hi, sizeof(hi));
        dst[2*l + 0] = __hmul2(__hsub2(lo_h2, bias), d2);
        dst[2*l + 1] = __hmul2(__hsub2(hi_h2, bias), d2);
    }
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_f16(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8 , const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const half2 * K_h2 = (const half2 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
        __align__(16) half2 tmp[cpy_ne];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_h2 + k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
#ifdef V_DOT2_F32_F16_AVAILABLE
            ggml_cuda_mad(sum,                tmp[k_KQ_1] , ((const half2  *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#else
            ggml_cuda_mad(sum, __half22float2(tmp[k_KQ_1]), ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_bf16(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8 , const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const nv_bfloat162 * K_bf16 = (const nv_bfloat162 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
        __align__(16) nv_bfloat162 tmp[cpy_ne];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_bf16 + k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
#ifdef V_DOT2_F32_F16_AVAILABLE
            // FIXME replace macros in vector FA kernel with templating and use FP32 for BF16
            ggml_cuda_mad(sum, ggml_cuda_cast<float2>(tmp[k_KQ_1]), __half22float2(((const half2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]));
#else
            ggml_cuda_mad(sum, ggml_cuda_cast<float2>(tmp[k_KQ_1]), ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_f8_e4m3(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8, const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const uint8_t * K_f8 = (const uint8_t *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D; k_KQ_0 += nthreads*4) {
        uint8_t tmp[4];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_f8 + k_KQ_0 + (threadIdx.x % nthreads)*4);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < 4; ++k_KQ_1) {
            const float k = ggml_cuda_f8_e4m3_to_fp32(tmp[k_KQ_1]);
#ifdef V_DOT2_F32_F16_AVAILABLE
            sum += k * __half2float(((const half *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#else
            sum += k * ((const float *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q4_0(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8, const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const block_q4_0 * K_q4_0 = (const block_q4_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI4_0;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int), 2>(&v, K_q4_0[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;
        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];
        sum += __half2float(K_q4_0[ib].d) * (sumi*Q_ds.x - (8/QI8_1)*Q_ds.y);
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q4_1(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8, const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const block_q4_1 * K_q4_1 = (const block_q4_1 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI4_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int)>(&v, K_q4_1[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;
        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 K_dm = __half22float2(K_q4_1[ib].dm);
        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += K_dm.x*Q_ds.x*sumi + K_dm.y*Q_ds.y/QI8_1;
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q5_0(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8, const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const block_q5_0 * K_q5_0 = (const block_q5_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI5_0;
        const int iqs8  = k_KQ %  QI8_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int), 2>(&v, K_q5_0[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;

        {
            int vh;
            ggml_cuda_memcpy_1<sizeof(int), 2>(&vh, K_q5_0[ib].qh);
            vh >>= iqs8 * QI5_0;

            v |= (vh <<  4) & 0x00000010; // 0 ->  4
            v |= (vh << 11) & 0x00001000; // 1 -> 12
            v |= (vh << 18) & 0x00100000; // 2 -> 20
            v |= (vh << 25) & 0x10000000; // 3 -> 28
        }

        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += __half2float(K_q5_0[ib].d) * (sumi*Q_ds.x - (16/QI8_1)*Q_ds.y);
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q5_1(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8, const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const block_q5_1 * K_q5_1 = (const block_q5_1 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI5_1;
        const int iqs8  = k_KQ %  QI8_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int)>(&v, K_q5_1[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;

        {
            int vh;
            ggml_cuda_memcpy_1<sizeof(int)>(&vh, K_q5_1[ib].qh);
            vh >>= iqs8 * QI5_0;

            v |= (vh <<  4) & 0x00000010; // 0 ->  4
            v |= (vh << 11) & 0x00001000; // 1 -> 12
            v |= (vh << 18) & 0x00100000; // 2 -> 20
            v |= (vh << 25) & 0x10000000; // 3 -> 28
        }

        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 K_dm = __half22float2(K_q5_1[ib].dm);
        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += K_dm.x*Q_ds.x*sumi + K_dm.y*Q_ds.y/QI8_1;
    }

    return sum;
}

// With D/QK8_0 threads per row each thread takes one whole block, whose dot product stays in integers, and Q_q8/Q_ds
//   hold that block's 8 ints and its scale (see flash_attn_ext_vec). Otherwise each thread takes every nthreads-th int.
template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q8_0(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8, const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const block_q8_0 * K_q8_0 = (const block_q8_0 *) K_c;
    GGML_UNUSED(Q_v);

    if constexpr (nthreads == D/QK8_0) {
        const block_q8_0 * b = K_q8_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        int v[QI8_0];
        ggml_cuda_load_ints_a2<QI8_0>(v, b->qs);

        const float2 * Q_ds = (const float2 *) Q_ds_v;
        return vec_dot_q8_0_q8_1_impl<float, QI8_0>(v, Q_q8, b->d, Q_ds[0].x);
    }

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib  = k_KQ / QI8_0;
        const int iqs = k_KQ % QI8_0;

        int v;
        ggml_cuda_memcpy_1<sizeof(v), 2>(&v, K_q8_0[ib].qs + 4*iqs);

        const float2 * Q_ds = (const float2 *) Q_ds_v;
        const float Q_d = Q_ds[k_KQ_0/nthreads].x;

        sum += vec_dot_q8_0_q8_1_impl<float, 1>(&v, &Q_q8[k_KQ_0/nthreads], K_q8_0[ib].d, Q_d);
    }

    return sum;
}

template <typename Tds, int ni>
static __device__ __forceinline__ void quantize_q8_1_to_shared(
    const float * GGML_CUDA_RESTRICT x, const float scale, int * GGML_CUDA_RESTRICT yq32, void * GGML_CUDA_RESTRICT yds) {

    float vals[sizeof(int)] = {0.0f};
#pragma unroll
    for (int l = 0; l < int(sizeof(int)); ++l) {
        vals[l] = (ni == WARP_SIZE || threadIdx.x < ni) ? scale * x[4*threadIdx.x + l] : 0.0f;
    }

    float amax = fabsf(vals[0]);
    float sum  = vals[0];
#pragma unroll
    for (int l = 1; l < int(sizeof(int)); ++l) {
        amax = fmaxf(amax, fabsf(vals[l]));
        sum += vals[l];
    }
#pragma unroll
    for (int mask = QI8_1/2; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, mask, 32));
        sum +=             ggml_cuda_shfl_xor(sum,  mask, 32);
    }

    const float d = amax / 127;
    int q32 = 0;
    int8_t * q8 = (int8_t *) &q32;

    if (d != 0.0f) {
#pragma unroll
        for (int l = 0; l < int(sizeof(int)); ++l) {
            q8[l] = roundf(vals[l] / d);
        }
    }

    yq32[threadIdx.x] = q32;
    if (threadIdx.x % QI8_1 == 0 && (ni == WARP_SIZE || threadIdx.x < ni)) {
        if (std::is_same<Tds, half2>::value) {
            ((half2  *) yds)[threadIdx.x/QI8_1] =  make_half2(d, sum);
        } else {
            ((float2 *) yds)[threadIdx.x/QI8_1] = make_float2(d, sum);
        }
    }
}

typedef void (*dequantize_V_t)(const void *, void *, const int64_t);

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_f16(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    if constexpr (std::is_same_v<T, half>) {
        ggml_cuda_memcpy_1<ne*sizeof(half)>(dst, (const half *) vx + i0);
    } else if constexpr (std::is_same_v<T, float>) {
        static_assert(ne % 2 == 0, "bad ne");
        __align__(16) half2 tmp[ne/2];
        ggml_cuda_memcpy_1<ne*sizeof(half)>(tmp, (const half *) vx + i0);
        float2 * dst_f2 = (float2 *) dst;
#pragma unroll
        for (int l = 0; l < ne/2; ++l) {
            dst_f2[l] = __half22float2(tmp[l]);
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_bf16(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    static_assert(std::is_same_v<T, float>, "BF16 V dequantization only supports float output");
    static_assert(ne % 2 == 0, "bad ne");
    __align__(16) nv_bfloat162 tmp[ne/2];
    ggml_cuda_memcpy_1<ne*sizeof(nv_bfloat16)>(tmp, (const nv_bfloat16 *) vx + i0);
    float2 * dst_f2 = (float2 *) dst;
#pragma unroll
    for (int l = 0; l < ne/2; ++l) {
        dst_f2[l] = ggml_cuda_cast<float2>(tmp[l]);
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_f8_e4m3(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    static_assert(ne == 2 || ne == 4, "bad ne");
    static_assert(std::is_same_v<T, half> || std::is_same_v<T, float>, "unsupported type");
    ggml_fp8_e4m3_t tmp[ne];
    ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, (const ggml_fp8_e4m3_t *) vx + i0);

#pragma unroll
    for (int l = 0; l < ne; ++l) {
        ((T *) dst)[l] = ggml_cuda_cast<T>(tmp[l]);
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q4_0(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    const block_q4_0 * x = (const block_q4_0 *) vx;

    const int64_t ib    =  i0          /  QK4_0;
    const int     iqs   =  i0          % (QK4_0/2);
    const int     shift = (i0 % QK4_0) / (QK4_0/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne, 2>(&q, x[ib].qs + iqs);
#if defined(GGML_USE_HIP)
    // Keep this VMEM read close to its packed-byte dequantization. Hoisting it too far
    // increases VGPR pressure substantially in some FlashAttention vector kernels.
    __builtin_amdgcn_sched_group_barrier(0x20, 1, 0);
#endif // defined(GGML_USE_HIP)
    q >>= 4*shift;
    q &= 0x0F0F0F0F;
    q = __vsub4(q, 0x08080808);

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]);
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * q8[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q4_1(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    const block_q4_1 * x = (const block_q4_1 *) vx;

    const int64_t ib    =  i0          /  QK4_1;
    const int     iqs   =  i0          % (QK4_1/2);
    const int     shift = (i0 % QK4_1) / (QK4_1/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 dm = x[ib].dm;
        const half2 d  = __half2half2( __low2half(dm));
        const half2 m  = __half2half2(__high2half(dm));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]) + m;
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float2 dm = __half22float2(x[ib].dm);

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = dm.x * q8[l] + dm.y;
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q5_0(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    const block_q5_0 * x = (const block_q5_0 *) vx;

    const int64_t ib    =  i0          /  QK5_0;
    const int     idq   =  i0          %  QK5_0;
    const int     iqs   =  i0          % (QK5_0/2);
    const int     shift = (i0 % QK5_0) / (QK5_0/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne, 2>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    {
        int qh;
        ggml_cuda_memcpy_1<ne, 2>(&qh, x[ib].qh);
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            q |= ((qh >> (idq + l)) & 0x00000001) << (8*l + 4);
        }
    }

    q = __vsub4(q, 0x10101010);

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]);
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * q8[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q5_1(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    const block_q5_1 * x = (const block_q5_1 *) vx;

    const int64_t ib    =  i0          /  QK5_1;
    const int     idq   =  i0          %  QK5_1;
    const int     iqs   =  i0          % (QK5_1/2);
    const int     shift = (i0 % QK5_1) / (QK5_1/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    {
        int qh;
        ggml_cuda_memcpy_1<ne>(&qh, x[ib].qh);
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            q |= ((qh >> (idq + l)) & 0x00000001) << (8*l + 4);
        }
    }

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 dm = x[ib].dm;
        const half2 d  = __half2half2( __low2half(dm));
        const half2 m  = __half2half2(__high2half(dm));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]) + m;
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float2 dm = __half22float2(x[ib].dm);

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = dm.x * q8[l] + dm.y;
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q8_0(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    const block_q8_0 * x = (const block_q8_0 *) vx;

    const int64_t ib  = i0 / QK8_0;
    const int     iqs = i0 % QK8_0;

    static_assert(ne % 2 == 0, "bad ne");
    __align__(4) int8_t qs[ne];
    if constexpr (ne % 4 == 0) {
        ggml_cuda_load_ints_a2<ne/4>((int *) qs, x[ib].qs + iqs);
    } else {
        ggml_cuda_memcpy_1<ne, 2>(qs, x[ib].qs + iqs);
    }

    if constexpr (std::is_same<T, half>::value) {
#ifdef FP16_AVAILABLE
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(qs[l0 + 0], qs[l0 + 1]);
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same<T, float>::value) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * qs[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

template <ggml_type type_K, int D, int nthreads>
constexpr __device__ vec_dot_KQ_t get_vec_dot_KQ() {
    if constexpr (type_K == GGML_TYPE_F16) {
        return vec_dot_fattn_vec_KQ_f16<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q4_0) {
        return vec_dot_fattn_vec_KQ_q4_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q4_1) {
        return vec_dot_fattn_vec_KQ_q4_1<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q5_0) {
        return vec_dot_fattn_vec_KQ_q5_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q5_1) {
        return vec_dot_fattn_vec_KQ_q5_1<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q8_0) {
        return vec_dot_fattn_vec_KQ_q8_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_BF16) {
        return vec_dot_fattn_vec_KQ_bf16<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_F8_E4M3) {
        return vec_dot_fattn_vec_KQ_f8_e4m3<D, nthreads>;
    } else {
        static_assert(type_K == -1, "bad type");
        return nullptr;
    }
}

template <ggml_type type_V, typename T, int ne>
constexpr __device__ dequantize_V_t get_dequantize_V() {
    if constexpr (type_V == GGML_TYPE_F16) {
        return dequantize_V_f16<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q4_0) {
        return dequantize_V_q4_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q4_1) {
        return dequantize_V_q4_1<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q5_0) {
        return dequantize_V_q5_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q5_1) {
        return dequantize_V_q5_1<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q8_0) {
        return dequantize_V_q8_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_BF16) {
        return dequantize_V_bf16<float, ne>;
    } else if constexpr (type_V == GGML_TYPE_F8_E4M3) {
        return dequantize_V_f8_e4m3<T, ne>;
    } else {
        static_assert(type_V == -1, "bad type");
        return nullptr;
    }
}

// The KV range of the Q tile of rows [row0, row0 + nrows) from the per-row ranges of ggml_flash_attn_ext_set_kv_ranges
//     ({end, hole_begin, hole_end} per mask row of stream seq): the union of what the rows see, so the largest end and
//     the overlap of the holes. Rows past the mask are the last row again.
static __device__ __forceinline__ void ggml_cuda_fattn_tile_range(
        const int * KV_ranges, const int seq, const int row0, const int nrows, const int ne31, const int ne11,
        int & kv_end, int & hole_lo, int & hole_hi) {
    int end = 0;
    int lo  = 0;
    int hi  = INT_MAX;
    for (int j = 0; j < nrows; ++j) {
        const int   row = min(row0 + j, ne31 - 1);
        const int * r   = KV_ranges + 3*(int64_t(seq)*ne31 + row);
        end = max(end, r[0]);
        lo  = max(lo,  r[1]);
        hi  = min(hi,  r[2]);
    }
    kv_end  = min(end, ne11);
    hole_lo = lo < hi ? lo : 0;
    hole_hi = lo < hi ? hi : 0;
}

// The same for the MMA kernel in units of its KV blocks of nbatch_fa: the end bounds kb0_stop, the hole rounds inwards.
static __device__ __forceinline__ void ggml_cuda_fattn_mma_tile_range(
        const int * KV_ranges, const int seq, const int row0, const int nrows, const int ne31, const int ne11,
        const int nbatch_fa, int & kb0_stop, int & kb0_hole_lo, int & kb0_hole_hi) {
    int kv_end, hole_lo, hole_hi;
    ggml_cuda_fattn_tile_range(KV_ranges, seq, row0, nrows, ne31, ne11, kv_end, hole_lo, hole_hi);
    kb0_stop    = min(kb0_stop, (kv_end + nbatch_fa - 1) / nbatch_fa);
    kb0_hole_lo = (hole_lo + nbatch_fa - 1) / nbatch_fa;
    kb0_hole_hi = hole_hi / nbatch_fa;
}

// The KV range of a Q tile for the vec and tile kernels: KV_max as flash_attn_mask_to_KV_max (fattn.cu), plus a hole [lo, hi) of fully masked
//     FATTN_KQ_STRIDE chunks that the kernels skip - the masked run right below the topmost visible run.
//     A sliding-window layer reads the window of its ring cache (the hole is what lies below it, or between the
//     two halves of a window that wraps around the end of the ring) instead of every cell of the ring.
// Output: KV_max_ptr[0*n + i] = KV_max, [1*n + i] = lo, [2*n + i] = hi, with n = tiles*sequences.
#define FATTN_KV_RANGE_NTHREADS 1024

template <int ncols1>
__launch_bounds__(FATTN_KV_RANGE_NTHREADS, 1)
static __global__ void flash_attn_mask_to_KV_range(
        const half2 * mask_ptr, int * KV_max_ptr, const int ne30, const int ne31, const int ne33, const int64_t s31, const int64_t s33) {
    const half2 * GGML_CUDA_RESTRICT mask   = mask_ptr;
    int         * GGML_CUDA_RESTRICT KV_out = KV_max_ptr;

    // at a few tokens this is one block per call: enough warps that each walks only a few chunks
    constexpr int nwarps = FATTN_KV_RANGE_NTHREADS/WARP_SIZE;

    const int sequence = blockIdx.y;
    const int jt       = blockIdx.x;
    const int lane     = threadIdx.x % WARP_SIZE;
    const int warp     = threadIdx.x / WARP_SIZE;
    const int nwords   = (ne30 + 31) / 32;

    extern __shared__ uint32_t visible[]; // bit c: chunk c holds a finite mask value in one of the tile's rows
    __shared__ int top;  // last visible chunk
    __shared__ int gap;  // last masked chunk below it
    __shared__ int low;  // last visible chunk below that

    mask += (sequence % ne33)*s33;

    for (int w = threadIdx.x; w < nwords; w += blockDim.x) {
        visible[w] = 0;
    }
    if (threadIdx.x == 0) {
        top = -1;
        gap = -1;
        low = -1;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    for (int c = warp; c < ne30; c += nwarps) {
        int all_inf = 1;
#pragma unroll
        for (int j = 0; j < ncols1; ++j) {
            const int row = min(jt*ncols1 + j, ne31 - 1); // the last tile's padding rows repeat its last row
#pragma unroll
            for (int i = 0; i < FATTN_KQ_STRIDE/2; i += WARP_SIZE) {
                const float2 tmp = __half22float2(mask[row*s31 + c*(FATTN_KQ_STRIDE/2) + i + lane]);
                all_inf = all_inf && int(isinf(tmp.x)) && int(isinf(tmp.y));
            }
        }
        all_inf = warp_reduce_all(all_inf);
        if (lane == 0 && !all_inf) {
            atomicOr(&visible[c/32], 1u << (c % 32));
        }
    }
    __syncthreads();

    for (int w = threadIdx.x; w < nwords; w += blockDim.x) {
        if (visible[w]) {
            atomicMax(&top, w*32 + 31 - __clz(visible[w]));
        }
    }
    __syncthreads();

    const int c_top = top;
    for (int w = threadIdx.x; w*32 < c_top; w += blockDim.x) {
        const int      n_below = min(32, c_top - w*32);
        const uint32_t masked  = ~visible[w] & (n_below == 32 ? 0xFFFFFFFFu : (1u << n_below) - 1u);
        if (masked) {
            atomicMax(&gap, w*32 + 31 - __clz(masked));
        }
    }
    __syncthreads();

    const int c_gap = gap;
    for (int w = threadIdx.x; w*32 < c_gap; w += blockDim.x) {
        const int      n_below = min(32, c_gap - w*32);
        const uint32_t vis     = visible[w] & (n_below == 32 ? 0xFFFFFFFFu : (1u << n_below) - 1u);
        if (vis) {
            atomicMax(&low, w*32 + 31 - __clz(vis));
        }
    }
    __syncthreads();

    if (threadIdx.x != 0) {
        return;
    }

    const int n = gridDim.x*gridDim.y;
    const int i = sequence*gridDim.x + jt;
    KV_out[0*n + i] = (c_top + 1)*FATTN_KQ_STRIDE;
    KV_out[1*n + i] = c_gap >= 0 ? (low + 1)*FATTN_KQ_STRIDE : 0;
    KV_out[2*n + i] = c_gap >= 0 ? (c_gap + 1)*FATTN_KQ_STRIDE : 0;
}

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream);

#define FATTN_PAGED_CHUNK 32
#define FATTN_PAGED_MAX_Q 8 // queries with one chunk list, one block each

// page-sparse decode: per (sequence, q head) mask row, the ordered list of visible chunks of FATTN_PAGED_CHUNK cells,
// written as a row [n, chunks...] of n_chunks + 1 ints (the layout of ggml_flash_attn_ext_set_chunk_list).
// A chunk counts as visible iff its first cell is, so the mask has to be chunk-aligned (page blocks, sink, window up to pos).
__launch_bounds__(256, 1)
static __global__ void flash_attn_mask_to_chunks(
        const half * mask_ptr, int * rows, const int n_chunks, const int ne02, const int ne32, const int ne33,
        const int64_t s32, const int64_t s33) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(mask_ptr, rows, n_chunks, ne02, ne32, ne33, s32, s33);
    NO_DEVICE_CODE;
#else
    constexpr int nwarps = 256/WARP_SIZE;

    const int list     = blockIdx.x;
    const int sequence = list / ne02;
    const int head     = list - sequence*ne02;
    const int lane     = threadIdx.x % WARP_SIZE;
    const int warp     = threadIdx.x / WARP_SIZE;

    const half * mask = mask_ptr + (sequence % ne33)*s33 + (head % ne32)*s32;
    int        * row  = rows + int64_t(list)*(n_chunks + 1);
    int        * out  = row + 1;

    __shared__ int warp_counts[nwarps];

    ggml_cuda_pdl_sync();

    int base = 0;
    for (int c0 = 0; c0 < n_chunks; c0 += 256) {
        const int  c   = c0 + threadIdx.x;
        const bool vis = c < n_chunks && !isinf(__half2float(mask[int64_t(c)*FATTN_PAGED_CHUNK]));

        const unsigned ballot = __ballot_sync(0xFFFFFFFF, vis);
        if (lane == 0) {
            warp_counts[warp] = __popc(ballot);
        }
        __syncthreads();

        int off = 0;
        int tot = 0;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            const int n = warp_counts[w];
            off += w < warp ? n : 0;
            tot += n;
        }
        if (vis) {
            out[base + off + __popc(ballot & ((1u << lane) - 1u))] = c;
        }
        base += tot;
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        row[0] = base;
    }
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

template<int D, int ncols1, int ncols2> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_stream_k_fixup_uniform(
        float * dst_ptr,
        const float2 * dst_fixup_ptr,
        const int ne01, const int ne02,
        const int ne12, const int nblocks_stream_k,
        const int gqa_ratio,
        const int blocks_per_tile,
        const uint3 fd_iter_j_z_ne12,
        const uint3 fd_iter_j_z,
        const uint3 fd_iter_j) {
    constexpr int ncols = ncols1*ncols2;
    ggml_cuda_pdl_lc();
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    const float2 * GGML_CUDA_RESTRICT dst_fixup = dst_fixup_ptr;

    const int tile_idx = blockIdx.x; // One block per output tile.
    const int j        = blockIdx.y;
    const int c        = blockIdx.z;
    const int jc       = j*ncols2 + c;
    const int tid      = threadIdx.x;

    // nblocks_stream_k is a multiple of ntiles_dst (== gridDim.x), so each tile gets the same number of blocks.
    const int b_first = tile_idx * blocks_per_tile;
    const int b_last  = b_first + blocks_per_tile - 1;

    const float * dst_fixup_data = ((const float *) dst_fixup) + nblocks_stream_k*(2*2*ncols);

    // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index
    const uint2 dm0 = fast_div_modulo(tile_idx, fd_iter_j_z_ne12);
    const uint2 dm1 = fast_div_modulo(dm0.y,    fd_iter_j_z);
    const uint2 dm2 = fast_div_modulo(dm1.y,    fd_iter_j);

    const int sequence = dm0.x;
    const int z_KV     = dm1.x;
    const int zt_gqa   = dm2.x;
    const int jt       = dm2.y;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    if (jt*ncols1 + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    dst += sequence*ne02*ne01*D + jt*ne02*(ncols1*D) + zt_Q*D + (j*ne02 + c)*D + tid;

    // Partial i is the one of block b_first + i. The last one is in dst, the others are added to it from i = nfix-1 down to 0.
    const int nfix = blocks_per_tile - 1;
    extern __shared__ float2 meta[];  // [nfix + 1]: KQ max and rowsum of each partial
    float2 * scale = meta + nfix + 1; // [nfix]: scale of the sum so far and of partial i, in step i

    ggml_cuda_pdl_sync();
    // Load the partial result that needs a fixup
    float dst_val = *dst;
    for (int i = tid; i <= nfix; i += D) {
        meta[i] = dst_fixup[i == nfix ? b_last*ncols + jc : (nblocks_stream_k + b_first + i)*ncols + jc];
    }

    // One block per column and the partials are in DRAM: the loads of nchunk partials go out before their steps, and the
    //     scales are computed while the first chunk loads.
    constexpr int nchunk = 32;
    float rowsum = 0.0f;
    for (int i0 = nfix - 1; i0 >= 0; i0 -= nchunk) {
        float dst_add[nchunk];
#pragma unroll
        for (int k = 0; k < nchunk; ++k) {
            if (i0 - k >= 0) {
                dst_add[k] = dst_fixup_data[(b_first + i0 - k)*ncols*D + jc*D + tid];
            }
        }

        if (i0 == nfix - 1) {
            __syncthreads();

            // The max after step i is the max of partials i..nfix (exact in any order): one warp finds it for all steps
            //     with a scan, so that the scales of each step are computed once per block.
            if (tid < WARP_SIZE) {
                float max_val = meta[nfix].x;
                for (int j0 = nfix - 1; j0 >= 0; j0 -= WARP_SIZE) {
                    const int   i       = j0 - tid;
                    const float max_add = i >= 0 ? meta[i].x : -INFINITY;

                    float max_val_new = max_add;
#pragma unroll
                    for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
                        const float t = __shfl_up_sync(0xFFFFFFFF, max_val_new, offset, WARP_SIZE);
                        if (tid >= offset) {
                            max_val_new = fmaxf(max_val_new, t);
                        }
                    }
                    max_val_new = fmaxf(max_val_new, max_val);

                    const float max_val_prev = __shfl_up_sync(0xFFFFFFFF, max_val_new, 1, WARP_SIZE);
                    const float max_val_old  = tid == 0 ? max_val : max_val_prev;

                    if (i >= 0) {
                        const float diff_val = max_val_old - max_val_new;
                        const float diff_add = max_add     - max_val_new;

                        const float scale_val = diff_val >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_val) : 0.0f;
                        const float scale_add = diff_add >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_add) : 0.0f;

                        scale[i] = make_float2(scale_val, scale_add);
                    }
                    max_val = __shfl_sync(0xFFFFFFFF, max_val_new, WARP_SIZE - 1, WARP_SIZE);
                }
            }
            __syncthreads();

            rowsum = meta[nfix].y;
        }

#pragma unroll
        for (int k = 0; k < nchunk; ++k) {
            if (i0 - k >= 0) {
                const float2 s = scale[i0 - k];

                dst_val = s.x*dst_val + s.y*dst_add[k];
                rowsum  = s.x*rowsum  + s.y*meta[i0 - k].y;
            }
        }
    }

    // Write back final result:
    *dst = fattn_normalize(dst_val, rowsum);
}

// General fixup kernel for the case where the number of blocks per tile is not uniform across tiles
// (blocks_num.x not a multiple of ntiles_dst)
template <int D, int ncols1, int ncols2> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_stream_k_fixup_general(
        float * dst_ptr,
        const float2 * dst_fixup_ptr,
        const int ne01, const int ne02,
        const int gqa_ratio,
        const int total_work,
        const uint3 fd_iter_k_j_z_ne12,
        const uint3 fd_iter_k_j_z,
        const uint3 fd_iter_k_j,
        const uint3 fd_iter_k) {
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    const float2 * GGML_CUDA_RESTRICT dst_fixup = dst_fixup_ptr;
    constexpr int ncols = ncols1*ncols2;

    const int bidx0 = blockIdx.x;
    const int j     = blockIdx.y;
    const int c     = blockIdx.z;
    const int jc    = j*ncols2 + c;
    const int tid   = threadIdx.x;

    const float * dst_fixup_data = ((const float *) dst_fixup) + gridDim.x*(2*2*ncols);

    const int kbc0      = int64_t(bidx0 + 0)*total_work / gridDim.x;
    const int kbc0_stop = int64_t(bidx0 + 1)*total_work / gridDim.x;

    const bool did_not_have_any_data   = kbc0 == kbc0_stop;
    const bool wrote_beginning_of_tile = fastmodulo(kbc0, fd_iter_k) == 0;
    const bool did_not_write_last      = fastdiv(kbc0, fd_iter_k) == fastdiv(kbc0_stop, fd_iter_k) && fastmodulo(kbc0_stop, fd_iter_k) != 0;
    if (did_not_have_any_data || wrote_beginning_of_tile || did_not_write_last) {
        return;
    }

    // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index
    const uint2 dm0 = fast_div_modulo(kbc0, fd_iter_k_j_z_ne12);
    const uint2 dm1 = fast_div_modulo(dm0.y, fd_iter_k_j_z);
    const uint2 dm2 = fast_div_modulo(dm1.y, fd_iter_k_j);
    const uint2 dm3 = fast_div_modulo(dm2.y, fd_iter_k);

    const int sequence = dm0.x;
    const int z_KV     = dm1.x;
    const int zt_gqa   = dm2.x;
    const int jt       = dm3.x;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    if (jt*ncols1 + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    dst += sequence*ne02*ne01*D + jt*ne02*(ncols1*D) + zt_Q*D + (j*ne02 + c)*D + tid;

    // Load the partial result that needs a fixup:
    float dst_val = 0.0f;
    float max_val = 0.0f;
    float rowsum  = 0.0f;
    ggml_cuda_pdl_sync();
    {
        dst_val = *dst;

        const float2 tmp = dst_fixup[bidx0*ncols + jc];
        max_val = tmp.x;
        rowsum  = tmp.y;
    }

    // Iterate over previous blocks and compute the combined results.
    // All CUDA blocks that get here must have a previous block that needs a fixup.
    const int tile_kbc0 = fastdiv(kbc0, fd_iter_k);
    int bidx = bidx0 - 1;
    int kbc_stop = kbc0;
    while(true) {
        const int kbc = int64_t(bidx)*total_work / gridDim.x;
        if (kbc == kbc_stop) { // Did not have any data.
            bidx--;
            kbc_stop = kbc;
            continue;
        }

        const float dst_add = dst_fixup_data[bidx*ncols*D + jc*D + tid];

        const float2 tmp = dst_fixup[(gridDim.x + bidx)*ncols + jc];

        // Scale the current and new value accumulators depending on the max. values.
        const float max_val_new = fmaxf(max_val, tmp.x);

        const float diff_val = max_val - max_val_new;
        const float diff_add = tmp.x   - max_val_new;

        const float scale_val = diff_val >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_val) : 0.0f;
        const float scale_add = diff_add >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_add) : 0.0f;

        dst_val = scale_val*dst_val + scale_add*dst_add;
        rowsum  = scale_val*rowsum  + scale_add*tmp.y;

        max_val = max_val_new;

        // If this block started in a previous tile we are done and don't need to combine additional partial results.
        if (fastmodulo(kbc, fd_iter_k) == 0 || fastdiv(kbc, fd_iter_k) < uint32_t(tile_kbc0)) {
            break;
        }
        bidx--;
        kbc_stop = kbc;
    }

    // Write back final result:
    *dst = fattn_normalize(dst_val, rowsum);
}

// The columns of a head go to D/DS blocks of DS threads, so that more SMs read the partial results; each block finds the
//   max of all partials (exact in any order) and their scales in parallel, then every column sums its partials in order,
//   which gives the values of one block per head.
// gate: nullptr, or the rows of the gate (one per head and token, gate_s1 floats apart) of sigmoid(gate) * attn, which
//   dst then gets (see ggml_cuda_try_fuse_fattn_gate)
template<int D, int DS> // D == head size, DS == columns per block
__launch_bounds__(DS, 1)
static __global__ void flash_attn_combine_results(
        const float  * VKQ_parts_ptr,
        const float2 * VKQ_meta_ptr,
        float * dst_ptr,
        const int parallel_blocks,
        block_q8_1 * q8_dst,
        const float * gate,
        const int64_t gate_s1,
        const int lse) {
    static_assert(D % DS == 0 && (DS == D || DS % WARP_SIZE == 0), "bad column split");
    ggml_cuda_pdl_lc();
    const float  * GGML_CUDA_RESTRICT VKQ_parts = VKQ_parts_ptr;
    const float2 * GGML_CUDA_RESTRICT VKQ_meta  = VKQ_meta_ptr;
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    // Dimension 0: threadIdx.x and the slice of blockIdx.z
    // Dimension 1: blockIdx.x
    // Dimension 2: blockIdx.y
    // Dimension 3: blockIdx.z / (D/DS)
    // Memory layout is permuted with [0, 2, 1, 3]

    constexpr int nslices = D/DS;

    const int ne01 = gridDim.x;
    const int ne02 = gridDim.y;

    const int col      = blockIdx.x;
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z / nslices;

    const int j_dst_unrolled = (sequence*ne01 + col)*ne02 + head;

    // ggml_flash_attn_ext_set_lse: one more row after the heads of each token holds the log-sum-exp of each head
    float * dst_lse = lse ? dst + ((sequence*ne01 + col)*(ne02 + 1) + ne02)*D + head : nullptr;

    VKQ_parts += j_dst_unrolled * parallel_blocks*D;
    VKQ_meta  += j_dst_unrolled * parallel_blocks;
    dst       += (lse ? (sequence*ne01 + col)*(ne02 + 1) + head : j_dst_unrolled) * D;

    const int tid = threadIdx.x;
    const int d   = (blockIdx.z % nslices)*DS + tid;
    __builtin_assume(tid < DS);

    extern __shared__ float2 meta[];
    ggml_cuda_pdl_sync();
    for (int i = tid; i < 2*parallel_blocks; i += DS) {
        ((float *) meta)[i] = ((const float *)VKQ_meta) [i];
    }

    __syncthreads();

    float kqmax;
    if constexpr (DS % WARP_SIZE == 0) {
        kqmax = -INFINITY;
        for (int l = tid; l < parallel_blocks; l += DS) {
            kqmax = max(kqmax, meta[l].x);
        }
        kqmax = warp_reduce_max(kqmax);
        if constexpr (DS > WARP_SIZE) {
            __shared__ float kqmax_warp[DS/WARP_SIZE];
            if (tid % WARP_SIZE == 0) {
                kqmax_warp[tid / WARP_SIZE] = kqmax;
            }
            __syncthreads();
#pragma unroll
            for (int w = 0; w < DS/WARP_SIZE; ++w) {
                kqmax = max(kqmax, kqmax_warp[w]);
            }
        }
    } else {
        kqmax = meta[0].x;
        for (int l = 1; l < parallel_blocks; ++l) {
            kqmax = max(kqmax, meta[l].x);
        }
        __syncthreads();
    }

    // the scale of each partial in place of its max
    for (int l = tid; l < parallel_blocks; l += DS) {
        meta[l].x = expf(meta[l].x - kqmax);
    }

    __syncthreads();

    // A column is one thread and a launch is a few blocks per head (1-2 warps an SM), so the partials (in DRAM, not L2,
    //     by the time this runs) are latency-bound: the loads of 64 partials go out before their sums, which keep their
    //     order. The compiler's own unroll of 16 waited on 20 rounds of loads at 320 partials (100k cells).
    constexpr int nchunk = 64;
    float VKQ_numerator   = 0.0f;
    float VKQ_denominator = 0.0f;
    int l = 0;
    for (; l + nchunk <= parallel_blocks; l += nchunk) {
        float part[nchunk];
#pragma unroll
        for (int i = 0; i < nchunk; ++i) {
            part[i] = VKQ_parts[(l + i)*D + d];
        }
#pragma unroll
        for (int i = 0; i < nchunk; ++i) {
            const float KQ_max_scale = meta[l + i].x;

            VKQ_numerator   += KQ_max_scale * part[i];
            VKQ_denominator += KQ_max_scale * meta[l + i].y;
        }
    }
    for (; l < parallel_blocks; ++l) {
        const float KQ_max_scale = meta[l].x;

        VKQ_numerator   += KQ_max_scale * VKQ_parts[l*D + d];
        VKQ_denominator += KQ_max_scale * meta[l].y;
    }

    float val = fattn_normalize(VKQ_numerator, VKQ_denominator);
    if (lse) {
        // a share whose cells are all masked has no weight in the combination, and must not give NaN
        val = VKQ_denominator > 0.0f ? val : 0.0f;
        if (d == 0) {
            *dst_lse = VKQ_denominator > 0.0f ? kqmax + logf(VKQ_denominator) : -INFINITY;
        }
    }
    if (gate != nullptr) {
        // as ggml_cuda_op_cont_unary_mul computes it
        val = ggml_cuda_op_sigmoid_single(gate[j_dst_unrolled*gate_s1 + d]) * val;
    }
    dst[d] = val;

    // the q8_1 copy of one token's output for the matmul that reads it (D a multiple of 32), see launch_fattn
    if (q8_dst != nullptr) {
        quantize_q8_1_lane(val, q8_dst + (j_dst_unrolled*D + d)/QK8_1, d % QK8_1);
    }
}

template <int ncols1>
void launch_fattn_mask_to_KV_max(const ggml_cuda_kernel_launch_params & params, const half2 * mask, int * KV_max, int iter_k, int64_t s31, uint3 ne33, int64_t s33);

template <int ncols1>
void launch_fattn_mask_pos_to_KV_max(const ggml_cuda_kernel_launch_params & params, const int32_t * pack, int * KV_max, int iter_k, uint3 ne33, int64_t s33);

// Whether K and V are large enough for the vec and tile kernels to gain from the scan of the mask for the cells to skip
//     (see launch_fattn)
static inline bool ggml_cuda_fattn_range_scan_pays(const ggml_tensor * K, const ggml_tensor * V, const bool V_is_K_view) {
    static const int64_t range_min_kv = [] {
        const char * env = getenv("GGML_CUDA_FATTN_RANGE_MIN_KV");
        return env != nullptr ? (int64_t) atoll(env) : (int64_t) 4096;
    }();
    static const int64_t range_min_bytes = [] {
        const char * env = getenv("GGML_CUDA_FATTN_RANGE_MIN_MIB");
        return (env != nullptr ? (int64_t) atoll(env) : (int64_t) 8) << 20;
    }();
    const int64_t kv_bytes = K->ne[1]*K->ne[2]*K->ne[3]*
        (int64_t) (ggml_row_size(K->type, K->ne[0]) + (V_is_K_view ? 0 : ggml_row_size(V->type, V->ne[0])));
    return range_min_kv > 0 && K->ne[1] >= range_min_kv && kv_bytes >= range_min_bytes;
}

template <int DV, int ncols1, int ncols2>
void launch_fattn(
    ggml_backend_cuda_context & ctx, ggml_tensor * dst, fattn_kernel_t fattn_kernel, const int nwarps, const size_t nbytes_shared,
    const int nbatch_fa, const bool need_f16_K, const bool need_f16_V, const bool stream_k, const bool use_sparse,
    const int warp_size = WARP_SIZE, const bool async_kv_preload = false, const bool paged = false
) {
    constexpr int ncols = ncols1 * ncols2;

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    // with kv_rows the kernel iterates over the mask columns and reads K/V rows through kv_rows
    const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : K->ne[1];
    GGML_ASSERT(!kv_rows || !use_sparse);

    // ggml_flash_attn_ext_set_mask_pos: the mask is the position pack (fattn_mask_pos_pack) of the shape of the mask it
    //   stands for, with the strides of the pack, read by the stream-k MMA kernel only (ggml_cuda_flash_attn_ext)
    const bool mask_pos = ggml_flash_attn_ext_has_mask_pos(dst);
    GGML_ASSERT(!mask_pos || (mask != nullptr && stream_k && !use_sparse && !kv_rows && !paged));

    ggml_tensor * KQV = dst;

    // ggml_flash_attn_ext_set_lse: the log-sum-exp comes out of the combine of the parallel blocks
    const bool lse = ggml_get_op_params_i32(dst, 7) != 0;
    GGML_ASSERT(!lse || (!stream_k && !use_sparse));

    GGML_ASSERT(Q->type == GGML_TYPE_F32);
    GGML_ASSERT(KQV->type == GGML_TYPE_F32);

    GGML_ASSERT(Q->nb[0] == ggml_element_size(Q));
    GGML_ASSERT(K->nb[0] == ggml_element_size(K));
    GGML_ASSERT(V->nb[0] == ggml_element_size(V));

    GGML_ASSERT(!mask || mask->type == GGML_TYPE_F16);

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t main_stream = ctx.stream();
    const int id  = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[id].cc;
    const int nsm = ggml_cuda_info().devices[id].nsm;

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(KQV, need_f16_K, need_f16_V);

    ggml_cuda_pool_alloc<int>    KV_max(pool);
    ggml_cuda_pool_alloc<float>  dst_tmp(pool);
    ggml_cuda_pool_alloc<float2> dst_tmp_meta(pool);

    const char * K_data = (const char *) K->data;
    size_t nb11 = K->nb[1];
    size_t nb12 = K->nb[2];
    size_t nb13 = K->nb[3];

    const char * V_data = (const char *) V->data;
    size_t nb21 = V->nb[1];
    size_t nb22 = V->nb[2];
    size_t nb23 = V->nb[3];

    // sparse: a query tile of ncols1 queries shares one index list, the union of the queries' visible columns
    int32_t n_kv_max = 0;
    size_t  n_lists  = 0;
    if (use_sparse) {
        GGML_ASSERT(mask != nullptr);
        const int32_t n_kv_max_query = ggml_get_op_params_i32(KQV, 4);
        GGML_ASSERT(n_kv_max_query > 0);
        // a batch narrower than the tile has only Q->ne[1] distinct queries per list
        const int64_t ncols1_eff = std::min<int64_t>(ncols1, Q->ne[1]);
        n_kv_max = std::min<int64_t>(K->ne[1], ncols1_eff*n_kv_max_query);

        n_lists = size_t((Q->ne[1] + ncols1 - 1) / ncols1) * mask->ne[3];

        KV_max.alloc(size_t(n_kv_max)*n_lists + n_lists);
        ggml_cuda_flash_attn_ext_compact_mask(mask, KV_max.ptr, KV_max.ptr + size_t(n_kv_max)*n_lists, Q->ne[1], ncols1, n_kv_max, main_stream);
    }

    // the kernel reads only the rows listed by kv_rows or by the sparse indices, and row 0 for the padding
    const int32_t * rows   = kv_rows ? (const int32_t *) kv_rows->data : use_sparse ? KV_max.ptr : nullptr;
    const int64_t   n_rows = kv_rows ? ggml_nelements(kv_rows) : use_sparse ? int64_t(n_kv_max)*int64_t(n_lists) : 0;

    if (need_f16_K && K->type != GGML_TYPE_F16) {
        const size_t bs = ggml_blck_size(K->type);
        const size_t ts = ggml_type_size(K->type);

        GGML_ASSERT(f16_extra.K != 0);
        half * K_f16 = (half *) f16_extra.K;
        if (ggml_is_contiguously_allocated(K)) {
            // the row lists index one K/V stream: with several streams (separate slots) convert all of it
            const to_fp16_rows_cuda_t to_fp16_rows = rows && (kv_rows || K->ne[3] == 1) && nb12*bs == K->ne[0]*ts && nb11 == K->ne[2]*nb12 ?
                ggml_get_to_fp16_rows_cuda(K->type) : nullptr;
            if (to_fp16_rows) {
                to_fp16_rows(K_data, K_f16, K->ne[0]*K->ne[2], K->ne[1], rows, n_rows, main_stream);
            } else {
                to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(K->type);
                to_fp16(K_data, K_f16, ggml_nelements(K), main_stream);
            }

            nb11 = nb11*bs*sizeof(half)/ts;
            nb12 = nb12*bs*sizeof(half)/ts;
            nb13 = nb13*bs*sizeof(half)/ts;
        } else {
            GGML_ASSERT(K->nb[0] == ts);
            to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(K->type);
            const int64_t s01 = nb11 / ts;
            const int64_t s02 = nb12 / ts;
            const int64_t s03 = nb13 / ts;
            to_fp16(K_data, K_f16, K->ne[0], K->ne[1], K->ne[2], K->ne[3], s01, s02, s03, main_stream);

            nb11 = K->ne[0] * sizeof(half);
            nb12 = K->ne[1] * nb11;
            nb13 = K->ne[2] * nb12;
        }
        K_data = (char *) K_f16;
    }

    if (need_f16_V && V->type != GGML_TYPE_F16) {
        if (V_is_K_view) {
            V_data = K_data;
            nb21   = nb11;
            nb22   = nb12;
            nb23   = nb13;
        } else {
            const size_t bs = ggml_blck_size(V->type);
            const size_t ts = ggml_type_size(V->type);

            GGML_ASSERT(f16_extra.V != 0);
            half * V_f16 = (half *) f16_extra.V;
            if (ggml_is_contiguously_allocated(V)) {
                const to_fp16_rows_cuda_t to_fp16_rows = rows && (kv_rows || V->ne[3] == 1) && nb22*bs == V->ne[0]*ts && nb21 == V->ne[2]*nb22 ?
                    ggml_get_to_fp16_rows_cuda(V->type) : nullptr;
                if (to_fp16_rows) {
                    to_fp16_rows(V_data, V_f16, V->ne[0]*V->ne[2], V->ne[1], rows, n_rows, main_stream);
                } else {
                    to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(V->type);
                    to_fp16(V_data, V_f16, ggml_nelements(V), main_stream);
                }
                V_data = (char *) V_f16;

                nb21 = nb21*bs*sizeof(half)/ts;
                nb22 = nb22*bs*sizeof(half)/ts;
                nb23 = nb23*bs*sizeof(half)/ts;
            } else {
                GGML_ASSERT(V->nb[0] == ts);
                to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(V->type);
                const int64_t s01 = nb21 / ts;
                const int64_t s02 = nb22 / ts;
                const int64_t s03 = nb23 / ts;
                to_fp16(V_data, V_f16, V->ne[0], V->ne[1], V->ne[2], V->ne[3], s01, s02, s03, main_stream);

                nb21 = V->ne[0] * sizeof(half);
                nb22 = V->ne[1] * nb21;
                nb23 = V->ne[2] * nb22;
            }
            V_data = (char *) V_f16;
        }
    }

    const int ntiles_x     = ((Q->ne[1] + ncols1 - 1) / ncols1);
    const int gqa_ratio    = Q->ne[2] / K->ne[2];
    const int ntiles_z_gqa = ((gqa_ratio + ncols2 - 1) / ncols2);
    const int ntiles_dst   = ntiles_x * ntiles_z_gqa * K->ne[2] * Q->ne[3];

    // paged (vector kernel, one query per block): per (sequence, q head) a row [n, chunks...] of n_kv/FATTN_PAGED_CHUNK + 1 ints,
    // from the op's chunk list (src[6]) or else from the mask
    const ggml_tensor * chunk_list = KQV->src[7];
    GGML_ASSERT(!chunk_list || paged);
    int64_t n_kv_paged = 0;
    if (paged) {
        GGML_ASSERT(!use_sparse && !stream_k && !kv_rows && mask != nullptr && ncols1 == 1 && (Q->ne[1] == 1 || chunk_list));
        GGML_ASSERT(K->ne[1] % FATTN_PAGED_CHUNK == 0 && mask->ne[0] == K->ne[1]);
        const int32_t n_kv_max_query = ggml_get_op_params_i32(KQV, 4);
        GGML_ASSERT(n_kv_max_query > 0);
        n_kv_paged = std::min<int64_t>(K->ne[1], n_kv_max_query);

        const int n_lists  = Q->ne[2]*Q->ne[3];
        const int n_chunks = K->ne[1]/FATTN_PAGED_CHUNK;
        if (chunk_list) {
            // a graph shrunk in place to the n_kv of the ubatch (ggml_backend_sched_reshape) keeps the lists it was built
            //   with: rows of more chunks than the cache view has, whose entries lie inside it
            GGML_ASSERT(chunk_list->ne[0] >= n_chunks + 1 && chunk_list->ne[1] == Q->ne[2] && chunk_list->ne[2] == Q->ne[3]);
            GGML_ASSERT(ggml_is_contiguous(chunk_list));
        } else {
            KV_max.alloc(size_t(n_lists)*(n_chunks + 1));

            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(dim3(n_lists, 1, 1), dim3(256, 1, 1), 0, main_stream);
            ggml_cuda_kernel_launch(flash_attn_mask_to_chunks, launch_params,
                (const half *) mask->data, KV_max.ptr, n_chunks, int(Q->ne[2]), int(mask->ne[2]), int(mask->ne[3]),
                int64_t(mask->nb[2]/sizeof(half)), int64_t(mask->nb[3]/sizeof(half)));
            CUDA_CHECK(cudaGetLastError());
        }
    }

    // Optional optimization where the mask is scanned to determine whether part of the calculation can be skipped.
    // Only worth the overhead if there is at lease one FATTN_KQ_STRIDE x FATTN_KQ_STRIDE square to be skipped or
    //     multiple sequences of possibly different lengths, or kv_rows lists that end with padding.
    // The vec and tile kernels (no stream-k) also skip the fully masked hole below the last visible run: at a few
    //     tokens that pays from a few thousand cells, e.g. a sliding-window layer reading its window of a ring cache
    //     sized for a large ubatch. GGML_CUDA_FATTN_RANGE_MIN_KV sets the threshold, 0 turns the scan off. The scan
    //     (~4 us) also needs enough K and V bytes to skip: muse-glimmer's 512 B of KV per cell lost 1.2% at 5k cells,
    //     gemma-4-31B's 4 KiB gained 3.6%; GGML_CUDA_FATTN_RANGE_MIN_MIB sets that threshold.
    const bool scan_range = !stream_k && ggml_cuda_fattn_range_scan_pays(K, V, V_is_K_view);
    int * KV_range = nullptr; // the scan of the vec and tile kernels, KV_max or a cached copy

    // The KV ranges of the mask rows when the graph gives them (ggml_flash_attn_ext_set_kv_ranges): then no scan runs,
    //     and a bound on the cells a row sees (a sliding window) sizes the KV split of the vec and tile kernels to the
    //     window instead of the cache. LLAMA_KQ_RANGES=0 leaves them out of the graph. They are in cells, so not
    //     for the mask columns of kv_rows.
    const ggml_tensor * ranges = KQV->src[6];
    const bool use_ranges = ranges != nullptr && !kv_rows && mask != nullptr && mask->ne[2] == 1 && !use_sparse && !paged &&
        K->ne[1] % FATTN_KQ_STRIDE == 0 && ranges->ne[1] == mask->ne[1] && ranges->ne[3] == mask->ne[3];
    const int * KV_ranges_dev = use_ranges ? (const int *) ranges->data : nullptr;
    const int32_t n_visible_max = use_ranges && !stream_k ? ggml_get_op_params_i32(KQV, 5) : 0;

    // a mask with a head dimension differs per head, the scans read the rows of head 0 only
    // the KV_max scan of stream-k reads ncols1 mask rows of every tile, the range scan clamps the rows of the last tile
    const bool scan_mask = !use_ranges && !use_sparse && !paged && mask && mask->ne[2] == 1 &&
        (!stream_k || mask->ne[1]/ncols1 >= ntiles_x) &&
        n_kv_cols % FATTN_KQ_STRIDE == 0 && (Q->ne[1] >= 1024 || Q->ne[3] > 1 || scan_range || (kv_rows && stream_k));
    if (scan_mask && !stream_k) {
        const int64_t s31 = mask->nb[1] / sizeof(half2);
        const int64_t s33 = mask->nb[3] / sizeof(half2);

        const dim3 blocks_num_KV_range(ntiles_x, Q->ne[3], 1);
        const dim3 block_dim_KV_range(FATTN_KV_RANGE_NTHREADS, 1, 1);

        const int ne_KV_range = blocks_num_KV_range.x*blocks_num_KV_range.y;
        const int iter_k = K->ne[1] / FATTN_KQ_STRIDE;
        const size_t nbytes_shared_KV_range = ((iter_k + 31)/32)*sizeof(uint32_t);

        // the ranges of an earlier FA over the same mask, unless a node wrote the mask since (cublas_input_invalidate);
        //     only the memory of graph tensors is followed by the invalidation
        const char * mask_base = mask->buffer ? (const char *) ggml_backend_buffer_get_base(mask->buffer) : nullptr;
        const bool keep = !ggml_cuda_info().devices[ctx.device].vmm && mask_base != nullptr &&
            (const char *) mask->data >= mask_base &&
            (const char *) mask->data + ggml_nbytes(mask) <= mask_base + ggml_backend_buffer_get_size(mask->buffer);
        for (int e = 0; keep && e < ggml_backend_cuda_context::FATTN_RANGE_ENTRIES; ++e) {
            const ggml_backend_cuda_context::fattn_range_input & cached = ctx.fattn_range[e];
            if (cached.buf && cached.data == mask->data && cached.n_kv == K->ne[1] && cached.ncols1 == ncols1 &&
                    cached.ntiles_x == ntiles_x && cached.n_seq == Q->ne[3] && cached.stream_no == ctx.curr_stream_no &&
                    std::equal(mask->ne, mask->ne + GGML_MAX_DIMS, cached.ne) &&
                    std::equal(mask->nb, mask->nb + GGML_MAX_DIMS, cached.nb)) {
                KV_range = cached.buf->get();
                break;
            }
        }
        if (KV_range == nullptr) {
            if (keep) {
                ggml_backend_cuda_context::fattn_range_input & cached = ctx.fattn_range[ctx.fattn_range_next];
                ctx.fattn_range_next = (ctx.fattn_range_next + 1) % ggml_backend_cuda_context::FATTN_RANGE_ENTRIES;
                cached.buf = std::make_unique<ggml_cuda_pool_alloc<int>>(pool, 3*ne_KV_range);
                cached.data   = mask->data;
                cached.nbytes = mask->nb[0];
                for (int i = 0; i < GGML_MAX_DIMS; ++i) {
                    cached.nbytes += (mask->ne[i] - 1)*mask->nb[i];
                }
                std::copy_n(mask->ne, GGML_MAX_DIMS, cached.ne);
                std::copy_n(mask->nb, GGML_MAX_DIMS, cached.nb);
                cached.n_kv      = K->ne[1];
                cached.ncols1    = ncols1;
                cached.ntiles_x  = ntiles_x;
                cached.n_seq     = Q->ne[3];
                cached.stream_no = ctx.curr_stream_no;
                KV_range = cached.buf->get();
            } else {
                KV_max.alloc(3*ne_KV_range);
                KV_range = KV_max.ptr;
            }
            ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(
                blocks_num_KV_range, block_dim_KV_range, nbytes_shared_KV_range, main_stream);
            ggml_cuda_kernel_launch(flash_attn_mask_to_KV_range<ncols1>, launch_params,
                (const half2 *) mask->data, KV_range, iter_k, (int) mask->ne[1], (int) mask->ne[3], s31, s33);
            CUDA_CHECK(cudaGetLastError());
        }
    } else if (scan_mask) {
        const int64_t s31 = mask->nb[1] / sizeof(half2);
        const int64_t s33 = mask->nb[3] / sizeof(half2);

        const dim3 blocks_num_KV_max(ntiles_x, Q->ne[3], 1);
        const dim3 block_dim_KV_max(FATTN_KQ_STRIDE/2, 1, 1);

        const int ne_KV_max = blocks_num_KV_max.x*blocks_num_KV_max.y;
        const int iter_k = n_kv_cols / FATTN_KQ_STRIDE;

        KV_max.alloc(ne_KV_max);
        ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_KV_max, block_dim_KV_max, 0, main_stream);
        if (mask_pos) {
            launch_fattn_mask_pos_to_KV_max<ncols1>(launch_params,
                (const int32_t *) mask->data, KV_max.ptr, iter_k, init_fastdiv_values(mask->ne[3]), int64_t(mask->nb[3]/sizeof(int32_t)));
        } else {
            launch_fattn_mask_to_KV_max<ncols1>(launch_params,
                (const half2 *) mask->data, KV_max.ptr, iter_k, s31, init_fastdiv_values(mask->ne[3]), s33);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    // K/V are shared by all slices when read through kv_rows
    if (kv_rows) {
        nb13 = 0;
        nb23 = 0;
    }

    const dim3 block_dim(warp_size, nwarps, 1);
    int max_blocks_per_sm = 1; // Max. number of active blocks limited by occupancy.
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, fattn_kernel, block_dim.x * block_dim.y * block_dim.z, nbytes_shared));
    GGML_ASSERT(max_blocks_per_sm > 0);
    int parallel_blocks = max_blocks_per_sm;

    const int64_t n_kv = use_sparse ? n_kv_max : n_kv_cols;
    int64_t n_kv_split = paged ? n_kv_paged : n_kv;
    if (n_visible_max > 0) {
        // the chunks a tile can see: the window of each row plus the rows of the tile, at the 256-cell granularity of
        //     the ranges; only the split is sized by it, the kernels walk the whole range whatever the split
        const int64_t span = GGML_PAD(int64_t(n_visible_max) + ncols1, FATTN_KQ_STRIDE) + FATTN_KQ_STRIDE;
        n_kv_split = std::min<int64_t>(n_kv, span);
    }
    const int ntiles_KV = (n_kv_split + nbatch_fa - 1) / nbatch_fa; // Max. number of parallel blocks limited by KV cache length.

    dim3 blocks_num;
    if (stream_k) {
        // Stream-K splits the work before the mask scan is applied, so skipped KV tiles make the blocks uneven.
        const bool prefer_whole_tiles = GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10 && async_kv_preload && scan_mask;

        // Volta: under a causal mask the last Q tiles see the most KV, use whole tiles (run last to first) while n_kv <= ratio*n_q.
        //     A sliding-window mask with ranges has the same work per tile. GGML_CUDA_FATTN_CAUSAL_RATIO=0 turns it off.
        static const int64_t causal_ratio = [] {
            const char * env = getenv("GGML_CUDA_FATTN_CAUSAL_RATIO");
            return env != nullptr ? (int64_t) atoll(env) : (int64_t) 4;
        }();
        const bool causal_tiles = volta_mma_available(cc) && causal_ratio > 0 && !use_sparse &&
            (scan_mask || (use_ranges && ggml_get_op_params_i32(KQV, 5) == 0)) && K->ne[1] <= causal_ratio*Q->ne[1];

        auto should_use_stream_k = [prefer_whole_tiles, causal_tiles](const int cc, const int ntiles_dst, const int max_blocks, const int DKQ) {
            const int tiles_nwaves             = (ntiles_dst + max_blocks - 1) / max_blocks;
            const int tiles_efficiency_percent = 100 * ntiles_dst / (max_blocks*tiles_nwaves);

            if (prefer_whole_tiles && tiles_efficiency_percent >= 75) {
                return false;
            }
            if (causal_tiles && tiles_nwaves >= 2) {
                return false;
            }
            if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                return true;
            }
            if (amd_wmma_available(cc) && DKQ == 64) {
                return true; // TODO better configuration
            }
            // Volta: with few waves the idle SMs of the last one cost more than stream-k, even above 75%.
            //     With many waves stream-k is slower: the blocks no longer read K/V in step, so L2 hits drop.
            if (volta_mma_available(cc) && tiles_nwaves <= 4 && tiles_efficiency_percent < 90) {
                return true;
            }
            return tiles_efficiency_percent < 75;
        };

        const int  max_blocks   = max_blocks_per_sm*nsm;
        const bool use_stream_k = should_use_stream_k(cc, ntiles_dst, max_blocks, Q->ne[0]);

        blocks_num.x = ntiles_dst;
        blocks_num.y = 1;
        blocks_num.z = 1;

        if(use_stream_k) {
            const int nblocks_stream_k_raw = std::min(max_blocks, ntiles_KV*ntiles_dst);
            // Round down to a multiple of ntiles_dst so that each output tile gets the same number of blocks (avoids fixup).
            // Only do this if the occupancy loss from rounding is acceptable.
            const int nblocks_stream_k_rounded = (nblocks_stream_k_raw / ntiles_dst) * ntiles_dst;
            const int max_efficiency_loss_percent = 5;
            const int efficiency_loss_percent = nblocks_stream_k_rounded > 0
                ? 100 * (nblocks_stream_k_raw - nblocks_stream_k_rounded) / nblocks_stream_k_raw
                : 100;
            const int nblocks_stream_k = efficiency_loss_percent <= max_efficiency_loss_percent
                ? nblocks_stream_k_rounded
                : nblocks_stream_k_raw;

            blocks_num.x = nblocks_stream_k;
        }

        if (ntiles_dst % blocks_num.x != 0) { // Fixup is only needed if the SMs work on fractional tiles.
            dst_tmp_meta.alloc((size_t(blocks_num.x) * ncols * (2 + DV/2)));
        }
    } else {
        // parallel_blocks must not be larger than what the tensor size allows:
        parallel_blocks = std::min(parallel_blocks, ntiles_KV);

        // If ntiles_total % blocks_per_wave != 0 then some efficiency is lost due to tail effects.
        // Test whether parallel_blocks can be set to a higher value for better efficiency.
        const int blocks_per_wave = nsm * max_blocks_per_sm;
        int nwaves_best = 0;
        int efficiency_percent_best = 0;
        for (int parallel_blocks_test = parallel_blocks; parallel_blocks_test <= ntiles_KV; ++parallel_blocks_test) {
            const int nblocks_total = ntiles_dst * parallel_blocks_test;
            const int nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
            const int efficiency_percent = 100 * nblocks_total / (nwaves*blocks_per_wave);

            // Stop trying configurations with more waves if we already have good efficiency to avoid excessive overhead.
            if (efficiency_percent_best >= 95 && nwaves > nwaves_best) {
                break;
            }

            if (efficiency_percent > efficiency_percent_best) {
                nwaves_best = nwaves;
                efficiency_percent_best = efficiency_percent;
                parallel_blocks = parallel_blocks_test;
            }
        }

        if (lse) {
            GGML_ASSERT(ntiles_KV >= 2);
            parallel_blocks = std::max(parallel_blocks, 2);
        }

        blocks_num.x = ntiles_x;
        blocks_num.y = parallel_blocks;
        blocks_num.z = ntiles_z_gqa*K->ne[2]*Q->ne[3];

        if (parallel_blocks > 1) {
            dst_tmp.alloc(parallel_blocks*ggml_nelements(KQV));
            dst_tmp_meta.alloc(parallel_blocks*ggml_nrows(KQV));
        }
    }

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (const float *) KQV->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) KQV->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = Q->ne[2];
    const uint32_t n_head_log2 = 1u << uint32_t(floorf(log2f(float(n_head))));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    // TODO other tensor dimensions after removal of WMMA kernel:
    const uint3 ne01 = init_fastdiv_values(Q->ne[1]);

    GGML_ASSERT(block_dim.x % warp_size == 0);

    fattn_rel_pos rel_pos = {nullptr, nullptr, nullptr, nullptr, 0, 0, 0, mask_pos ? 1 : 0};
    ggml_cuda_pool_alloc<int2> rel_near(pool);
    if (ggml_flash_attn_ext_has_rel_pos(dst)) {
        const ggml_tensor * rel_table = dst->src[8];
        const ggml_tensor * rel_p     = dst->src[9];
        GGML_ASSERT(!kv_rows && !use_sparse && !chunk_list);
        rel_pos.table  = (const float *) rel_table->data;
        rel_pos.kv_pos = (const int32_t *) rel_p->data;
        rel_pos.q_pos  = rel_pos.kv_pos + K->ne[1]*Q->ne[3];
        rel_pos.n_row  = rel_table->ne[0];
        rel_pos.n_q    = rel_table->ne[1];
        rel_pos.n_kv   = K->ne[1];
        rel_near.alloc(Q->ne[3]);
        fattn_rel_pos_near_range<<<Q->ne[3], 128, 0, main_stream>>>(rel_pos.kv_pos, rel_pos.q_pos, rel_near.get(),
            rel_pos.n_kv, Q->ne[1], rel_pos.n_row - 1);
        CUDA_CHECK(cudaGetLastError());
        rel_pos.near = rel_near.get();
    }

    ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num, block_dim, nbytes_shared, main_stream);
    ggml_cuda_kernel_launch(fattn_kernel, launch_params,
        (const char *) Q->data,
        K_data,
        V_data,
        mask ? ((const char *) mask->data) : nullptr,
        sinks ? ((const char *) sinks->data) : nullptr,
        chunk_list ? (const int *) chunk_list->data : (KV_range ? KV_range : KV_max.ptr),
        kv_rows ? (const int *) kv_rows->data : nullptr,
        KV_ranges_dev,
        !stream_k && parallel_blocks > 1 ? dst_tmp.ptr : (float *) KQV->data, dst_tmp_meta.ptr,
        scale, max_bias, m0, m1, n_head_log2, logit_softcap,
        Q->ne[0], ne01,     Q->ne[2], Q->ne[3], Q->nb[1], Q->nb[2], Q->nb[3],
        // paged: ne11 is only the row length of the chunk lists (ncols1 == 1, the mask row is found with nb31)
        K->ne[0], chunk_list ? (int64_t) (chunk_list->ne[0] - 1)*FATTN_PAGED_CHUNK : n_kv, K->ne[2], K->ne[3], nb11, nb12, nb13,
        nb21, nb22, nb23,
        mask ? mask->ne[1] : 0, mask ? mask->ne[2] : 0, mask ? mask->ne[3] : 0,
        mask ? mask->nb[1] : 0, mask ? mask->nb[2] : 0, mask ? mask->nb[3] : 0,
        rel_pos
    );
    CUDA_CHECK(cudaGetLastError());

    if (stream_k) {
        if ((int)blocks_num.x % ntiles_dst == 0 && (int)blocks_num.x > ntiles_dst) {
            // Optimized fixup: nblocks_stream_k is a multiple of ntiles_dst, launch one block per tile.
            const int nblocks_sk  = (int)blocks_num.x;
            const int bpt         = nblocks_sk / ntiles_dst;

            const uint3 fd0 = init_fastdiv_values(ntiles_x * ntiles_z_gqa * K->ne[2]);
            const uint3 fd1 = init_fastdiv_values(ntiles_x * ntiles_z_gqa);
            const uint3 fd2 = init_fastdiv_values(ntiles_x);

            const dim3 block_dim_combine(DV, 1, 1);
            const dim3 blocks_num_combine = {(unsigned)ntiles_dst, ncols1, ncols2};
            const size_t nbytes_shared_combine = 2*bpt*sizeof(float2); // meta and scales of the partials

            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream);
            ggml_cuda_kernel_launch(flash_attn_stream_k_fixup_uniform<DV, ncols1, ncols2>, launch_params,
                (float *) KQV->data, dst_tmp_meta.ptr,
                 Q->ne[1], Q->ne[2], K->ne[2], nblocks_sk,
                 gqa_ratio, bpt, fd0, fd1, fd2);
        } else if (ntiles_dst % blocks_num.x != 0) {
            // General fixup for the cases where nblocks_stream_k < ntiles_dst.
            const int total_work = ntiles_KV * ntiles_dst;

            const uint3 fd_k_j_z_ne12 = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa * K->ne[2]);
            const uint3 fd_k_j_z      = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa);
            const uint3 fd_k_j        = init_fastdiv_values(ntiles_KV * ntiles_x);
            const uint3 fd_k          = init_fastdiv_values(ntiles_KV);

            const dim3 block_dim_combine(DV, 1, 1);
            const dim3 blocks_num_combine = {blocks_num.x, ncols1, ncols2};

            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, 0, main_stream);
            ggml_cuda_kernel_launch(flash_attn_stream_k_fixup_general<DV, ncols1, ncols2>, launch_params,
                (float *) KQV->data, dst_tmp_meta.ptr,
                 Q->ne[1], Q->ne[2], gqa_ratio, total_work,
                 fd_k_j_z_ne12, fd_k_j_z, fd_k_j, fd_k);
        }
    } else if (parallel_blocks > 1) {
        constexpr int DS = DV % 64 == 0 ? 64 : DV; // columns per block, see flash_attn_combine_results
        const dim3 block_dim_combine(DS, 1, 1);
        const dim3 blocks_num_combine(Q->ne[1], Q->ne[2], Q->ne[3]*(DV/DS));
        const size_t nbytes_shared_combine = parallel_blocks*sizeof(float2);

        // the gate after the attention, which the combine applies: it writes the gated output in place of KQV
        ggml_tensor * out     = KQV;
        const float * gate    = nullptr;
        int64_t       gate_s1 = 0;
        if (ctx.fattn_gate.mul != nullptr && Q->ne[3] == 1 && !lse) {
            out     = ctx.fattn_gate.mul;
            gate    = (const float *) ctx.fattn_gate.cont->src[0]->data;
            gate_s1 = ctx.fattn_gate.cont->src[0]->nb[1] / sizeof(float);
            ctx.fattn_gate.done = true;
        }

        // the q8_1 copy of one token's output for the MMVQ matmul that reads it, see ggml_cuda_q8_1_request: whole
        //   blocks of 32 in a head and no padding. The matmul may read it as one row (an O projection) or as rows that
        //   need no padding (MLA's per-head V up-projection reads a row per head): either way the copy is in the order of
        //   the output's elements, as the combine writes it
        block_q8_1 * q8_dst = nullptr;
        if (DV % QK8_1 == 0 && Q->ne[1] == 1 && Q->ne[3] == 1 && ggml_is_contiguous(out) &&
                ggml_nelements(out) % MATRIX_ROW_PADDING == 0 && !lse) {
            int64_t ne_padded = 0;
            q8_dst = (block_q8_1 *) ctx.q8_1_emit_alloc(out, ne_padded, ggml_nelements(out));
            GGML_ASSERT(q8_dst == nullptr || ggml_nelements(out) % ne_padded == 0);
        }

        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream);
        ggml_cuda_kernel_launch(flash_attn_combine_results<DV, DS>, launch_params,
            dst_tmp.ptr, dst_tmp_meta.ptr, (float *) out->data, parallel_blocks, q8_dst, gate, gate_s1, (int) lse);
    }
    CUDA_CHECK(cudaGetLastError());
}
