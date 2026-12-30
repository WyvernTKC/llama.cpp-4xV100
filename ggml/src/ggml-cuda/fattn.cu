#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn-volta-nomask.cuh"
#include "fattn-volta-prefill.cuh"
#include "fattn-volta-verify.cuh"
#include "fattn-volta-verify512.cuh"
#include "fattn-volta-verify128.cuh"
#include "fattn.cuh"
#include "kq-mask.cuh"

template <int ncols1>
__launch_bounds__(FATTN_KQ_STRIDE/2, 1)
static __global__ void flash_attn_mask_to_KV_max(
        const half2 * mask_ptr, int * KV_max_ptr, const int ne30, const int64_t s31, const uint3 ne33, const int64_t s33) {
    const half2 * GGML_CUDA_RESTRICT mask   = mask_ptr;
    int         * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;

    const int ne31     = gridDim.x;
    const int tid      = threadIdx.x;
    const int sequence = blockIdx.y;
    const int jt       = blockIdx.x;

    mask += fastmodulo(sequence, ne33)*s33 + jt*ncols1*s31;

    __shared__ int buf_iw[WARP_SIZE];
    if (tid < WARP_SIZE) {
        buf_iw[tid] = 1;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    int KV_max_sj = (ne30 - 1) * FATTN_KQ_STRIDE;
    for (; KV_max_sj >= 0; KV_max_sj -= FATTN_KQ_STRIDE) {
        int all_inf = 1;

#pragma unroll
        for (int j = 0; j < ncols1; ++j) {
            const float2 tmp = __half22float2(mask[j*s31 + KV_max_sj/2 + tid]);
            all_inf = all_inf && int(isinf(tmp.x)) && int(isinf(tmp.y));
        }

        all_inf = warp_reduce_all(all_inf);
        if (tid % WARP_SIZE == 0) {
            buf_iw[tid / WARP_SIZE] = all_inf;
        }
        __syncthreads();
        all_inf = buf_iw[tid % WARP_SIZE];
        __syncthreads();
        all_inf = warp_reduce_all(all_inf);

        if (!all_inf) {
            break;
        }
    }

    // If the break in the loop was not triggered, KV_max_sj is now -FATTN_KQ_STRIDE.
    // If the break was triggered it's the lower edge of the tile with the first non-masked values.
    // In either case, walk back the decrementation by FATTN_KQ_STRIDE.
    KV_max_sj += FATTN_KQ_STRIDE;

    if (threadIdx.x != 0) {
        return;
    }

    KV_max[sequence*ne31 + jt] = KV_max_sj;
}

template <int ncols1>
void launch_fattn_mask_to_KV_max(const ggml_cuda_kernel_launch_params & params, const half2 * mask, int * KV_max, int iter_k, int64_t s31, uint3 ne33, int64_t s33) {
    ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1>, params, mask, KV_max, iter_k, s31, ne33, s33);
}

// the KV_max of flash_attn_mask_to_KV_max from the position pack of ggml_flash_attn_ext_set_mask_pos (fattn_mask_pos_pack):
//   the end of the last block of FATTN_KQ_STRIDE cells with a cell that one of the ncols1 rows of the tile sees, 0 if none
template <int ncols1>
__launch_bounds__(FATTN_KQ_STRIDE/2, 1)
static __global__ void flash_attn_mask_pos_to_KV_max(
        const int32_t * pack_ptr, int * KV_max_ptr, const int iter_k, const uint3 ne33, const int64_t s33) {
    int * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;

    const int ne31     = gridDim.x;
    const int tid      = threadIdx.x;
    const int sequence = blockIdx.y;
    const int jt       = blockIdx.x;
    const int n_kv     = iter_k*FATTN_KQ_STRIDE;

    const int32_t * GGML_CUDA_RESTRICT kv  = pack_ptr + fastmodulo(sequence, ne33)*s33;
    const int2    * GGML_CUDA_RESTRICT win = (const int2 *) (kv + n_kv) + jt*ncols1;

    __shared__ int2 w[ncols1];
    __shared__ int buf_iw[WARP_SIZE];
    if (tid < WARP_SIZE) {
        buf_iw[tid] = 1;
    }
    ggml_cuda_pdl_sync();
    for (int j = tid; j < ncols1; j += blockDim.x) {
        w[j] = win[j];
    }
    __syncthreads();

    // the union of the windows of the rows: a cell outside of it is seen by none of them
    int lo =  0x7FFFFFFF;
    int hi = -0x7FFFFFFF;
#pragma unroll
    for (int j = 0; j < ncols1; ++j) {
        lo = min(lo, w[j].x);
        hi = max(hi, w[j].y);
    }

    int KV_max_sj = (iter_k - 1) * FATTN_KQ_STRIDE;
    for (; KV_max_sj >= 0; KV_max_sj -= FATTN_KQ_STRIDE) {
        const int2 c = *(const int2 *) (kv + KV_max_sj + 2*tid);
        int seen = 0;
        if ((c.x >= lo && c.x <= hi) || (c.y >= lo && c.y <= hi)) {
#pragma unroll
            for (int j = 0; j < ncols1; ++j) {
                seen = seen || (c.x >= w[j].x && c.x <= w[j].y) || (c.y >= w[j].x && c.y <= w[j].y);
            }
        }
        int all_inf = !seen;

        all_inf = warp_reduce_all(all_inf);
        if (tid % WARP_SIZE == 0) {
            buf_iw[tid / WARP_SIZE] = all_inf;
        }
        __syncthreads();
        all_inf = buf_iw[tid % WARP_SIZE];
        __syncthreads();
        all_inf = warp_reduce_all(all_inf);

        if (!all_inf) {
            break;
        }
    }

    KV_max_sj += FATTN_KQ_STRIDE;

    if (threadIdx.x != 0) {
        return;
    }

    KV_max[sequence*ne31 + jt] = KV_max_sj;
}

template <int ncols1>
void launch_fattn_mask_pos_to_KV_max(const ggml_cuda_kernel_launch_params & params, const int32_t * pack, int * KV_max, int iter_k, uint3 ne33, int64_t s33) {
    ggml_cuda_kernel_launch(flash_attn_mask_pos_to_KV_max<ncols1>, params, pack, KV_max, iter_k, ne33, s33);
}

#define DECL_FATTN_MASK(ncols1) \
    template void launch_fattn_mask_to_KV_max<ncols1>(const ggml_cuda_kernel_launch_params &, const half2 *, int *, int, int64_t, uint3, int64_t); \
    template void launch_fattn_mask_pos_to_KV_max<ncols1>(const ggml_cuda_kernel_launch_params &, const int32_t *, int *, int, uint3, int64_t)

DECL_FATTN_MASK(1);
DECL_FATTN_MASK(2);
DECL_FATTN_MASK(4);
DECL_FATTN_MASK(8);
DECL_FATTN_MASK(16);
DECL_FATTN_MASK(32);
DECL_FATTN_MASK(64);

#undef DECL_FATTN_MASK

#if !defined(GGML_USE_MUSA)

// one list per group of ncols1 queries: a column is selected if any query of the group can see it
template <int ncols1, bool oob>
__launch_bounds__(256, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int values_per_lane = 8;
    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_offsets[256/warp_size];
    __shared__ int row_count;
    __shared__ int chunk_count;

    if (tid == 0) {
        row_count = 0;
    }
    __syncthreads();

    for (int i0 = 0; i0 < ne30; i0 += blockDim.x*values_per_lane) {
        ggml_cuda_thread_mask_t selected_warp[values_per_lane];
        int warp_count = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            bool selected = false;
            if (i < ne30) {
#pragma unroll
                for (int q = 0; q < ncols1; ++q) {
                    selected |= (!oob || q < q1 - q0) && isfinite(__half2float(mask[q*s31 + i]));
                }
            }
            selected_warp[item] = ggml_cuda_ballot((int) selected);
            warp_count += ggml_cuda_popc(selected_warp[item]);
        }

        if (lane == 0) {
            warp_offsets[warp] = warp_count;
        }
        __syncthreads();

        if (tid == 0) {
            int offset = 0;
#pragma unroll
            for (int iw = 0; iw < 256/warp_size; ++iw) {
                const int count = warp_offsets[iw];
                warp_offsets[iw] = offset;
                offset += count;
            }
            chunk_count = offset;
        }
        __syncthreads();

        const ggml_cuda_thread_mask_t lane_mask = lane == 0 ? 0 : ((ggml_cuda_thread_mask_t)1 << lane) - 1;
        int warp_item_offset = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            const int dst = row_count + warp_offsets[warp] + warp_item_offset + ggml_cuda_popc(selected_warp[item] & lane_mask);
            if ((selected_warp[item] & ((ggml_cuda_thread_mask_t)1 << lane)) && dst < n_kv_max) {
                indices[dst] = i;
            }
            warp_item_offset += ggml_cuda_popc(selected_warp[item]);
        }
        __syncthreads();

        if (tid == 0) {
            row_count += chunk_count;
        }
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}
#endif // !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, n_queries, ncols1, n_kv_max, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    const dim3 block_dim(256, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, stream);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    // ncols1 == 4 and 2 are the Volta union tiles of 8 and 16 heads
    GGML_ASSERT(ncols1 == 1 || ncols1 == 2 || ncols1 == 4 || ncols1 == 8);
    const bool oob = n_queries % ncols1 != 0;
    const auto kernel = ncols1 == 1 ? flash_attn_mask_to_sparse_indices<1, false> :
                        ncols1 == 2 ? (oob ? flash_attn_mask_to_sparse_indices<2, true> : flash_attn_mask_to_sparse_indices<2, false>) :
                        ncols1 == 4 ? (oob ? flash_attn_mask_to_sparse_indices<4, true> : flash_attn_mask_to_sparse_indices<4, false>) :
                                      (oob ? flash_attn_mask_to_sparse_indices<8, true> : flash_attn_mask_to_sparse_indices<8, false>);
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts, int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
#endif // !defined(GGML_USE_MUSA)
}

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // opt-out for A/B and debugging: forces the dense tile under the -inf mask
    static const bool no_sparse = getenv("GGML_CUDA_FATTN_NO_SPARSE") != nullptr;
    if (no_sparse) {
        return false;
    }

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (amd_mfma_available(cc) && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 1, 16)) {
        return false;
    }

    // the multi-query 576/512 tiles are the Volta union tiles, the other archs gather for one query
    if (Q->ne[0] == 576 && ncols1 > 1 && !volta_mma_available(cc)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const int64_t n_gather = (ncols1 == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1) * (int64_t) n_kv_max;

    // Volta's multi-query tile also pays for the gather and is narrower than the dense tile, so it needs more
    //   headroom: measured on DS4-FV (4x V100) the 4-wide tile costs ~45% of the dense pass at 16k keys, which
    //   puts its crossover near 3x its worst-case union rather than 2x. At head size 128 the 4-wide tile is cheaper:
    //   16 q heads on 1 kv head, 256 queries and n_kv_max 2048 (MiniMax-M3) cross over near 10k keys, 1.25x the union.
    //   At 576/512 the dense kernel spills (255 registers, ~600 B of stack per thread) and the 2-query tile costs the same
    //   per gathered key, so sparse wins as soon as the worst-case union is below the cache: 16 q heads on 1 kv head,
    //   1024 queries, n_kv_max 2048 (Mistral-Large-4), q8_0 K, random picks: 10.3 vs 10.5 ms at 4k keys, 14.0 vs 83.1 at
    //   32k; with the indexer's overlap between consecutive queries (union of 2 ~1.27x one query's picks) 9.4 ms at 32k
    const int64_t break_even = GGML_CUDA_CC_IS_NVIDIA(cc) ?
        (volta_mma_available(cc) && ncols1 > 1 && Q->ne[0] == 576 ? 1 :
         volta_mma_available(cc) && ncols1 > 1 && Q->ne[0] >  128 ? 3 : 2) * n_gather : 2LL*n_kv_max;

    return ((GGML_CUDA_CC_IS_NVIDIA(cc) && (turing_mma_available(cc) || volta_mma_available(cc))) || amd_mfma_available(cc)) && dst->src[5] == nullptr &&
        mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        K->ne[1] >= std::max<int64_t>(4096, break_even);
#endif // !defined(GGML_USE_MUSA)
}

// Volta has no device code below 32 columns, so its sparse tile is 32 columns wide: 4 queries of 8 heads each, and
//   2 queries of 16 heads for the 576/512 MLA shape (switch_ncols1() takes 32/ncols2)
static constexpr int GGML_CUDA_VOLTA_SPARSE_NCOLS1 = 4;
static constexpr int GGML_CUDA_VOLTA_SPARSE_NCOLS2 = 8;

// only the shapes that reach that tile in switch_ncols2() / switch_ncols1() can use it
static bool ggml_cuda_fattn_volta_sparse_tile_ok(const ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    return Q->ne[0] == 512 && V->ne[0] == 512 && K->ne[2] > 0 &&
        Q->ne[2] % (GGML_CUDA_VOLTA_SPARSE_NCOLS2*K->ne[2]) == 0;
}

template <int DKQ, int DV, int ncols2>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

#if !defined(GGML_USE_MUSA)
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        constexpr bool has_wide_sparse = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2);
        if (!volta_mma_available(cc) && !(has_wide_sparse && Q->ne[1] > 32/ncols2) &&
                ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2>(ctx, dst);
            return;
        }
    }
    // Volta has no device code below 32 columns: its sparse tile is 32/ncols2 queries wide with a union index row
    if constexpr (ncols2 <= 32 && ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 32/ncols2, ncols2)) {
        if (volta_mma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 32/ncols2, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2>(ctx, dst);
            return;
        }
    }
#endif // !defined(GGML_USE_MUSA)

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2>(ctx, dst);
            return;
        }
    }

    // Volta has no device code for fewer than 32 columns in total, see the VOLTA_MMA_AVAILABLE guard in
    //   flash_attn_ext_f16 - it has to skip this tier and use the next one up instead. This is reachable
    //   whenever few query columns meet a small gqa ratio, e.g. token generation with MLA split by head.
    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] <= 16/ncols2 && !volta_mma_available(cc)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2>(ctx, dst);
}

template <int DKQ, int DV>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = dst->src[5] ? dst->src[5]->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head
    // as is the relative-position bias of each head (ggml_flash_attn_ext_set_rel_pos)
    bool use_gqa_opt = mask && mask->ne[2] == 1 && !ggml_flash_attn_ext_has_rel_pos(dst) && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    // On Volta the GQA optimizations aren't as impactful vs. minimizing wasted compute:
    if (cc == GGML_CUDA_CC_VOLTA) {
        // a GQA ratio of 5-7 at a few tokens is padded to 8 heads, see ggml_cuda_get_best_fattn_kernel, and so is a
        //   sparse batch of any size: the sparse tile reads only the union of its 4 queries' keys (Qwen QSA prefill)
        bool pad_gqa = Q->ne[1] <= 8;
        if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, GGML_CUDA_VOLTA_SPARSE_NCOLS1, 8)) {
            pad_gqa = pad_gqa || ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, GGML_CUDA_VOLTA_SPARSE_NCOLS1, 8);
        }
        if (use_gqa_opt && (gqa_ratio % 8 == 0 || (gqa_ratio > 4 && gqa_ratio < 8 && pad_gqa))) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
            return;
        }

        if constexpr (DKQ <= 256) {
            if (use_gqa_opt && gqa_ratio % 2 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
                return;
            }

            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1>(ctx, dst);
            return;
        } else {
            GGML_ABORT("fatal error");
        }
    }

    // On RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask.
    if (amd_wmma_available(cc)) {
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 2 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
            return;
        }
    }

    if (use_gqa_opt && gqa_ratio > 4) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
        return;
    }

    if (use_gqa_opt && gqa_ratio > 2) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
        return;
    }

    if (use_gqa_opt && gqa_ratio > 1) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
        return;
    }

    if constexpr (DKQ <= 256) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1>(ctx, dst);
    } else {
        GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 40:
            GGML_ASSERT(V->ne[0] == 40);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 40,  40>(ctx, dst);
            break;
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64>(ctx, dst);
            break;
        case 72:
            GGML_ASSERT(V->ne[0] == 72);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 72,  72>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128>(ctx, dst);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16>(ctx, dst);
            } else if (gqa_ratio % 8 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8>(ctx, dst);
            } else {
                // one Q head per K/V head: MLA's prompt attention in the decompressed form (build_attn_mla_mha)
                GGML_ASSERT(gqa_ratio == 1);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  1>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32>(ctx, dst);
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
            } else if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_GB10) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                          \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q4_0, F16)
    FATTN_VEC_CASES_ALL_D(Q4_1, F16)
    FATTN_VEC_CASES_ALL_D(Q5_0, F16)
    FATTN_VEC_CASES_ALL_D(Q5_1, F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, F16)
    FATTN_VEC_CASES_ALL_D(BF16, F16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)

    FATTN_VEC_CASES_ALL_D(F16,  BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0, BF16)
    FATTN_VEC_CASES_ALL_D(BF16, BF16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)

    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)

    return nullptr;
}

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_VOLTA_NOMASK = 300,
    BEST_FATTN_KERNEL_VOLTA_PREFILL = 350,
    BEST_FATTN_KERNEL_VOLTA_VERIFY = 375,
    BEST_FATTN_KERNEL_VOLTA_VERIFY512 = 376,
    BEST_FATTN_KERNEL_VOLTA_VERIFY128 = 377,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// K/V types for which there is a vector kernel template instance, other kernels convert these to f16:
static bool ggml_cuda_fattn_kv_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

// ggml_flash_attn_ext_set_mask_pos: the op with the F16 mask [n_kv, n_tps, 1, n_stream] of ggml_kq_mask that the positions
//   stand for, as the kernels see it. The mask has no data and the strides of the position pack (fattn_mask_pos_pack): row
//   1 is where the windows of the queries start, the streams are padded to 16 bytes.
struct ggml_cuda_fattn_mask_pos_op {
    ggml_tensor mask;
    ggml_tensor op;

    explicit ggml_cuda_fattn_mask_pos_op(const ggml_tensor * dst) {
        const ggml_tensor * kv_pos = dst->src[8];
        const ggml_tensor * q_pos  = dst->src[9];
        const int64_t stride = fattn_mask_pos_stride(kv_pos->ne[0], q_pos->ne[0]);

        memset(&mask, 0, sizeof(mask));
        mask.type  = GGML_TYPE_F16;
        mask.ne[0] = kv_pos->ne[0];
        mask.ne[1] = q_pos->ne[0];
        mask.ne[2] = 1;
        mask.ne[3] = kv_pos->ne[3];
        mask.nb[0] = sizeof(half);
        mask.nb[1] = mask.ne[0]*sizeof(half);
        mask.nb[2] = stride*sizeof(int32_t);
        mask.nb[3] = stride*sizeof(int32_t);

        op = *dst;
        op.src[3] = &mask;
        op.src[8] = nullptr;
        op.src[9] = nullptr;
        op.op_params[9]  = 0;
        op.op_params[10] = 0;
        op.op_params[11] = 0;
    }

    // op.src[3] points into the object
    ggml_cuda_fattn_mask_pos_op(const ggml_cuda_fattn_mask_pos_op &) = delete;
    ggml_cuda_fattn_mask_pos_op & operator=(const ggml_cuda_fattn_mask_pos_op &) = delete;
};

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    // the positions of ggml_flash_attn_ext_set_mask_pos choose as the mask they stand for, which the other kernels get in a
    //   buffer made by the kq_mask kernel (at most 65535 rows and streams)
    if (ggml_flash_attn_ext_has_mask_pos(dst)) {
        if (dst->src[9]->ne[0] > 65535 || dst->src[9]->ne[3] > 65535) {
            return BEST_FATTN_KERNEL_NONE;
        }
        const ggml_cuda_fattn_mask_pos_op v(dst);
        return ggml_cuda_get_best_fattn_kernel(device, &v.op);
    }

    // no kernel here adds a bias (ggml_flash_attn_ext_set_bias), src[6] and src[7] are read as KV ranges and chunk list
    if (ggml_flash_attn_ext_has_bias(dst)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];
    // src[5] is kv_rows only, the KV ranges hint (ggml_flash_attn_ext_set_kv_ranges) is src[6]
    GGML_ASSERT(!kv_rows || (mask && kv_rows->ne[0] == mask->ne[0]));

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    // the relative-position bias of ggml_flash_attn_ext_set_rel_pos is per head, as is the mask it replaces
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && mask->ne[2] == 1 && !ggml_flash_attn_ext_has_rel_pos(dst) && max_bias == 0.0f &&
        n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
            if (V->ne[0] != 128) {
                return BEST_FATTN_KERNEL_NONE;
            }
            // one Q head per K/V head (MLA decompressed, build_attn_mla_mha): the MMA kernel at 32 or more columns only
            if (gqa_ratio == 1) {
                const bool mma = (turing_mma_available(cc) || volta_mma_available(cc)) && Q->ne[1] >= 32 && mask &&
                    mask->ne[2] == 1 && max_bias == 0.0f && !kv_rows && KQV->src[7] == nullptr;
                return mma ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // the tile kernel for DKQ=576 only has the variants for a GQA ratio divisible by 4
    const best_fattn_kernel tile_kernel = Q->ne[0] == 576 && gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;

    // a log-sum-exp row (ggml_flash_attn_ext_set_lse) comes out of the parallel-block combine of the tile kernel
    if (ggml_get_op_params_i32(dst, 7) != 0) {
        return gqa_opt_applies && !kv_rows && KQV->src[7] == nullptr ? tile_kernel : BEST_FATTN_KERNEL_NONE;
    }

    // a chunk list (page-sparse decode) is read only by the paged vector kernel: a few queries, which share the list of
    //   their head, no softcap, n_kv_max set
    if (KQV->src[7]) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
        return BEST_FATTN_KERNEL_NONE;
#else
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        const bool paged_ok = mask && Q->ne[1] <= FATTN_PAGED_MAX_Q && Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 &&
            K->ne[1] % FATTN_KQ_STRIDE == 0 && mask->ne[0] == K->ne[1] && logit_softcap == 0.0f && !kv_rows &&
            ggml_get_op_params_i32(KQV, 4) > 0 && ggml_get_op_params_i32(KQV, 6) == FATTN_PAGED_CHUNK;
        return paged_ok ? BEST_FATTN_KERNEL_VEC : BEST_FATTN_KERNEL_NONE;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    }

    // a relative-position bias (ggml_flash_attn_ext_set_rel_pos) chooses as the mask of each head it replaces
    const bool mask_per_head = mask && (mask->ne[2] != 1 || ggml_flash_attn_ext_has_rel_pos(dst));
    if (mask_per_head) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // page-sparse decode: the chunked gather exists only in the vector kernel
        const bool vec_ok = Q->ne[1] == 1 && Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 &&
            K->ne[1] % FATTN_KQ_STRIDE == 0 && Q->ne[2] % mask->ne[2] == 0 && dst->src[5] == nullptr;
        if (vec_ok) {
            return BEST_FATTN_KERNEL_VEC;
        }
    }

    // only the MMA kernel reads K/V through kv_rows
    if (kv_rows) {
        return GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && mask && Q->ne[0] != 40 && Q->ne[0] != 72 ?
            BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    const bool can_use_vector_kernel = Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && K->ne[1] % FATTN_KQ_STRIDE == 0;

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc)) {
        if (can_use_vector_kernel) {
            const bool quantized = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);

            // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4, a quantized K/V needs a row converter
            const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
                (!quantized || (ggml_get_to_fp16_rows_cuda(K->type) && ggml_get_to_fp16_rows_cuda(V->type))) &&
                ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8);
            if (!quantized) {
                if (!sparse_decode && cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                        !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else if (!sparse_decode) {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const int ncols2_max = Q->ne[0] == 320 ? 32 : ((Q->ne[0] == 576 || Q->ne[0] == 192) ? 16 : 8);
    int gqa_ratio_eff = 1;
    while (max_bias == 0.0f && !mask_per_head && gqa_ratio % (2*gqa_ratio_eff) == 0 && gqa_ratio_eff < ncols2_max) {
        gqa_ratio_eff *= 2;
    }

    if (volta_mma_available(cc)) {
        if (ggml_cuda_fattn_volta_verify_applies(cc, dst)) {
            return BEST_FATTN_KERNEL_VOLTA_VERIFY;
        }
        if (ggml_cuda_fattn_volta_verify512_applies(cc, dst)) {
            return BEST_FATTN_KERNEL_VOLTA_VERIFY512;
        }
        if (ggml_cuda_fattn_volta_verify128_applies(cc, dst)) {
            return BEST_FATTN_KERNEL_VOLTA_VERIFY128;
        }
        if (ggml_cuda_fattn_volta_nomask_applies(cc, ggml_cuda_info().devices[device].nsm, dst)) {
            return BEST_FATTN_KERNEL_VOLTA_NOMASK;
        }
        if (ggml_cuda_fattn_volta_prefill_applies(cc, ggml_cuda_info().devices[device].nsm, dst)) {
            return BEST_FATTN_KERNEL_VOLTA_PREFILL;
        }
        // A sparse launch gathers ncols1_eff*n_kv_max keys where the tile kernel reads the whole cache, so
        //   it wins for a single token too - without this DeepSeek-V4 token generation stays dense at every
        //   depth. A tile narrower than its own width still pays for the index rows, so the break-even
        //   scales with the effective width: measured on a V100 at 16 heads on 1 kv head and n_kv_max 640,
        //   sparse is 1.03x of the tile kernel at 8k keys and 2.18x at 33k for one query, but only 0.86x at
        //   8k and 1.06x at 12k for two.
        const int64_t ncols1_eff = std::min<int64_t>(GGML_CUDA_VOLTA_SPARSE_NCOLS1, Q->ne[1]);
        const int64_t sparse_break_even = 10*ncols1_eff*ggml_get_op_params_i32(dst, 4);
        if (gqa_opt_applies && ggml_cuda_fattn_volta_sparse_tile_ok(dst) && K->ne[1] >= sparse_break_even &&
                ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, GGML_CUDA_VOLTA_SPARSE_NCOLS1, GGML_CUDA_VOLTA_SPARSE_NCOLS2)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        // A GQA ratio of 5-7 is padded to 8 Q heads per block, so each K/V head is read once instead of by the vec
        //     kernel per Q head or by 3 blocks of 2 heads. The MMA kernel has a higher fixed cost and wins only at depth.
        //     V100, 6 Q heads on 1 K/V head, head size 256: 1 token 1.3x at 1k keys to 2.0x at 131k (tile vs vec),
        //     6 tokens 1.8x at 32k and 2.7x at 131k (MMA vs tile with 2 heads).
        if (gqa_opt_applies && gqa_ratio > 4 && gqa_ratio < 8 && (Q->ne[0] == 128 || Q->ne[0] == 256)) {
            if (Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_TILE;
            }
            if (Q->ne[1] <= 8 && K->ne[1] >= (Q->ne[1] == 2 ? 32768 : 16384)) {
                return BEST_FATTN_KERNEL_MMA_F16;
            }
        }
        if (can_use_vector_kernel && Q->ne[1] * gqa_ratio_eff <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * gqa_ratio_eff <= 16) {
            return tile_kernel; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        // on Volta the MMA kernel for head sizes above 256 only has the variants with 4 and 8 Q heads per K/V head,
        //     a sparse batch pads a GQA ratio of 5-7 to 8, see ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2
        if (Q->ne[0] > 256 && gqa_ratio % 4 != 0) {
            const bool pad_sparse = gqa_ratio > 4 && gqa_ratio < 8 &&
                ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], GGML_CUDA_VOLTA_SPARSE_NCOLS1, 8) &&
                ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, GGML_CUDA_VOLTA_SPARSE_NCOLS1, 8);
            if (!pad_sparse) {
                return BEST_FATTN_KERNEL_NONE;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * gqa_ratio_eff > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * gqa_ratio_eff > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * gqa_ratio_eff > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * gqa_ratio_eff > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * gqa_ratio_eff > (Q->ne[0] <= 128 ? 8 : 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Mask-less attention with many queries (e.g. vision encoders) cannot use the GQA tiles above.
    // The WMMA kernel is still much faster than the tile kernel for this case:
    if (amd_wmma_available(cc) && !mask && Q->ne[0] <= 256 && Q->ne[1] >= 128) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return tile_kernel;
}

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);

    bool need_f16_K = false;
    bool need_f16_V = false;

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE: {
            // as launch_fattn_tile_switch_type decides it
            const bool direct = K->type == V->type && GGML_CUDA_CC_IS_NVIDIA(cc) && fast_fp16_available(cc) &&
                ggml_cuda_fattn_tile_kv_type_direct(K->type, K->ne[0], V->ne[0]);
            need_f16_K = !direct;
            need_f16_V = !direct;
        } break;
        case BEST_FATTN_KERNEL_MMA_F16: {
            const bool direct = ggml_cuda_fattn_mma_kv_type_direct(cc, K, V);
            need_f16_K = !direct;
            need_f16_V = !direct;
        } break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_VOLTA_NOMASK:
        case BEST_FATTN_KERNEL_VOLTA_PREFILL:
        case BEST_FATTN_KERNEL_VOLTA_VERIFY:
        case BEST_FATTN_KERNEL_VOLTA_VERIFY512:
        case BEST_FATTN_KERNEL_VOLTA_VERIFY128:
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    return f16_extra.end - (uintptr_t) dst->data;
}

// ggml_flash_attn_ext_set_rel_pos: the MMA kernel adds the bias to the shared mask as it loads it (head size 128, one Q head
//   per tile, ggml_cuda_fattn_mma_may_use_rel), the other kernels get the mask of each head first
static bool ggml_cuda_flash_attn_ext_rel_pos_in_kernel(const ggml_tensor * dst, const best_fattn_kernel kernel) {
    static const bool off = getenv("GGML_CUDA_NO_FATTN_REL_POS") != nullptr;
    return !off && kernel == BEST_FATTN_KERNEL_MMA_F16 && dst->src[0]->ne[0] == 128 && dst->src[2]->ne[0] == 128 &&
        dst->src[3]->type == GGML_TYPE_F16;
}

// the mask of each head, mask[c, i, h, s] = mask[c, i, 0, s] + (b - t) as ggml_rel_pos_mask makes it (F16), the rows past
//   the tokens (padding) as they are
static __global__ void fattn_rel_pos_mask_f16(const half * __restrict__ mask, const float * __restrict__ table,
        const int32_t * __restrict__ kv_pos, const int32_t * __restrict__ q_pos, half * __restrict__ dst,
        const int n_kv, const int n_tps, const int n_rows, const int n_head, const int n_row, const int n_q,
        const int64_t sm1, const int64_t sm3, const int nm3) {
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n_kv) {
        return;
    }
    const int i = blockIdx.y;
    const int h = blockIdx.z % n_head;
    const int s = blockIdx.z / n_head;
    float v = __half2float(mask[c + i*sm1 + (s % nm3)*sm3]);
    if (i < n_tps) {
        const int     t  = i + s*n_tps;
        const float * tr = table + (int64_t(h)*n_q + t)*n_row;
        const int     kp = kv_pos[c + int64_t(s)*n_kv];
        const int     d  = q_pos[t] - kp;
        const float   b  = kp >= 0 && d >= 0 && d < n_row - 1 ? tr[d] : 0.0f;
        v += b - tr[n_row - 1];
    }
    dst[c + int64_t(n_kv)*(i + int64_t(n_rows)*(h + int64_t(n_head)*s))] = __float2half(v);
}

static void ggml_cuda_flash_attn_ext_rel_pos_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * table = dst->src[8];
    const ggml_tensor * pos   = dst->src[9];
    GGML_ASSERT(mask->type == GGML_TYPE_F16 && mask->ne[2] == 1 && mask->nb[0] == sizeof(half));

    const int n_kv   = K->ne[1];
    const int n_tps  = Q->ne[1];
    const int n_rows = mask->ne[1];
    const int n_head = Q->ne[2];
    const int n_s    = Q->ne[3];
    GGML_ASSERT(mask->ne[0] == n_kv && n_rows >= n_tps && n_rows <= 65535 && n_head*n_s <= 65535);

    ggml_cuda_pool_alloc<half> buf(ctx.pool(), (size_t) n_kv*n_rows*n_head*n_s);
    const int32_t * kv_pos = (const int32_t *) pos->data;
    const dim3 block(256, 1, 1);
    const dim3 grid((n_kv + block.x - 1)/block.x, n_rows, n_head*n_s);
    fattn_rel_pos_mask_f16<<<grid, block, 0, ctx.stream()>>>((const half *) mask->data, (const float *) table->data,
        kv_pos, kv_pos + (int64_t) n_kv*n_s, buf.get(), n_kv, n_tps, n_rows, n_head, (int) table->ne[0], (int) table->ne[1],
        (int64_t) (mask->nb[1]/sizeof(half)), (int64_t) (mask->nb[3]/sizeof(half)), (int) mask->ne[3]);
    CUDA_CHECK(cudaGetLastError());

    ggml_tensor mask_h = *mask;
    mask_h.data     = buf.get();
    mask_h.view_src = nullptr;
    mask_h.ne[2]    = n_head;
    mask_h.ne[3]    = n_s;
    mask_h.nb[1]    = (size_t) n_kv*sizeof(half);
    mask_h.nb[2]    = mask_h.nb[1]*n_rows;
    mask_h.nb[3]    = mask_h.nb[2]*n_head;

    ggml_tensor dst_h = *dst;
    dst_h.src[3] = &mask_h;
    dst_h.src[8] = nullptr;
    dst_h.src[9] = nullptr;
    ggml_cuda_flash_attn_ext(ctx, &dst_h);
}

// ggml_flash_attn_ext_set_mask_pos: the MMA kernel (not sparse) and the Volta prefill kernel read the position pack
//   (fattn_mask_pos_pack) in place of the mask, the other kernels get the mask of ggml_kq_mask in a pool buffer.
//   GGML_CUDA_NO_FATTN_MASK_POS=1 gives the mask to all of them.
static void ggml_cuda_flash_attn_ext_mask_pos(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const bool off = getenv("GGML_CUDA_NO_FATTN_MASK_POS") != nullptr;

    const ggml_tensor * kv_pos   = dst->src[8];
    const ggml_tensor * q_pos    = dst->src[9];
    const int           swa_type = ggml_get_op_params_i32(dst, 10);
    const int           n_swa    = ggml_get_op_params_i32(dst, 11);
    GGML_ASSERT(ggml_is_contiguous(kv_pos) && ggml_is_contiguous(q_pos));

    ggml_cuda_fattn_mask_pos_op v(dst);
    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), &v.op);

    const int64_t n_kv  = v.mask.ne[0];
    const int64_t n_tps = v.mask.ne[1];
    const int64_t n_s   = v.mask.ne[3];
    cudaStream_t stream = ctx.stream();

    // op_params[4] n_kv_max: the sparse MMA kernel gathers the mask columns of its index lists
    const bool in_kernel = !off && ggml_get_op_params_i32(dst, 4) == 0 && (kernel == BEST_FATTN_KERNEL_VOLTA_PREFILL ||
        (kernel == BEST_FATTN_KERNEL_MMA_F16 && ggml_cuda_fattn_mma_may_use_mask_pos(dst->src[0]->ne[0], dst->src[2]->ne[0])));
    if (in_kernel) {
        const int64_t stride = fattn_mask_pos_stride(n_kv, n_tps);
        GGML_ASSERT(v.mask.nb[3] == size_t(stride)*sizeof(int32_t));
        ggml_cuda_pool_alloc<int32_t> pack(ctx.pool(), stride*n_s);
        const dim3 grid((stride + 255)/256, n_s, 1);
        fattn_mask_pos_pack<<<grid, 256, 0, stream>>>((const int32_t *) kv_pos->data, (const int32_t *) q_pos->data, pack.get(),
            n_kv, n_tps, stride, swa_type, n_swa);
        CUDA_CHECK(cudaGetLastError());

        v.mask.data = pack.get();
        v.op.src[8] = dst->src[8];
        v.op.src[9] = dst->src[9];
        v.op.op_params[9]  = dst->op_params[9];
        v.op.op_params[10] = dst->op_params[10];
        v.op.op_params[11] = dst->op_params[11];
        if (kernel == BEST_FATTN_KERNEL_VOLTA_PREFILL) {
            ggml_cuda_flash_attn_ext_volta_prefill(ctx, &v.op);
        } else {
            ggml_cuda_flash_attn_ext_mma_f16(ctx, &v.op);
        }
        return;
    }

    ggml_cuda_pool_alloc<half> buf(ctx.pool(), n_kv*n_tps*n_s);
    ggml_cuda_kq_mask_f16((const int32_t *) kv_pos->data, (const int32_t *) q_pos->data, buf.get(), n_kv, n_tps, n_s,
        swa_type, n_swa, stream);
    v.mask.data  = buf.get();
    v.mask.nb[2] = v.mask.nb[1]*n_tps;
    v.mask.nb[3] = v.mask.nb[2];
    ggml_cuda_flash_attn_ext(ctx, &v.op);
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
    if (ggml_flash_attn_ext_has_mask_pos(dst)) {
        ggml_cuda_flash_attn_ext_mask_pos(ctx, dst);
        return;
    }
    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst);
    if (ggml_flash_attn_ext_has_rel_pos(dst) && !ggml_cuda_flash_attn_ext_rel_pos_in_kernel(dst, kernel)) {
        ggml_cuda_flash_attn_ext_rel_pos_mask(ctx, dst);
        return;
    }
    switch (kernel) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VOLTA_NOMASK:
            ggml_cuda_flash_attn_ext_volta_nomask(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VOLTA_PREFILL:
            ggml_cuda_flash_attn_ext_volta_prefill(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VOLTA_VERIFY:
            ggml_cuda_flash_attn_ext_volta_verify(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VOLTA_VERIFY512:
            ggml_cuda_flash_attn_ext_volta_verify512(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VOLTA_VERIFY128:
            ggml_cuda_flash_attn_ext_volta_verify128(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}
