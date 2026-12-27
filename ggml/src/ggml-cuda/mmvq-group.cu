#include "common-context.cuh"
#include "common-launch.cuh"
#include "allreduce-p2p.cuh"
#include "mmvq-group-kernel.cuh"

GGML_CUDA_SPIN_SETTER(mmvq_group)

// One token, several matrices with the same input next to each other in the graph (the latent Q and KV projections and the
//   output gate of an attention layer, the latent down projection of a MoE and its shared expert's gate and up): the blocks
//   of all of them in one launch. Apart, each launch leaves the GPU partly idle at its end, and the small ones never fill
//   it. The warps, the K slices of a thread and the order of the sums are those of mul_mat_vec_q for one column of a long
//   K on Volta (q8_0: its wide dot product), so every row is bitwise the same. An F32 matrix (the router of the MoE) sums
//   as mul_mat_vec_f. Blocks at the end of the grid wait for rows of the launch: they quantize an output for the matmul that
//   reads it next, or apply the SWIGLU of two of the matrices (the shared expert's), whose own outputs are then not written.
//   The last block can select the experts from the logits of the router.
// waits: some outputs also go to slots, for the blocks at the end of the grid. f32: there may be an F32 matrix. n_experts: the
//   last block selects from the rows of an F32 matrix with as many
template <int rows, bool waits, bool f32, int n_experts = 0>
static __global__ void __launch_bounds__(MMVQ_GROUP_NWARPS*WARP_SIZE) mul_mat_vec_q_group(const mmvq_group_args a,
        const block_q8_1 * __restrict__ y, const float * __restrict__ yf, const int blocks_per_row) {
    if constexpr (n_experts > 0) {
        static_assert(waits && f32, "the logits come through slots");
        if (blockIdx.x == gridDim.x - 1) {
            __shared__ mmvq_group_topk_smem<n_experts> sm;
            mmvq_group_topk<n_experts>(a, sm);
            return;
        }
    }
    if constexpr (waits) {
        if (blockIdx.x >= a.wait_block0[0]) {
            if (threadIdx.y == 0) {
                const int w = blockIdx.x >= a.wait_block0[1] ? 1 : 0;
                mmvq_group_wait(a, w, blockIdx.x - a.wait_block0[w], threadIdx.x);
            }
            return;
        }
    }
    int m = 0;
    while (blockIdx.x >= a.end[m]) {
        ++m;
    }
    const int row0 = rows*(blockIdx.x - (m > 0 ? a.end[m - 1] : 0));
    const int stride_row_x = a.stride_row_x[m];

    const auto store = [&](const int i, const float sum) {
        if (!waits || a.dst[m] != nullptr) {
            a.dst[m][row0 + i] = sum;
        }
        if constexpr (waits) {
            if (a.slot0[m] >= 0) {
                mmvq_q8_1_slot_store(a.slots + a.slot0[m] + row0 + i, MMVQ_Q8_1_SLOT_TAG | __float_as_uint(sum));
            }
        }
    };

    __shared__ float tmp_shared[MMVQ_GROUP_NWARPS - 1][rows][WARP_SIZE];
    float tmp[rows] = { 0.0f };
    if constexpr (f32) {
        if (a.type[m] == GGML_TYPE_F32) {
            static_assert(sizeof(tmp_shared) >= rows*2*MMVQ_GROUP_NWARPS*sizeof(float), "the parts of the rows");
            mmvq_group_sum_f32<rows>((const float *) a.x[m] + (int64_t) row0*stride_row_x, yf, blocks_per_row*QK8_1, stride_row_x, tmp,
                (float (*)[2*MMVQ_GROUP_NWARPS]) tmp_shared);
            if (threadIdx.y == 0 && threadIdx.x < rows) {
                store(threadIdx.x, tmp[0]);
            }
            return;
        }
    }
    const int kbx_offset = row0*stride_row_x;
    switch (a.type[m]) {
        case GGML_TYPE_Q8_0: mmvq_group_sum<GGML_TYPE_Q8_0, true, rows>(a.x[m], y, blocks_per_row, kbx_offset, stride_row_x, tmp); break;
        case GGML_TYPE_Q4_1: mmvq_group_sum<GGML_TYPE_Q4_1, true, rows>(a.x[m], y, blocks_per_row, kbx_offset, stride_row_x, tmp); break;
        default:             mmvq_group_sum<GGML_TYPE_Q5_1, true, rows>(a.x[m], y, blocks_per_row, kbx_offset, stride_row_x, tmp); break;
    }

    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            tmp_shared[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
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
            tmp[i] += tmp_shared[l][i][threadIdx.x];
        }
        const float sum = warp_reduce_sum(tmp[i]);
        if (threadIdx.x == i) {
            store(i, sum);
        }
    }
}

// One token: the sum of two products with inputs of their own (the experts of a latent MoE and its shared expert), each summed
//   as mul_mat_vec_q sums it alone in blocks of 4 rows, and added. ar: the sums go to the LL lines of an all-reduce, not to
//   dst; see ggml_cuda_ar_fold_push
#define MMVQ_SUM_ROWS 4

struct mmvq_sum_args {
    const void       * x[2];
    const block_q8_1 * y[2];
    int                blocks_per_row[2];
    int                stride_row_x[2]; // blocks of the type
    int                type[2];
    bool               wide[2];
};

template <bool ar>
static __global__ void __launch_bounds__(MMVQ_GROUP_NWARPS*WARP_SIZE) mul_mat_vec_q_sum2(const mmvq_sum_args a, float * __restrict__ dst,
        const ggml_cuda_ar_fold_args fold) {
    constexpr int rows = MMVQ_SUM_ROWS;
    const int row0 = rows*blockIdx.x;

    [[maybe_unused]] uint32_t seq = 0;
    if constexpr (ar) {
        if (threadIdx.y == 0 && threadIdx.x < rows/2) {
            seq = ggml_cuda_ar_seq(fold, row0/4);
        }
    }

    float tmp[2][rows] = {{ 0.0f }};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int stride = a.stride_row_x[p];
        const auto sum = [&](auto type_tag, auto wide_tag) {
            mmvq_group_sum<(ggml_type) decltype(type_tag)::value, decltype(wide_tag)::value, rows>(a.x[p], a.y[p], a.blocks_per_row[p],
                row0*stride, stride, tmp[p]);
        };
        if (a.type[p] == GGML_TYPE_Q8_0 && a.wide[p]) {
            sum(std::integral_constant<int, GGML_TYPE_Q8_0>{}, std::true_type{});
        } else if (a.type[p] == GGML_TYPE_Q8_0) {
            sum(std::integral_constant<int, GGML_TYPE_Q8_0>{}, std::false_type{});
        } else if (a.type[p] == GGML_TYPE_Q4_1) {
            sum(std::integral_constant<int, GGML_TYPE_Q4_1>{}, std::false_type{});
        } else {
            sum(std::integral_constant<int, GGML_TYPE_Q5_1>{}, std::false_type{});
        }
    }

    __shared__ float tmp_shared[MMVQ_GROUP_NWARPS - 1][2][rows][WARP_SIZE];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
#pragma unroll
            for (int i = 0; i < rows; ++i) {
                tmp_shared[threadIdx.y - 1][p][i][threadIdx.x] = tmp[p][i];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
#pragma unroll
            for (int l = 0; l < MMVQ_GROUP_NWARPS - 1; ++l) {
                tmp[p][i] += tmp_shared[l][p][i][threadIdx.x];
            }
            tmp[p][i] = warp_reduce_sum(tmp[p][i]);
        }
    }
    if constexpr (ar) {
#pragma unroll
        for (int l = 0; l < rows/2; ++l) {
            if ((int) threadIdx.x == l) {
                const int r = row0 + 2*l;
                ggml_cuda_ar_fold_push(fold, seq, r/4, (r/2) % 2, tmp[1][2*l] + tmp[0][2*l], tmp[1][2*l + 1] + tmp[0][2*l + 1]);
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            if ((int) threadIdx.x == i) {
                dst[row0 + i] = tmp[1][i] + tmp[0][i];
            }
        }
    }
}

bool ggml_cuda_mmvq_sum2_ok(const ggml_cuda_mmvq_sum_part * parts, const int64_t nrows, const bool fold) {
    const auto & info = ggml_cuda_info().devices[ggml_cuda_get_device()];
    // the blocks of 4 rows that mul_mat_vec_q takes apart, see mmvq_volta_multi_row
    if (!GGML_CUDA_CC_IS_NVIDIA(info.cc) || info.cc < GGML_CUDA_CC_VOLTA || info.cc >= GGML_CUDA_CC_TURING ||
            nrows % MMVQ_SUM_ROWS != 0 || nrows/MMVQ_SUM_ROWS < 8*info.nsm) {
        return false;
    }
    for (int p = 0; p < 2; ++p) {
        // a K up to 256 takes fewer lanes; without an all-reduce a q8_0 one up to 512 other sums (mul_mat_vec_q8_0_staged)
        if (!ggml_cuda_mmvq_group_type(parts[p].type) || parts[p].ncols % QK8_1 != 0 || parts[p].ncols <= 256 ||
                (!fold && parts[p].type == GGML_TYPE_Q8_0 && parts[p].ncols <= 512) ||
                parts[p].stride_row_x % ggml_type_size(parts[p].type) != 0) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_mmvq_sum2(const ggml_cuda_mmvq_sum_part * parts, const block_q8_1 * const * y, const int64_t nrows, float * dst,
        const ggml_cuda_ar_fold_args * fold, cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_mmvq_sum2_ok(parts, nrows, fold != nullptr));
    mmvq_sum_args a = {};
    for (int p = 0; p < 2; ++p) {
        a.x[p]              = parts[p].x;
        a.y[p]              = y[p];
        a.blocks_per_row[p] = parts[p].ncols/QK8_1;
        a.stride_row_x[p]   = parts[p].stride_row_x/ggml_type_size(parts[p].type);
        a.type[p]           = parts[p].type;
        a.wide[p]           = parts[p].ncols > MMVQ_GROUP_WIDE_MIN_K;
    }
    const dim3 blocks(nrows/MMVQ_SUM_ROWS);
    const dim3 threads(WARP_SIZE, MMVQ_GROUP_NWARPS, 1);
    if (fold != nullptr) {
        mul_mat_vec_q_sum2<true><<<blocks, threads, 0, stream>>>(a, nullptr, *fold);
    } else {
        mul_mat_vec_q_sum2<false><<<blocks, threads, 0, stream>>>(a, dst, ggml_cuda_ar_fold_args{});
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_mmvq_group_type(const ggml_type type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_1;
}

bool ggml_cuda_mmvq_group_device_ok() {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA && cc < GGML_CUDA_CC_TURING;
}

bool ggml_cuda_mmvq_group_ok(const ggml_cuda_mmvq_group_mat * mats, const int n_mats, const int64_t ncols) {
    // from one K iteration of the wide q8_0 kernel on, shorter rows take the other dot product
    if (!ggml_cuda_mmvq_group_device_ok() || n_mats > GGML_CUDA_MMVQ_GROUP_MAX || ncols % QK8_1 != 0 || ncols <= MMVQ_GROUP_WIDE_MIN_K) {
        return false;
    }
    for (int i = 0; i < n_mats; ++i) {
        if (mats[i].nrows % 4 != 0 || mats[i].stride_row_x % ggml_type_size(mats[i].type) != 0) {
            return false;
        }
        if (mats[i].type == GGML_TYPE_F32) {
            // the 16-byte loads
            if (mats[i].stride_row_x % 16 != 0 || (uintptr_t) mats[i].x % 16 != 0) {
                return false;
            }
        } else if (!ggml_cuda_mmvq_group_type(mats[i].type)) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_mmvq_group(const ggml_cuda_mmvq_group_mat * mats, const int n_mats, const block_q8_1 * y, const float * yf, const int64_t ncols,
        const ggml_cuda_mmvq_group_wait * waits, const int n_waits, const ggml_cuda_mmvq_group_topk * topk, unsigned int * flags,
        cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_mmvq_group_ok(mats, n_mats, ncols) && n_waits <= GGML_CUDA_MMVQ_GROUP_WAITS);
    int64_t nrows = 0;
    bool    f32   = false;
    for (int i = 0; i < n_mats; ++i) {
        nrows += mats[i].nrows;
        f32    = f32 || mats[i].type == GGML_TYPE_F32;
    }
    // 4 rows a block load y once for 4, but want enough blocks to spread over the SMs
    const int nsm  = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int rows = nrows >= 4*8*nsm ? 4 : 2;

    mmvq_group_args a = {};
    uint32_t nblocks = 0;
    for (int i = 0; i < n_mats; ++i) {
        nblocks += mats[i].nrows/rows;
        a.x[i]            = mats[i].x;
        a.dst[i]          = mats[i].dst;
        a.stride_row_x[i] = mats[i].stride_row_x/ggml_type_size(mats[i].type);
        a.end[i]          = nblocks;
        a.type[i]         = mats[i].type;
        a.slot0[i]        = -1;
    }
    a.slots = (unsigned long long *) (flags + GGML_CUDA_Q8_1_SLOTS);
    int64_t n_slots = 0;
    for (int w = 0; w < GGML_CUDA_MMVQ_GROUP_WAITS; ++w) {
        a.wait_block0[w] = UINT32_MAX;
        a.wait_slot_b[w] = -1;
        if (w >= n_waits) {
            continue;
        }
        const int64_t n = mats[waits[w].a].nrows;
        GGML_ASSERT(n % QK8_1 == 0 && waits[w].n_padded % QK8_1 == 0 && waits[w].n_padded >= n);
        a.wait_block0[w] = nblocks;
        a.wait_n[w]      = n/QK8_1;
        a.wait_dst[w]    = waits[w].dst;
        a.wait_q8[w]     = waits[w].q8;
        a.wait_slot_a[w] = a.slot0[waits[w].a] = n_slots;
        n_slots += n;
        if (waits[w].b >= 0) {
            GGML_ASSERT(mats[waits[w].b].nrows == n);
            a.wait_slot_b[w] = a.slot0[waits[w].b] = n_slots;
            a.dst[waits[w].a] = nullptr;
            a.dst[waits[w].b] = nullptr;
            n_slots += n;
        }
        nblocks += waits[w].n_padded/QK8_1;
    }
    if (topk != nullptr) {
        const int64_t n = mats[topk->router].nrows;
        a.slot0[topk->router] = n_slots;
        ggml_cuda_mmvq_group_topk_args(a, *topk, n_slots);
        if (!topk->keep_logits) {
            a.dst[topk->router] = nullptr;
        }
        n_slots += n;
        nblocks += 1;
    }
    GGML_ASSERT(n_slots <= QK8_1*GGML_CUDA_Q8_1_GROUP_COUNT);
    const auto launch = [&](auto kernel) {
        kernel<<<nblocks, dim3(WARP_SIZE, MMVQ_GROUP_NWARPS, 1), 0, stream>>>(a, y, yf, (int) (ncols/QK8_1));
    };
    if (topk != nullptr) {
        switch (mats[topk->router].nrows) {
            case 256: rows == 4 ? launch(mul_mat_vec_q_group<4, true, true, 256>) : launch(mul_mat_vec_q_group<2, true, true, 256>); break;
            case 384: rows == 4 ? launch(mul_mat_vec_q_group<4, true, true, 384>) : launch(mul_mat_vec_q_group<2, true, true, 384>); break;
            case 512: rows == 4 ? launch(mul_mat_vec_q_group<4, true, true, 512>) : launch(mul_mat_vec_q_group<2, true, true, 512>); break;
            default:  GGML_ABORT("fatal error");
        }
    } else if (rows == 4) {
        f32 ? (n_waits > 0 ? launch(mul_mat_vec_q_group<4, true, true >) : launch(mul_mat_vec_q_group<4, false, true >)) :
              (n_waits > 0 ? launch(mul_mat_vec_q_group<4, true, false>) : launch(mul_mat_vec_q_group<4, false, false>));
    } else {
        f32 ? (n_waits > 0 ? launch(mul_mat_vec_q_group<2, true, true >) : launch(mul_mat_vec_q_group<2, false, true >)) :
              (n_waits > 0 ? launch(mul_mat_vec_q_group<2, true, false>) : launch(mul_mat_vec_q_group<2, false, false>));
    }
    CUDA_CHECK(cudaGetLastError());
}
