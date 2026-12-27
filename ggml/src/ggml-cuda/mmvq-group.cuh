#pragma once

#include "common-context.cuh"

// the matrices of a launch at most, and the outputs that blocks of it wait for
#define GGML_CUDA_MMVQ_GROUP_MAX   4
#define GGML_CUDA_MMVQ_GROUP_WAITS 2

// the launches with the rows of several matrices repeat the sums of the kernels that Volta takes for each
bool ggml_cuda_mmvq_group_device_ok();

struct ggml_cuda_mmvq_group_mat {
    const void * x;
    float      * dst;
    int64_t      nrows;
    size_t       stride_row_x; // bytes
    ggml_type    type;
};

// what waiting blocks make of the rows of matrix a: their q8_1 copy, or with b dst = silu(a)*b and its q8_1 copy
struct ggml_cuda_mmvq_group_wait {
    int          a        = -1;
    int          b        = -1;
    float      * dst      = nullptr; // with b
    block_q8_1 * q8       = nullptr;
    int64_t      n_padded = 0;       // the rows with the padding of the q8_1 copy
};

// the selection of the experts from the rows of matrix router (see ggml_cuda_op_topk_moe; ggml_cuda_topk_moe_rank_applies)
struct ggml_cuda_mmvq_group_topk {
    int           router      = -1;
    float       * weights     = nullptr;
    int32_t     * ids         = nullptr;
    const float * bias        = nullptr;
    int           n_used      = 0;
    float         clamp       = 0.0f;
    float         scale       = 1.0f;
    float         norm_bias   = 0.0f;
    bool          sigmoid     = false; // else sqrt(softplus)
    bool          with_norm   = false;
    bool          keep_logits = true;  // the logits are written too
};

// the quantized types, next to them the kernel takes F32
bool ggml_cuda_mmvq_group_type(ggml_type type);

// whether the kernel takes these matrices of ncols columns
bool ggml_cuda_mmvq_group_ok(const ggml_cuda_mmvq_group_mat * mats, int n_mats, int64_t ncols);

// dst = x*y of up to GGML_CUDA_MMVQ_GROUP_MAX matrices of different types with the same one-token y (its q8_1 copy, and yf for the
//   F32 ones), each row the sum that mul_mat_vec_q or mul_mat_vec_f makes of it alone. The dst of the matrices of a GLU in waits
//   are not written
void ggml_cuda_mmvq_group(const ggml_cuda_mmvq_group_mat * mats, int n_mats, const block_q8_1 * y, const float * yf, int64_t ncols,
    const ggml_cuda_mmvq_group_wait * waits, int n_waits, const ggml_cuda_mmvq_group_topk * topk, unsigned int * flags, cudaStream_t stream);

struct ggml_cuda_mmvq_sum_part {
    const void * x;
    int64_t      ncols;
    size_t       stride_row_x; // bytes
    ggml_type    type;
};

// whether the kernel below takes the two matrices of nrows rows; fold: with an all-reduce
bool ggml_cuda_mmvq_sum2_ok(const ggml_cuda_mmvq_sum_part * parts, int64_t nrows, bool fold);

// dst = x0*y0 + x1*y1 of two matrices with a one-token q8_1 input each; fold: the sums are pushed to the ranks of an
//   all-reduce instead
void ggml_cuda_mmvq_sum2(const ggml_cuda_mmvq_sum_part * parts, const block_q8_1 * const * y, int64_t nrows, float * dst,
    const ggml_cuda_ar_fold_args * fold, cudaStream_t stream);
