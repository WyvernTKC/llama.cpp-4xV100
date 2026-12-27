#pragma once

#include "mmvq-group.cuh"

// the experts of a MoE at one token: GLU(gate*y, up*y) of the used ones, their down projection and its weighted sum
struct ggml_cuda_mmvq_chain_experts {
    const void * gate = nullptr;
    const void * up   = nullptr;
    const void * down = nullptr;
    ggml_type    type_gu   = GGML_TYPE_COUNT; // of gate and up
    ggml_type    type_down = GGML_TYPE_COUNT;
    size_t       stride_row_g = 0; // bytes
    size_t       stride_row_u = 0;
    size_t       stride_row_d = 0;
    size_t       stride_expert_g = 0;
    size_t       stride_expert_u = 0;
    size_t       stride_expert_d = 0;
    int64_t      n_in   = 0; // columns of gate and up
    int64_t      n_ff   = 0; // rows of gate and up, columns of down
    int64_t      n_out  = 0; // rows of down
    int          n_used = 0;
    bool         clamp  = false; // SWIGLU_CLAMP, else SWIGLU
    float        limit  = 0.0f;
    float       * dst    = nullptr; // the weighted sum; nullptr: only its q8_1 copy is made
};

// the output: the sum of two products, that of the weighted sum and that of a GLU of the front
struct ggml_cuda_mmvq_chain_out {
    ggml_cuda_mmvq_sum_part parts[2];
    int64_t nrows = 0;
    float * dst   = nullptr;
    const ggml_cuda_ar_fold_args * fold = nullptr; // the sums are pushed to the ranks of an all-reduce instead of written
};

// A latent MoE at one token in one launch, each value as the launches apart make it. mats: the rows with the same input y as
//   ggml_cuda_mmvq_group takes them: 0 the latent input of the experts, 1 and 2 the gate and up of the shared expert (SWIGLU), 3
//   the F32 router that topk selects the experts and their weights from. work: device memory of ggml_cuda_mmvq_chain_work bytes.
//   dst (of out) is written once everything else is read, except work and the weights: it may lie over y
size_t ggml_cuda_mmvq_chain_work(const ggml_cuda_mmvq_group_mat * mats, const ggml_cuda_mmvq_chain_experts & ex);
bool   ggml_cuda_mmvq_chain_ok(const ggml_cuda_mmvq_group_mat * mats, int64_t ncols, const ggml_cuda_mmvq_chain_experts & ex, const ggml_cuda_mmvq_chain_out & out);
void   ggml_cuda_mmvq_chain(const ggml_cuda_mmvq_group_mat * mats, const block_q8_1 * y, const float * yf, int64_t ncols,
    const ggml_cuda_mmvq_group_topk & topk, const ggml_cuda_mmvq_chain_experts & ex, const ggml_cuda_mmvq_chain_out & out, void * work,
    unsigned int * flags, cudaStream_t stream);
