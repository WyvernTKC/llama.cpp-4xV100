#pragma once

#include "mmvq-chain.cuh"

// a matvec per head: the values of an attention at one token
struct ggml_cuda_mmvq_values {
    const void * x    = nullptr;
    ggml_type    type = GGML_TYPE_COUNT;
    int64_t      ncols  = 0;
    int64_t      nrows  = 0; // of a head
    int64_t      n_head = 0;
    size_t       stride_row  = 0; // bytes
    size_t       stride_head = 0;
};

// dst = out*u, or the lines of its all-reduce, with u the values of the heads one after the other, times sigmoid(gate) if there is
//   one, in one launch. y: the q8_1 rows of the heads, stride_head_y blocks apart; work: ggml_cuda_mmvq_value_out_work bytes. dst is
//   written once gate and y are read
size_t ggml_cuda_mmvq_value_out_work(const ggml_cuda_mmvq_values & v);
bool   ggml_cuda_mmvq_value_out_ok(const ggml_cuda_mmvq_values & v, const ggml_cuda_mmvq_sum_part & out, int64_t nrows);
void   ggml_cuda_mmvq_value_out(const ggml_cuda_mmvq_values & v, const block_q8_1 * y, int64_t stride_head_y, const float * gate,
    const ggml_cuda_mmvq_sum_part & out, int64_t nrows, float * dst, const ggml_cuda_ar_fold_args * fold, void * work, unsigned int * flags,
    cudaStream_t stream);

// the start of an attention of MLA at one token, see ggml_cuda_mmvq_mla_front
struct ggml_cuda_mmvq_mla_front_args {
    int64_t ncols = 0; // of the input
    // rows that read the input: of the query, of the latent cache row and its rope part, and of a gate (x = nullptr: none), the
    //   only one with a dst
    ggml_cuda_mmvq_group_mat query_down = {}, cache_down = {}, gate = {};
    // the norm of the query and its weight
    int64_t       n_q      = 0;
    const float * q_weight = nullptr;
    float         q_eps    = 0.0f;
    float       * q_dst    = nullptr; // nullptr: only its q8_1 copy is made
    // the heads: n_head_dim rows each, the first n_nope of them through a matrix of the head, the others rotated
    ggml_cuda_mmvq_group_mat query_up = {}, keys = {}; // keys: the rows of a head
    size_t        keys_stride_head = 0; // bytes
    int64_t       n_head     = 0;
    int64_t       n_head_dim = 0;
    int64_t       n_nope     = 0;
    const ggml_tensor * q_rope = nullptr;
    bool          q_pairs      = false; // the pairs of the source are interleaved whatever those of the result are
    float       * query        = nullptr;
    int64_t       query_stride = 0; // values
    bool          has_scale    = false;
    float         scale        = 1.0f;
    // the cache row: the norm of the latent, its weight and an optional scale, then the rope part
    int64_t       n_c         = 0;
    const float * c_weight    = nullptr;
    float         c_eps       = 0.0f;
    bool          c_has_scale = false;
    float         c_scale     = 1.0f;
    const ggml_tensor * c_rope = nullptr;
    bool          c_pairs      = false;
    void          * cache        = nullptr;
    ggml_type       cache_type   = GGML_TYPE_COUNT;
    const int64_t * cache_idx    = nullptr;
    size_t          cache_stride = 0; // bytes
};

// y: the q8_1 copy of the input; q8: where that of the normed query goes, nullptr if nothing else reads it; work: device memory of
//   ggml_cuda_mmvq_mla_front_work bytes. No output may lie over an input
size_t ggml_cuda_mmvq_mla_front_work(const ggml_cuda_mmvq_mla_front_args & f);
bool   ggml_cuda_mmvq_mla_front_ok(const ggml_cuda_mmvq_mla_front_args & f);
void   ggml_cuda_mmvq_mla_front(const ggml_cuda_mmvq_mla_front_args & f, const block_q8_1 * y, block_q8_1 * q8, void * work, unsigned int * flags, cudaStream_t stream);

// the rows of a pooled indexer (DSA) at one token, see ggml_cuda_mmvq_index_rows
struct ggml_cuda_mmvq_index_args {
    int64_t ncols = 0; // of the input
    // the cache row: the key, its norm and weight, then the rows of two matrices of the normed key one after the other
    ggml_cuda_mmvq_group_mat key = {}, row[2] = {};
    int64_t         n_k          = 0;
    const float   * k_weight     = nullptr;
    float           k_eps        = 0.0f;
    void          * cache        = nullptr;
    ggml_type       cache_type   = GGML_TYPE_COUNT;
    const int64_t * cache_idx    = nullptr;
    size_t          cache_stride = 0; // bytes
    // the query: rows that read the normed query of the attention, those past n_nope of a head rotated. rope == nullptr: neither a
    //   query nor weights
    int64_t       n_q        = 0;
    ggml_cuda_mmvq_group_mat query_up = {};
    int64_t       n_head_dim = 0;
    int64_t       n_nope     = 0;
    const ggml_tensor * rope = nullptr;
    bool          pairs      = false; // the pairs of the source are interleaved whatever those of the result are
    float       * query      = nullptr;
    int64_t       query_stride = 0; // values
    // the weights of the heads: F32 rows of the input, scaled
    ggml_cuda_mmvq_group_mat weights = {};
    float         w_scale    = 1.0f;
    float         w_bias     = 0.0f;
};

// y, yf: the q8_1 copy of the input and the input, y_q: that of the normed query, if there is one. No output may lie over an input
bool ggml_cuda_mmvq_index_ok(const ggml_cuda_mmvq_index_args & f);
void ggml_cuda_mmvq_index_rows(const ggml_cuda_mmvq_index_args & f, const block_q8_1 * y, const float * yf, const block_q8_1 * y_q, unsigned int * flags,
    cudaStream_t stream);
