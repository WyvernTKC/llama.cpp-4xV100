#pragma once

#include "common-context.cuh"

#define GGML_CUDA_STREAM_MIX_MAX_STREAMS 4
#define GGML_CUDA_STREAM_MIX_MAX_READS   2

// A write into the residual streams of a hyper-connection and all that reads the new streams next (NemoChonk), per value c
//   of a row of n (s streams, contiguous as [s, n*n_tokens]):
//   x[c][m]      = mixed[c][m] + w[m]*(u[c] + u2[c])        stored if x is not null
//   next[c][m]   = sum_k mix[m][k] * x[c][k]                if next is not null
//   read[j][c]   = rms_norm(sum_k r[j][k] * x[c][k]) * norm[j][c]
struct ggml_cuda_stream_mix_args {
    const float * mixed = nullptr;
    const float * w     = nullptr;
    const float * u     = nullptr;
    const float * u2    = nullptr;
    float *       x     = nullptr;
    const void *  mix   = nullptr;
    bool          mix_f16    = false;
    int           mix_stride = 0; // elements between the rows of mix
    float *       next       = nullptr;
    const float * r[GGML_CUDA_STREAM_MIX_MAX_READS]     = {};
    const float * norm[GGML_CUDA_STREAM_MIX_MAX_READS]  = {};
    float *       read[GGML_CUDA_STREAM_MIX_MAX_READS]  = {};
    block_q8_1 *  q8[GGML_CUDA_STREAM_MIX_MAX_READS]    = {}; // q8_1 copy of read, or null
    float         eps[GGML_CUDA_STREAM_MIX_MAX_READS]   = {};
    int n       = 0;
    int n_reads = 0;
};

// rows of whole warps in up to 4 values per thread
bool ggml_cuda_stream_mix_supported(int64_t n, int64_t n_streams, int64_t n_tokens);
void ggml_cuda_op_stream_mix(ggml_backend_cuda_context & ctx, const ggml_cuda_stream_mix_args & args, int n_streams, int64_t n_tokens);
