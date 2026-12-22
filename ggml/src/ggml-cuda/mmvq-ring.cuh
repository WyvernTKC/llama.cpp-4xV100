#pragma once

#include "common.cuh"

// K of the rows mul_mat_vec_q8_0_ring takes: 3 ranges of 7 pieces of 256 values
#define GGML_CUDA_MMVQ_RING_K 5376

// the rows of a launch at most
#define GGML_CUDA_MMVQ_RING_MAX_ROWS (8*GGML_CUDA_MMVQ_RING_BLOCKS*GGML_CUDA_MMVQ_RING_GROUPS)

// a matrix of the launch: its q8_0 rows and the memory of their products
struct ggml_cuda_mmvq_ring_mat {
    const void * x;
    float      * dst;
    int          nrows;
    int          stride_col_dst;
};

// whether the kernel takes n_mats matrices of nrows rows in all: one matrix with too many rows for a launch takes several
bool ggml_cuda_mmvq_ring_rows_ok(int n_mats, int64_t nrows);

// dst = x*y of up to 3 matrices with the same row stride (bytes) for ncols <= 8 columns of f32 y, on Volta. x, y and the strides are on
//   16 bytes, the row counts are multiples of 8. flags: block_flags
void ggml_cuda_mmvq_ring(const ggml_cuda_mmvq_ring_mat * mats, int n_mats, size_t stride_row_x, const float * y, int stride_col_y, int ncols,
    unsigned int * flags, cudaStream_t stream);
