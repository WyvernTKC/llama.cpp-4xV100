#pragma once

#include "spin.cuh"

// In block_flags: the arrival count and the generation of the blocks of a launch that wait for each other (past the slots
//   of row_split_reduce)
#define GGML_CUDA_BLOCK_SYNC_COUNT 392
#define GGML_CUDA_BLOCK_SYNC_GEN   393

// every block of the launch, nb of them, has got here; the last one to arrive resets the count and moves the generation
//   on. Every block must be resident at once.
static __device__ __forceinline__ void ggml_cuda_block_sync(unsigned int * flags, const unsigned int nb) {
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        const unsigned int gen = *(volatile unsigned int *) (flags + GGML_CUDA_BLOCK_SYNC_GEN);
        __threadfence();
        if (atomicAdd(flags + GGML_CUDA_BLOCK_SYNC_COUNT, 1u) == nb - 1) {
            atomicExch(flags + GGML_CUDA_BLOCK_SYNC_COUNT, 0u);
            __threadfence();
            atomicAdd(flags + GGML_CUDA_BLOCK_SYNC_GEN, 1u);
        } else {
            if (!ggml_cuda_spin_until([&]() { return *(volatile unsigned int *) (flags + GGML_CUDA_BLOCK_SYNC_GEN) != gen; })) {
                ggml_cuda_spin_trap(GGML_CUDA_SPIN_SITE_HC_POST, -1, GGML_CUDA_SPIN_PEER_BLOCKS);
            }
        }
    }
    __syncthreads();
}
