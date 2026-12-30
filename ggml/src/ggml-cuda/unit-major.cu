#include "unit-major.cuh"

#include "../ggml-unit-major.h"

#include <algorithm>

// back into rows: one thread per row and block of 32 units, 4 tiles of 64 rows per thread block. The 64 rows of a tile
//   read the same 40 bytes of each unit.
static __global__ void k_unit_major_to_rows(const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
        const int n_rows, const int n_blocks, const int n_tiles) {
    const int tid  = threadIdx.x;
    const int tile = blockIdx.x*4 + tid/64;
    if (tile >= n_tiles) {
        return;
    }
    const int r64  = tid % 64;

    const int tiles_block  = n_rows/64;
    const int tiles_expert = tiles_block*n_blocks;

    const int e = tile/tiles_expert;
    const int k = (tile % tiles_expert)/tiles_block;
    const int c = tile % tiles_block;
    const int r = 64*c + r64;
    const int p = 16*((r64 % 32)/8) + r64 % 8 + (r64 < 32 ? 0 : 8); // ggml_unit_major_pos

    const size_t    expert = (size_t) e*n_rows*n_blocks*sizeof(block_q5_1);
    const uint8_t * rec    = src + expert + (size_t) k*n_rows*sizeof(block_q5_1);
    const uint8_t * u      = rec + 4*n_rows;
    const int       unit   = n_rows*5/8;

    uint32_t qh    = 0;
    uint32_t qs[4] = { 0, 0, 0, 0 };
    for (int j = 0; j < 32; j++) {
        const uint32_t lo = (u[j*unit + 32*c + p/2] >> (4*(p % 2))) & 0x0F;
        const uint32_t hi = (u[j*unit + n_rows/2 + 8*c + p/8] >> (p % 8)) & 1;
        qh |= hi << j;
        qs[(j % 16)/4] |= lo << (8*(j % 4) + (j < 16 ? 0 : 4));
    }

    uint32_t * out = (uint32_t *) (dst + expert + ((size_t) r*n_blocks + k)*sizeof(block_q5_1));
    out[0] = (uint32_t) ((const uint16_t *) rec)[r] | (uint32_t) ((const uint16_t *) rec)[r + n_rows] << 16;
    out[1] = qh;
    out[2] = qs[0];
    out[3] = qs[1];
    out[4] = qs[2];
    out[5] = qs[3];
}

void ggml_cuda_unit_major_to_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * t, int64_t e0, int64_t n_e) {
    static_assert(sizeof(block_q5_1) == 6*sizeof(uint32_t), "a block is 6 words");
    GGML_ASSERT(t->type == GGML_TYPE_Q5_1 && t->ne[1] % 64 == 0);

    const int64_t n_rows   = t->ne[1];
    const int64_t n_blocks = t->ne[0]/32;
    const size_t  size     = t->nb[2];
    if (size == 0 || n_e == 0) {
        return;
    }

    ggml_cuda_set_device(ctx.device);
    cudaStream_t stream = ctx.stream();

    // through a scratch buffer of 16 MiB or one expert
    const int64_t n_step = std::min<int64_t>(n_e, std::max<int64_t>(1, (int64_t) ((16u << 20)/size)));
    ggml_cuda_pool_alloc<uint8_t> tmp(ctx.pool(), n_step*size);

    for (int64_t i = 0; i < n_e; i += n_step) {
        const int64_t n     = std::min(n_step, n_e - i);
        const int64_t tiles = n*n_blocks*(n_rows/64);
        uint8_t *     x     = (uint8_t *) t->data + (e0 + i)*size;

        CUDA_CHECK(cudaMemcpyAsync(tmp.get(), x, n*size, cudaMemcpyDeviceToDevice, stream));
        k_unit_major_to_rows<<<(tiles + 3)/4, 256, 0, stream>>>(tmp.get(), x, n_rows, n_blocks, tiles);
    }
    CUDA_CHECK(cudaGetLastError());
}
