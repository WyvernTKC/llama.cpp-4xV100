#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

static constexpr int TOP_K_RADIX_MAX_BLOCKS_PER_ROW = 64;

struct top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
};

// block-wide exclusive scan of v, and the block total
template<int BLOCK_SIZE>
static __device__ __forceinline__ int top_k_block_exclusive_scan(const int v, int & total, int * warp_sums) {
    constexpr int NWARPS = BLOCK_SIZE / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;

    int x = v;
#pragma unroll
    for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
        const int y = __shfl_up_sync(0xffffffff, x, offset, WARP_SIZE);
        x += lane >= offset ? y : 0;
    }
    if (lane == WARP_SIZE - 1) {
        warp_sums[warp] = x;
    }
    __syncthreads();

    int before = 0;
    total = 0;
#pragma unroll
    for (int w = 0; w < NWARPS; ++w) {
        before += w < warp ? warp_sums[w] : 0;
        total  += warp_sums[w];
    }
    __syncthreads();
    return before + x - v;
}

// Block row_block of a row takes the columns [row_block*chunk, (row_block + 1)*chunk). With the blocks and the
//   columns of each block taken in order, the gather writes the indices in column order, like top_k_radix_small.
template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int * __restrict__ block_greater,
        int ncols,
        int blocks_per_row,
        int chunk,
        int shift,
        bool first,
        bool last) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    __shared__ int histogram[NBINS];
    __shared__ int n_greater;

    for (int bin = tid; bin < NBINS; bin += BLOCK_SIZE) {
        histogram[bin] = 0;
    }
    if (tid == 0) {
        n_greater = 0;
    }
    __syncthreads();

    // the first pass counts every key, so the state is not read before a select has written it
    const uint32_t prefix      = first ? 0 : states[row].prefix;
    const uint32_t prefix_mask = first ? 0 : states[row].prefix_mask;
    const int      col_end     = min(ncols, (row_block + 1)*chunk);
    int greater = 0;
    for (int col = row_block*chunk + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & prefix_mask) == prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        } else {
            greater += (key & prefix_mask) > prefix;
        }
    }
    // the keys above the digits taken so far: with the last histogram they give each block its place in the output
    if (last && greater > 0) {
        atomicAdd(&n_greater, greater);
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    for (int bin = tid; bin < NBINS; bin += BLOCK_SIZE) {
        block_histograms[histogram_offset + bin] = histogram[bin];
    }
    if (last && tid == 0) {
        block_greater[(size_t) row * blocks_per_row + row_block] = n_greater;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS, bool LAST>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        const int * __restrict__ block_greater,
        top_k_radix_state * __restrict__ states,
        int2 * __restrict__ block_offsets,
        int blocks_per_row,
        int shift,
        int k,
        bool first,
        bool runs_fit) {
    constexpr int NBINS = 1 << RADIX_BITS;
    constexpr int BINS_PER_THREAD = NBINS / BLOCK_SIZE;
    static_assert(NBINS % BLOCK_SIZE == 0, "NBINS must be a multiple of BLOCK_SIZE");

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];
    __shared__ int suffix[BLOCK_SIZE];
    [[maybe_unused]] __shared__ int sel_bin;
    [[maybe_unused]] __shared__ int2 counts[LAST ? TOP_K_RADIX_MAX_BLOCKS_PER_ROW : 1];
    // the last pass: the keys of each block in the run of bins of each thread, at most one chunk
    [[maybe_unused]] __shared__ uint16_t runs[LAST ? TOP_K_RADIX_MAX_BLOCKS_PER_ROW : 1][BLOCK_SIZE];

    // read before the barriers below, since one thread overwrites the state at the end
    const top_k_radix_state prev = first ? top_k_radix_state{0, 0, k} : states[row];
    const bool keep_runs = LAST && runs_fit;

    // thread tid owns a contiguous run of bins; suffix[tid] counts the keys in its run and every run above it
    int own = 0;
    if (keep_runs) {
        int acc[BINS_PER_THREAD] = { 0 };
        for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
            const int * h = block_histograms + ((size_t) row * blocks_per_row + row_block) * NBINS + tid*BINS_PER_THREAD;
            int run = 0;
            if constexpr (BINS_PER_THREAD % 4 == 0) {
#pragma unroll
                for (int i = 0; i < BINS_PER_THREAD; i += 4) {
                    const int4 c = *(const int4 *) (h + i);
                    acc[i + 0] += c.x;
                    acc[i + 1] += c.y;
                    acc[i + 2] += c.z;
                    acc[i + 3] += c.w;
                    run += c.x + c.y + c.z + c.w;
                }
            } else {
#pragma unroll
                for (int i = 0; i < BINS_PER_THREAD; ++i) {
                    acc[i] += h[i];
                    run    += h[i];
                }
            }
            own += run;
            if constexpr (LAST) {
                runs[row_block][tid] = (uint16_t) run;
            }
        }
#pragma unroll
        for (int i = 0; i < BINS_PER_THREAD; ++i) {
            histogram[tid*BINS_PER_THREAD + i] = acc[i];
        }
    } else {
        for (int bin = tid; bin < NBINS; bin += BLOCK_SIZE) {
            int count = 0;
            for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
                const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
                count += block_histograms[offset + bin];
            }
            histogram[bin] = count;
        }
        __syncthreads();
        for (int i = 0; i < BINS_PER_THREAD; ++i) {
            own += histogram[tid*BINS_PER_THREAD + i];
        }
    }
    suffix[tid] = own;
    __syncthreads();
    for (int offset = 1; offset < BLOCK_SIZE; offset *= 2) {
        const int add = tid + offset < BLOCK_SIZE ? suffix[tid + offset] : 0;
        __syncthreads();
        suffix[tid] += add;
        __syncthreads();
    }

    // exactly one run holds the key of the wanted rank
    const int above = suffix[tid] - own;
    if (above < prev.rank && prev.rank <= suffix[tid]) {
        int rank = prev.rank - above;
        int bin = (tid + 1)*BINS_PER_THREAD - 1;
        while (histogram[bin] < rank) {
            rank -= histogram[bin--];
        }

        top_k_radix_state state;
        state.prefix      = prev.prefix | (uint32_t) bin << shift;
        state.prefix_mask = prev.prefix_mask | (uint32_t) (NBINS - 1) << shift;
        state.rank        = rank;
        states[row] = state;
        if constexpr (LAST) {
            sel_bin = bin;
        }
    }

    if constexpr (LAST) {
        __syncthreads();

        // where each block writes: the keys above the k-th of the blocks before it, and the keys equal to it
        const int bin     = sel_bin;
        const int run_end = (bin / BINS_PER_THREAD + 1)*BINS_PER_THREAD;
        const int lane    = tid % WARP_SIZE;
        for (int b = tid / WARP_SIZE; b < blocks_per_row; b += BLOCK_SIZE / WARP_SIZE) {
            const size_t block = (size_t) row * blocks_per_row + b;
            const int * h = block_histograms + block * NBINS;
            int greater = 0;
            if (keep_runs) {
                // the runs above the one that holds bin, then the bins of that run above bin
                for (int t = bin / BINS_PER_THREAD + 1 + lane; t < BLOCK_SIZE; t += WARP_SIZE) {
                    greater += runs[b][t];
                }
                for (int d = bin + 1 + lane; d < run_end; d += WARP_SIZE) {
                    greater += h[d];
                }
            } else {
                for (int d = bin + 1 + lane; d < NBINS; d += WARP_SIZE) {
                    greater += h[d];
                }
            }
            greater = warp_reduce_sum(greater);
            if (lane == 0) {
                counts[b] = make_int2(greater + block_greater[block], h[bin]);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int2 acc = make_int2(0, 0);
            for (int b = 0; b < blocks_per_row; ++b) {
                block_offsets[(size_t) row * blocks_per_row + b] = acc;
                acc.x += counts[b].x;
                acc.y += counts[b].y;
            }
        }
    }
}

// The keys above the k-th first, then the first rank keys equal to it, each in column order. No atomics, so the
//   indices and their order do not change from run to run, ties included.
template<int BLOCK_SIZE>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const top_k_radix_state * __restrict__ states,
        const int2 * __restrict__ block_offsets,
        int ncols,
        int k,
        int blocks_per_row,
        int chunk) {
    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    __shared__ int warp_sums[BLOCK_SIZE / WARP_SIZE];

    const uint32_t prefix = states[row].prefix;
    const int      rank   = states[row].rank;
    const int2     offset = block_offsets[(size_t) row * blocks_per_row + row_block];
    int n_greater = offset.x;
    int n_equal   = offset.y;

    const int col_begin = row_block*chunk;
    const int col_end   = min(ncols, col_begin + chunk);
    for (int base = col_begin; base < col_end; base += BLOCK_SIZE) {
        const int      col     = base + tid;
        const bool     valid   = col < col_end;
        const uint32_t key     = valid ? top_k_float_to_ordered(row_src[col]) : 0;
        const bool     greater = valid && key > prefix;
        const bool     equal   = valid && key == prefix;

        // both counts are at most BLOCK_SIZE, so they share one scan
        int total;
        const int pos = top_k_block_exclusive_scan<BLOCK_SIZE>((int) greater | (int) equal << 16, total, warp_sums);
        if (greater) {
            row_dst[n_greater + (pos & 0xFFFF)] = col;
        }
        if (equal && n_equal + (pos >> 16) < rank) {
            row_dst[k - rank + n_equal + (pos >> 16)] = col;
        }
        n_greater += total & 0xFFFF;
        n_equal   += total >> 16;
    }
}

template<int RADIX_BITS>
static void top_k_radix_cuda_impl(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int nrows, int k, int blocks_per_row, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int NBINS = 1 << RADIX_BITS;
    constexpr int NPASSES = (32 + RADIX_BITS - 1) / RADIX_BITS;
    GGML_ASSERT(blocks_per_row <= TOP_K_RADIX_MAX_BLOCKS_PER_ROW);

    // whole block steps per chunk
    const int chunk = ((ncols + blocks_per_row - 1) / blocks_per_row + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) nrows * blocks_per_row * NBINS);
    ggml_cuda_pool_alloc<int> greater_alloc(pool, (size_t) nrows * blocks_per_row);
    ggml_cuda_pool_alloc<int2> offsets_alloc(pool, (size_t) nrows * blocks_per_row);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    // the last select keeps per-block counts of at most one chunk in 16 bits
    const bool runs_fit = chunk <= UINT16_MAX;

    const dim3 row_grid(blocks_per_row * nrows);
    for (int pass = 0; pass < NPASSES; ++pass) {
        // when RADIX_BITS does not divide 32, the last digit overlaps bits the prefix already holds, which is harmless
        const int  shift = std::max(32 - (pass + 1)*RADIX_BITS, 0);
        const bool first = pass == 0;
        const bool last  = pass == NPASSES - 1;
        top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, states, histograms, greater_alloc.get(), ncols, blocks_per_row, chunk, shift, first, last);
        if (last) {
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS, true>
                <<<nrows, BLOCK_SIZE, 0, stream>>>(
                    histograms, greater_alloc.get(), states, offsets_alloc.get(), blocks_per_row, shift, k, first, runs_fit);
        } else {
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS, false>
                <<<nrows, BLOCK_SIZE, 0, stream>>>(
                    histograms, greater_alloc.get(), states, offsets_alloc.get(), blocks_per_row, shift, k, first, runs_fit);
        }
    }

    top_k_radix_gather<BLOCK_SIZE>
        <<<row_grid, BLOCK_SIZE, 0, stream>>>(
            src, dst, states, offsets_alloc.get(), ncols, k, blocks_per_row, chunk);
}

// rows of at most NPER*BLOCK_SIZE columns: one block per row runs the whole radix select on keys held in
//   registers, in one launch. The indices come out in column order, the keys above the k-th first.
template<int BLOCK_SIZE, int NPER>
static __global__ void top_k_radix_small(
        const float * __restrict__ src,
        int * __restrict__ dst,
        int ncols,
        int k) {
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    static_assert(NBINS == BLOCK_SIZE, "one bin per thread");

    const int tid = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const float * row_src = src + (size_t) blockIdx.x * ncols;
    int * row_dst = dst + (size_t) blockIdx.x * k;

    __shared__ int histogram[NBINS];
    __shared__ int warp_sums[BLOCK_SIZE / WARP_SIZE];
    __shared__ uint32_t sel_prefix;
    __shared__ int sel_rank;

    uint32_t key[NPER];
#pragma unroll
    for (int i = 0; i < NPER; ++i) {
        const int col = i*BLOCK_SIZE + tid;
        key[i] = col < ncols ? top_k_float_to_ordered(row_src[col]) : 0;
    }

    uint32_t prefix = 0;
    uint32_t prefix_mask = 0;
    int rank = k;
    for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
        histogram[tid] = 0;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < NPER; ++i) {
            if (i*BLOCK_SIZE + tid < ncols && (key[i] & prefix_mask) == prefix) {
                atomicAdd(&histogram[(key[i] >> shift) & (NBINS - 1)], 1);
            }
        }
        __syncthreads();

        // keys whose digit is >= this thread's bin: a suffix sum within the warp, plus the warps above
        const int own = histogram[tid];
        int ge = own;
#pragma unroll
        for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
            const int y = __shfl_down_sync(0xffffffff, ge, offset);
            ge += lane + offset < WARP_SIZE ? y : 0;
        }
        if (lane == 0) {
            warp_sums[warp] = ge;
        }
        __syncthreads();
#pragma unroll
        for (int w = 0; w < BLOCK_SIZE / WARP_SIZE; ++w) {
            ge += w > warp ? warp_sums[w] : 0;
        }

        // exactly one bin holds the key of the wanted rank
        if (ge - own < rank && rank <= ge) {
            sel_prefix = prefix | (uint32_t) tid << shift;
            sel_rank   = rank - (ge - own);
        }
        __syncthreads();
        prefix       = sel_prefix;
        rank         = sel_rank;
        prefix_mask |= (uint32_t) (NBINS - 1) << shift;
    }

    // prefix is now the k-th key and rank the number of keys equal to it that are taken
    int n_greater = 0;
    int n_equal   = 0;
#pragma unroll
    for (int i = 0; i < NPER; ++i) {
        const int  col     = i*BLOCK_SIZE + tid;
        const bool valid   = col < ncols;
        const bool greater = valid && key[i] > prefix;
        const bool equal   = valid && key[i] == prefix;

        // both counts are at most BLOCK_SIZE, so they share one scan
        int total;
        const int pos = top_k_block_exclusive_scan<BLOCK_SIZE>((int) greater | (int) equal << 16, total, warp_sums);
        if (greater) {
            row_dst[n_greater + (pos & 0xFFFF)] = col;
        }
        if (equal && n_equal + (pos >> 16) < rank) {
            row_dst[k - rank + n_equal + (pos >> 16)] = col;
        }
        n_greater += total & 0xFFFF;
        n_equal   += total >> 16;
    }
}

static void top_k_radix_small_cuda(const float * src, int * dst, int ncols, int nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    const int nper = (ncols + BLOCK_SIZE - 1) / BLOCK_SIZE;
    GGML_ASSERT(nper <= 16);
    auto launch = [&](auto kernel) {
        kernel<<<nrows, BLOCK_SIZE, 0, stream>>>(src, dst, ncols, k);
    };
    if (nper <= 1) {
        launch(top_k_radix_small<BLOCK_SIZE, 1>);
    } else if (nper <= 2) {
        launch(top_k_radix_small<BLOCK_SIZE, 2>);
    } else if (nper <= 4) {
        launch(top_k_radix_small<BLOCK_SIZE, 4>);
    } else if (nper <= 8) {
        launch(top_k_radix_small<BLOCK_SIZE, 8>);
    } else {
        launch(top_k_radix_small<BLOCK_SIZE, 16>);
    }
}

// Rows of 1025 to 32768 columns: one block per row in one launch, in place of the 7 launches of top_k_radix_cuda (2-3x
//   faster on a V100) or the 256 threads of top_k_radix_small. Each thread keeps NPER adjacent columns in registers,
//   so that one block scan gives each thread its place in the output. 11-bit digits: 3 passes. The kernel is bound by
//   the instructions it issues, so the warp sums go through shuffles and the atomics and stores have no branches. The
//   indices and their order are the same as those of top_k_radix_cuda: the keys above the k-th first, then the first
//   rank keys equal to it, each in column order.
// LISTS (one row): a pick is stored as its n_list values of list, and n_tail values of tail follow the last one.
template<int BLOCK_SIZE, int NPER, bool LISTS = false>
static __global__ void __launch_bounds__(BLOCK_SIZE, 1) top_k_radix_wide(
        const float * __restrict__ src,
        int * __restrict__ dst,
        int ncols,
        int k,
        const int * __restrict__ list,
        int n_list,
        const int * __restrict__ tail,
        int n_tail) {
    constexpr int RADIX_BITS      = 11;
    constexpr int NBINS           = 1 << RADIX_BITS;
    constexpr int BINS_PER_THREAD = NBINS / BLOCK_SIZE;
    constexpr int NWARPS          = BLOCK_SIZE / WARP_SIZE;
    constexpr int NPASSES         = (32 + RADIX_BITS - 1) / RADIX_BITS;
    static_assert(NBINS % BLOCK_SIZE == 0, "NBINS must be a multiple of BLOCK_SIZE");
    static_assert(NWARPS <= WARP_SIZE, "one warp holds the sums of all warps");
    static_assert(NPER % 4 == 0, "the keys are read 4 at a time");
    static_assert(BLOCK_SIZE*NPER < 65536, "the counts of the output scan have 16 bits");

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const float * row_src = src + (size_t) blockIdx.x * ncols;
    int * row_dst = dst + (size_t) blockIdx.x * k;

    // a key that is not counted adds to the word of its lane after the bins, so the atomics need no branch
    __shared__ int histogram[NBINS + WARP_SIZE];
    __shared__ int warp_sums[NWARPS];
    __shared__ uint32_t sel_prefix;
    __shared__ int sel_rank;

    // this thread holds the columns [col0, col0 + n); warps with no columns skip the key loops
    const int col0 = tid*NPER;
    const int n    = max(0, min(NPER, ncols - col0));
    uint32_t key[NPER];
    if (n == NPER && (uintptr_t) (row_src + col0) % 16 == 0) {
#pragma unroll
        for (int i = 0; i < NPER; i += 4) {
            const float4 v = *(const float4 *) (row_src + col0 + i);
            key[i + 0] = top_k_float_to_ordered(v.x);
            key[i + 1] = top_k_float_to_ordered(v.y);
            key[i + 2] = top_k_float_to_ordered(v.z);
            key[i + 3] = top_k_float_to_ordered(v.w);
        }
    } else {
#pragma unroll
        for (int i = 0; i < NPER; ++i) {
            key[i] = i < n ? top_k_float_to_ordered(row_src[col0 + i]) : 0;
        }
    }

    uint32_t prefix      = 0;
    uint32_t prefix_mask = 0;
    int      rank        = k;
#pragma unroll 1
    for (int pass = 0; pass < NPASSES; ++pass) {
        // when RADIX_BITS does not divide 32, the last digit overlaps bits the prefix already holds, which is harmless
        const int shift = max(32 - (pass + 1)*RADIX_BITS, 0);
#pragma unroll
        for (int j = 0; j < BINS_PER_THREAD; ++j) {
            histogram[j*BLOCK_SIZE + tid] = 0;
        }
        __syncthreads();
        if (n > 0) {
#pragma unroll
            for (int i = 0; i < NPER; ++i) {
                const bool counted = i < n && (key[i] & prefix_mask) == prefix;
                atomicAdd(&histogram[counted ? (int) ((key[i] >> shift) & (NBINS - 1)) : NBINS + lane], 1);
            }
        }
        __syncthreads();

        // thread tid owns a contiguous run of bins; ge counts the keys in its run and every run above it
        int h[BINS_PER_THREAD];
        int own = 0;
#pragma unroll
        for (int j = 0; j < BINS_PER_THREAD; ++j) {
            h[j] = histogram[tid*BINS_PER_THREAD + j];
            own += h[j];
        }
        int ge = own;
#pragma unroll
        for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
            const int y = __shfl_down_sync(0xFFFFFFFF, ge, offset, WARP_SIZE);
            ge += lane + offset < WARP_SIZE ? y : 0;
        }
        if (lane == 0) {
            warp_sums[warp] = ge;
        }
        __syncthreads();
        // add the keys of the warps above: a suffix sum over the warp sums, one per lane
        {
            const int ws = lane < NWARPS ? warp_sums[lane] : 0;
            int sfx = ws;
#pragma unroll
            for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
                const int y = __shfl_down_sync(0xFFFFFFFF, sfx, offset, WARP_SIZE);
                sfx += lane + offset < WARP_SIZE ? y : 0;
            }
            ge += __shfl_sync(0xFFFFFFFF, sfx - ws, warp, WARP_SIZE);
        }

        // exactly one run holds the key of the wanted rank; in that run, the highest bins first
        if (ge - own < rank && rank <= ge) {
            int  r     = rank - (ge - own);
            int  sel   = 0;
            bool found = false;
#pragma unroll
            for (int j = BINS_PER_THREAD - 1; j >= 0; --j) {
                if (!found) {
                    if (r <= h[j]) {
                        sel   = j;
                        found = true;
                    } else {
                        r -= h[j];
                    }
                }
            }
            sel_prefix = prefix | (uint32_t) (tid*BINS_PER_THREAD + sel) << shift;
            sel_rank   = r;
        }
        __syncthreads();
        prefix       = sel_prefix;
        rank         = sel_rank;
        prefix_mask |= (uint32_t) (NBINS - 1) << shift;
    }

    // prefix is now the k-th key and rank the number of keys equal to it that are taken
    int greater = 0;
    int equal   = 0;
    if (n > 0) {
#pragma unroll
        for (int i = 0; i < NPER; ++i) {
            greater += i < n && key[i] >  prefix;
            equal   += i < n && key[i] == prefix;
        }
    }
    // the place of this thread: an exclusive scan of greater | equal << 16 over the block
    int pos;
    {
        const int v = greater | equal << 16;
        int x = v;
#pragma unroll
        for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
            const int y = __shfl_up_sync(0xFFFFFFFF, x, offset, WARP_SIZE);
            x += lane >= offset ? y : 0;
        }
        if (lane == WARP_SIZE - 1) {
            warp_sums[warp] = x;
        }
        __syncthreads();
        const int ws = lane < NWARPS ? warp_sums[lane] : 0;
        int wx = ws;
#pragma unroll
        for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
            const int y = __shfl_up_sync(0xFFFFFFFF, wx, offset, WARP_SIZE);
            wx += lane >= offset ? y : 0;
        }
        pos = __shfl_sync(0xFFFFFFFF, wx - ws, warp, WARP_SIZE) + x - v;
    }
    if (n > 0) {
        int n_greater = pos & 0xFFFF;
        int n_equal   = pos >> 16;
#pragma unroll
        for (int i = 0; i < NPER; ++i) {
            const bool g = i < n && key[i] >  prefix;
            const bool e = i < n && key[i] == prefix;
            if (g || (e && n_equal < rank)) {
                const int place = g ? n_greater : k - rank + n_equal;
                if constexpr (LISTS) {
                    for (int j = 0; j < n_list; ++j) {
                        row_dst[place*n_list + j] = list[(col0 + i)*n_list + j];
                    }
                } else {
                    row_dst[place] = col0 + i;
                }
            }
            n_greater += g;
            n_equal   += e;
        }
    }
    if constexpr (LISTS) {
        for (int j = tid; j < n_tail; j += BLOCK_SIZE) {
            row_dst[k*n_list + j] = tail[j];
        }
    }
}

// false: not taken
template <bool LISTS = false>
static bool top_k_radix_wide_cuda(const float * src, int * dst, int ncols, int nrows, int k, cudaStream_t stream,
        const int * list = nullptr, int n_list = 0, const int * tail = nullptr, int n_tail = 0) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    // not measured there
    GGML_UNUSED_VARS(src, dst, ncols, nrows, k, stream, list, n_list, tail, n_tail);
    return false;
#else
    constexpr int BLOCK_SIZE = 1024;
    constexpr int MAX_NPER   = 32;
    // GGML_CUDA_TOPK_WIDE=0 turns it off
    static const bool disabled = [] {
        const char * env = getenv("GGML_CUDA_TOPK_WIDE");
        return env != nullptr && atoi(env) == 0;
    }();
    // many rows of up to 2048 keys pack tighter into the blocks of 256 threads of top_k_radix_small
    if (disabled || ncols <= 1024 || ncols > BLOCK_SIZE*MAX_NPER || (ncols <= 2048 && nrows > 256)) {
        return false;
    }
    const int nper = (ncols + BLOCK_SIZE - 1) / BLOCK_SIZE;
    auto launch = [&](auto kernel) {
        kernel<<<nrows, BLOCK_SIZE, 0, stream>>>(src, dst, ncols, k, list, n_list, tail, n_tail);
    };
    if (nper <= 4) {
        launch(top_k_radix_wide<BLOCK_SIZE, 4, LISTS>);
    } else if (nper <= 8) {
        launch(top_k_radix_wide<BLOCK_SIZE, 8, LISTS>);
    } else if (nper <= 12) {
        launch(top_k_radix_wide<BLOCK_SIZE, 12, LISTS>);
    } else if (nper <= 16) {
        launch(top_k_radix_wide<BLOCK_SIZE, 16, LISTS>);
    } else if (nper <= 24) {
        launch(top_k_radix_wide<BLOCK_SIZE, 24, LISTS>);
    } else {
        launch(top_k_radix_wide<BLOCK_SIZE, 32, LISTS>);
    }
    return true;
#endif
}

// Two launches for long rows with a small k (the backend sampler over the vocab). STAGE 1: block b of a row takes the
//   top k of its chunk of columns, as keys and columns in column order. The top k of the row are in the union of these,
//   and the chunks are in column order too, so STAGE 2 selects over the candidates of the row in one block and writes
//   the same indices in the same order as top_k_radix_cuda: the keys above the k-th first, then the first rank keys
//   equal to it, each in column order.
static __host__ __device__ __forceinline__ int n_blocks_stage1(const int ncols, const int chunk) {
    return (ncols + chunk - 1) / chunk;
}

template<int BLOCK_SIZE, int NPER, bool STAGE2>
static __global__ void top_k_two_stage(
        const float * __restrict__ src,
        uint32_t * __restrict__ cand_key,
        int * __restrict__ cand_col,
        int * __restrict__ dst,
        int ncols,
        int chunk,
        int k) {
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    static_assert(NBINS == BLOCK_SIZE, "one bin per thread");

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int row  = blockIdx.y;

    __shared__ int histogram[NBINS];
    __shared__ int warp_sums[BLOCK_SIZE / WARP_SIZE];
    __shared__ uint32_t sel_prefix;
    __shared__ int sel_rank;

    // STAGE 1: columns [col0, col0 + n) of the row; STAGE 2: the k candidates of each chunk of the row
    int n;
    int col0 = 0;
    uint32_t key[NPER];
    if constexpr (STAGE2) {
        n = n_blocks_stage1(ncols, chunk) * k;
        const uint32_t * row_key = cand_key + (size_t) row * n;
#pragma unroll
        for (int i = 0; i < NPER; ++i) {
            const int c = i*BLOCK_SIZE + tid;
            key[i] = c < n ? row_key[c] : 0;
        }
    } else {
        col0 = blockIdx.x * chunk;
        n = min(chunk, ncols - col0);
        const float * row_src = src + (size_t) row * ncols + col0;
#pragma unroll
        for (int i = 0; i < NPER; ++i) {
            const int c = i*BLOCK_SIZE + tid;
            key[i] = c < n ? top_k_float_to_ordered(row_src[c]) : 0;
        }
    }

    uint32_t prefix = 0;
    uint32_t prefix_mask = 0;
    int rank = k;
    for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
        histogram[tid] = 0;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < NPER; ++i) {
            if (i*BLOCK_SIZE + tid < n && (key[i] & prefix_mask) == prefix) {
                atomicAdd(&histogram[(key[i] >> shift) & (NBINS - 1)], 1);
            }
        }
        __syncthreads();

        const int own = histogram[tid];
        int ge = own;
#pragma unroll
        for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
            const int y = __shfl_down_sync(0xffffffff, ge, offset);
            ge += lane + offset < WARP_SIZE ? y : 0;
        }
        if (lane == 0) {
            warp_sums[warp] = ge;
        }
        __syncthreads();
#pragma unroll
        for (int w = 0; w < BLOCK_SIZE / WARP_SIZE; ++w) {
            ge += w > warp ? warp_sums[w] : 0;
        }
        if (ge - own < rank && rank <= ge) {
            sel_prefix = prefix | (uint32_t) tid << shift;
            sel_rank   = rank - (ge - own);
        }
        __syncthreads();
        prefix       = sel_prefix;
        rank         = sel_rank;
        prefix_mask |= (uint32_t) (NBINS - 1) << shift;
    }

    int n_greater = 0;
    int n_equal   = 0;
    const size_t cand_offset = ((size_t) row * n_blocks_stage1(ncols, chunk) + (STAGE2 ? 0 : blockIdx.x)) * k;
#pragma unroll
    for (int i = 0; i < NPER; ++i) {
        const int  c       = i*BLOCK_SIZE + tid;
        const bool valid   = c < n;
        const bool greater = valid && key[i] > prefix;
        const bool equal   = valid && key[i] == prefix;

        int total;
        const int pos = top_k_block_exclusive_scan<BLOCK_SIZE>((int) greater | (int) equal << 16, total, warp_sums);
        const bool taken = equal && n_equal + (pos >> 16) < rank;
        if constexpr (STAGE2) {
            int * row_dst = dst + (size_t) row * k;
            if (greater) {
                row_dst[n_greater + (pos & 0xFFFF)] = cand_col[cand_offset + c];
            }
            if (taken) {
                row_dst[k - rank + n_equal + (pos >> 16)] = cand_col[cand_offset + c];
            }
        } else if (greater || taken) {
            // the candidates of the chunk in column order
            const int out = n_greater + (pos & 0xFFFF) + min(n_equal + (pos >> 16), rank);
            cand_key[cand_offset + out] = key[i];
            cand_col[cand_offset + out] = col0 + c;
        }
        n_greater += total & 0xFFFF;
        n_equal   += total >> 16;
    }
}

// false: the row does not fit, use top_k_radix_cuda
static bool top_k_two_stage_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int NPER = 16;
    static const bool disabled = [] {
        const char * env = getenv("GGML_CUDA_TOPK_TWO_STAGE");
        return env != nullptr && atoi(env) == 0;
    }();
    const int max_n = BLOCK_SIZE*NPER;
    if (disabled || nrows > 64 || ncols <= max_n) {
        return false;
    }
    const int n_blocks = (ncols + max_n - 1) / max_n;
    const int chunk    = (ncols + n_blocks - 1) / n_blocks;
    // every chunk must give k candidates, and the candidates of a row must fit one block
    if (n_blocks_stage1(ncols, chunk) != n_blocks || ncols - (n_blocks - 1)*chunk < k || n_blocks*k > max_n) {
        return false;
    }
    ggml_cuda_pool_alloc<uint32_t> cand_key(pool, (size_t) nrows * n_blocks * k);
    ggml_cuda_pool_alloc<int>      cand_col(pool, (size_t) nrows * n_blocks * k);
    top_k_two_stage<BLOCK_SIZE, NPER, false><<<dim3(n_blocks, nrows), BLOCK_SIZE, 0, stream>>>(
        src, cand_key.get(), cand_col.get(), nullptr, ncols, chunk, k);
    top_k_two_stage<BLOCK_SIZE, NPER, true><<<dim3(1, nrows), BLOCK_SIZE, 0, stream>>>(
        nullptr, cand_key.get(), cand_col.get(), dst, ncols, chunk, k);
    return true;
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int nrows, int k, cudaStream_t stream) {
    // up to 16384 keys one block beats the two launches of a small k too
    if (ncols <= 16384 && top_k_radix_wide_cuda(src, dst, ncols, nrows, k, stream)) {
        return;
    }
    if (top_k_two_stage_cuda(pool, src, dst, ncols, nrows, k, stream)) {
        return;
    }
    if (top_k_radix_wide_cuda(src, dst, ncols, nrows, k, stream)) {
        return;
    }
    // 11-bit digits need 3 passes instead of 4, but the select block reads 8x the bins per histogram block,
    //   so cap the histogram blocks at 16 and take them only for a few rows (decode). Past 64k columns the
    //   16 blocks get too long and 8-bit digits over 64 blocks are faster.
    const int blocks_per_row_11 = std::min((ncols + 1023) / 1024, 16);
    if (ncols <= 65536 && (int64_t) nrows * blocks_per_row_11 <= 256) {
        top_k_radix_cuda_impl<11>(pool, src, dst, ncols, nrows, k, blocks_per_row_11, stream);
    } else {
        const int blocks_per_row = std::min((ncols + 1023) / 1024, 64);
        top_k_radix_cuda_impl<8>(pool, src, dst, ncols, nrows, k, blocks_per_row, stream);
    }
}


static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

bool ggml_cuda_op_top_k_list(ggml_backend_cuda_context & ctx, const ggml_tensor * top_k, const ggml_tensor * list, const ggml_tensor * tail, ggml_tensor * dst) {
#if defined(GGML_CUDA_USE_CUB) && !defined(CUB_TOP_K_AVAILABLE)
    const ggml_tensor * src = top_k->src[0];
    GGML_ASSERT(src->type == GGML_TYPE_F32 && ggml_is_contiguous(src) && ggml_nrows(src) == 1);
    GGML_ASSERT(ggml_nelements(dst) == top_k->ne[0]*list->ne[0] + ggml_nelements(tail));
    const bool ok = top_k_radix_wide_cuda<true>((const float *) src->data, (int *) dst->data, src->ne[0], 1, top_k->ne[0], ctx.stream(),
        (const int *) list->data, list->ne[0], (const int *) tail->data, ggml_nelements(tail));
    CUDA_CHECK(cudaGetLastError());
    return ok;
#else
    GGML_UNUSED_VARS(ctx, top_k, list, tail, dst);
    return false;
#endif
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#if defined(GGML_CUDA_USE_CUB) && !defined(CUB_TOP_K_AVAILABLE)
    // above 4096 CUB falls back to a multi-pass sort of the whole row just to keep k elements
    if (ncols > 4096) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }
    // up to 4096 keys a row fits one block, so the select is a single launch: on a V100 2-6x the argsort for one
    //   row and 10x for a thousand rows of 1024. Only many rows of a few keys pack tighter into the bitonic sort below.
    // rows of 1025 to 4096 keys take one block of 1024 threads, see top_k_radix_wide
    if (top_k_radix_wide_cuda(src0_d, dst_d, ncols, nrows, k, stream)) {
        return;
    }
    if (ncols > 64 || nrows <= 64) {
        top_k_radix_small_cuda(src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }
#endif // defined(GGML_CUDA_USE_CUB) && !defined(CUB_TOP_K_AVAILABLE)

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
