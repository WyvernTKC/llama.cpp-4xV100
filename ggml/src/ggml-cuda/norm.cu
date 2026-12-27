#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "norm.cuh"
#include "allreduce-p2p.cuh"
#include "block-sync.cuh"
#include "hc-sums.cuh"
#include "spin.cuh"
#include "unary.cuh"
#include "dsv4-hc.cuh"
#include <cstdint>

GGML_CUDA_SPIN_SETTER(norm)

// with do_mul_add, also the MUL by a weight row w and the ADD of a bias row b of a layer norm, each rounded as the op
//   apart (see norm_mul_add_f32 for rows narrower than 1024)
template <int block_size, bool do_mul_add = false>
static __global__ void norm_f32(
        const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps,
        const float * w = nullptr, const float * b = nullptr) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float2 s_sum2[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float2 mean_var = make_float2(0.0f, 0.0f);

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                mean_var.x += xi;
                mean_var.y += xi * xi;
            }

            // sum up partial sums
            mean_var = block_reduce<block_reduce_method::SUM, block_size>(mean_var, s_sum2);

            const float mean = mean_var.x / ncols;
            const float var = mean_var.y / ncols - mean * mean;
            const float inv_std = rsqrtf(var + eps);

            for (int col = tid; col < ncols; col += block_size) {
                const float v = (xc[col] - mean) * inv_std;
                if constexpr (do_mul_add) {
                    dstc[col] = __fadd_rn(__fmul_rn(v, w[col]), b[col]);
                } else {
                    dstc[col] = v;
                }
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum2 across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

// norm_f32 of one warp, then the MUL by a weight row and the ADD of a bias row (a layer norm with both), each rounded
//   as the op apart. A thread writes only the columns it read, so dst may sit exactly on x.
static __global__ void norm_mul_add_f32(
        const float * x, const float * w, const float * b, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    ggml_cuda_pdl_sync();

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float2 mean_var = make_float2(0.0f, 0.0f);

            for (int col = tid; col < ncols; col += WARP_SIZE) {
                const float xi = xc[col];
                mean_var.x += xi;
                mean_var.y += xi * xi;
            }

            mean_var = block_reduce<block_reduce_method::SUM, WARP_SIZE>(mean_var, (float2 *) nullptr);

            const float mean = mean_var.x / ncols;
            const float var = mean_var.y / ncols - mean * mean;
            const float inv_std = rsqrtf(var + eps);

            for (int col = tid; col < ncols; col += WARP_SIZE) {
                const float v = (xc[col] - mean) * inv_std;
                dstc[col] = __fadd_rn(__fmul_rn(v, w[col]), b[col]);
            }
        }
    }
}

template <int block_size>
static __global__ void __launch_bounds__(block_size, 1) group_norm_f32(const float * x, float * dst, const int group_size, const int ne_elements, const float eps) {
    // blockIdx.x: num_groups idx
    // threadIdx.x: block_size idx
    const int start =     blockIdx.x*group_size + threadIdx.x;
    const int end   = min(blockIdx.x*group_size + group_size,  ne_elements);

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        const float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum + 32);

    const float variance = tmp / group_size;
    const float scale = rsqrtf(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

// With cols_per_thread > 0 a thread holds its columns of the row in registers and issues every load before the first
//   use: a decode row is one block on one SM, and the column loop waits on each of its loads in turn (1.7x the time at
//   5120 columns). A thread sums its columns in the same order either way, so the result does not change.
// grid.y and grid.z are clamped to 65535 (#28175): only the column loop (cols_per_thread 0) walks the channels and
//   samples past them, and the launchers take it whenever the grid is clamped, so the register path keeps one (row,
//   channel, sample) per block. nchannels and nsamples sit in the padding after ncols and eps: every other parameter
//   keeps its offset and the parameter block its size.
template <int block_size, bool do_multiply = false, bool do_add = false, bool do_scale = false, int cols_per_thread = 0>
static __global__ void __launch_bounds__(block_size) rms_norm_f32(const float * x,
                                    float *       dst,
                                    const int     ncols,
                                    const int     nchannels,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const int     nsamples,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float   scale_out            = 1.0f) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_add, "fusing scale is not supported with adding");

    extern __shared__ float s_sum[];

    if constexpr (cols_per_thread > 0) {
        // one (row, channel, sample) per block: the launchers never clamp the grid of this path
        const int nchannels_grid = gridDim.y; // == nchannels
        const int channel        = blockIdx.y;
        const int sample         = blockIdx.z;

        x   += sample*stride_sample + channel*stride_channel + row*stride_row;
        dst += ((sample*nchannels_grid + channel)*nrows + row)*ncols;

        if constexpr (do_multiply) {
            const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
            const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
            const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
            mul += mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
        }

        if constexpr (do_add) {
            const int add_row     = fastmodulo(row, add_nrows_packed);
            const int add_channel = fastmodulo(channel, add_nchannels_packed);
            const int add_sample  = fastmodulo(sample, add_nsamples_packed);
            add += add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
        }

        float tmp = 0.0f; // partial sum for thread in warp

        ggml_cuda_pdl_sync();
        float xv[cols_per_thread];
        [[maybe_unused]] float mv[cols_per_thread];
        [[maybe_unused]] float av[cols_per_thread];
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            const int col = tid + i*block_size;
            xv[i] = col < ncols ? x[col] : 0.0f;
        }
        if constexpr (do_multiply) {
#pragma unroll
            for (int i = 0; i < cols_per_thread; ++i) {
                const int col = tid + i*block_size;
                mv[i] = col < ncols ? mul[fastmodulo(col, mul_ncols_packed)] : 0.0f;
                if constexpr (do_add) {
                    av[i] = col < ncols ? add[fastmodulo(col, add_ncols_packed)] : 0.0f;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            if (tid + i*block_size < ncols) {
                tmp += xv[i] * xv[i];
            }
        }

        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

        const float mean = tmp / ncols;
        const float scale = rsqrtf(mean + eps);

#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            const int col = tid + i*block_size;
            if (col >= ncols) {
                continue;
            }
            if constexpr (do_multiply && do_add) {
                dst[col] = scale * xv[i] * mv[i] + av[i];
            } else if constexpr (do_multiply && do_scale) {
                dst[col] = (scale_out * (scale * xv[i])) * mv[i];
            } else if constexpr (do_multiply) {
                dst[col] = scale * xv[i] * mv[i];
            } else if constexpr (do_scale) {
                dst[col] = scale_out * (scale * xv[i]);
            } else {
                dst[col] = scale * xv[i];
            }
        }
    } else {
        ggml_cuda_pdl_sync();

        // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
        for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
            for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
                const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
                float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

                [[maybe_unused]] const float * mulc = nullptr;
                if constexpr (do_multiply) {
                    const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
                    const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
                    const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
                    mulc = mul + mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
                }

                [[maybe_unused]] const float * addc = nullptr;
                if constexpr (do_add) {
                    const int add_row     = fastmodulo(row, add_nrows_packed);
                    const int add_channel = fastmodulo(channel, add_nchannels_packed);
                    const int add_sample  = fastmodulo(sample, add_nsamples_packed);
                    addc = add + add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
                }

                float tmp = 0.0f; // partial sum for thread in warp

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = xc[col];
                    tmp += xi * xi;
                }

                // sum up partial sums
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

                const float mean  = tmp / ncols;
                const float scale = rsqrtf(mean + eps);

                for (int col = tid; col < ncols; col += block_size) {
                    if constexpr (do_multiply && do_add) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        const int add_col = fastmodulo(col, add_ncols_packed);
                        dstc[col]         = scale * xc[col] * mulc[mul_col] + addc[add_col];
                    } else if constexpr (do_multiply && do_scale) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        dstc[col]         = (scale_out * (scale * xc[col])) * mulc[mul_col];
                    } else if constexpr (do_multiply) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        dstc[col]         = scale * xc[col] * mulc[mul_col];
                    } else if constexpr (do_scale) {
                        dstc[col] = scale_out * (scale * xc[col]);
                    } else {
                        dstc[col] = scale * xc[col];
                    }
                }

                if constexpr (block_size > WARP_SIZE) {
                    // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                    __syncthreads();
                }
            }
        }
    }
}

// rms_norm_f32<block_size, true, false, false, cols_per_thread> (dst = rms_norm(x) * mul, contiguous) that also writes the
//   q8_1 copy of dst for the MMVQ matmul that reads all of it, one row after the other: a warp holds 32 consecutive
//   columns of a register slot and quantizes them as one q8_1 block. The reduction and products are rms_norm_f32's and
//   the quantization quantize_q8_1's, so both outputs are those of the ops apart. ncols % 32 == 0, so a warp is in the
//   row or past it as a whole. The grouped norm of qwen4exp's hyper-connections, hc rows read as one by their matmul.
//   One row may end short of the matmul's padded length: the columns up to ncols_padded (a multiple of 32 within the
//   block's slots) get zero blocks, as quantize_q8_1 writes them.
template <int block_size, int cols_per_thread>
static __global__ void __launch_bounds__(block_size) rms_norm_mul_q8_f32(const float * x, float * dst, const int ncols,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps,
        const float * mul, const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const uint3 mul_ncols_packed, const uint3 mul_nrows_packed, const uint3 mul_nchannels_packed,
        const uint3 mul_nsamples_packed, block_q8_1 * q8_dst, const int ncols_padded) {
    ggml_cuda_pdl_lc();
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row     = blockIdx.x;
    const int channel = blockIdx.y;
    const int sample  = blockIdx.z;
    const int tid     = threadIdx.x;

    const int64_t row_flat = (int64_t(sample)*nchannels + channel)*nrows + row;
    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += row_flat*ncols;
    block_q8_1 * q8 = q8_dst + row_flat*(ncols/QK8_1);

    const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
    const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
    const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
    mul += mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;

    float tmp = 0.0f;
    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();
    float xv[cols_per_thread];
    float mv[cols_per_thread];
#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        const int col = tid + i*block_size;
        xv[i] = col < ncols ? x[col] : 0.0f;
    }
#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        const int col = tid + i*block_size;
        mv[i] = col < ncols ? mul[fastmodulo(col, mul_ncols_packed)] : 0.0f;
    }
#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        if (tid + i*block_size < ncols) {
            tmp += xv[i] * xv[i];
        }
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        const int col = tid + i*block_size;
        if (col >= ncols) {
            if (col < ncols_padded) {
                quantize_q8_1_lane(0.0f, q8 + col/QK8_1, col % QK8_1);
            }
            continue;
        }
        const float v = scale * xv[i] * mv[i];
        dst[col] = v;
        quantize_q8_1_lane(v, q8 + col/QK8_1, col % QK8_1);
    }
}

// An identity-comb hyper-connection combine and the grouped norm the next block takes of it (qwen4exp: DSV4_HC_POST,
//   gated, then RMS_NORM -> MUL of each stream): y = x * p + r of one stream row is written for the next combine, then
//   reduced and scaled like rms_norm_mul_q8_f32, optionally with the q8_1 copy. Block (stream, token); y, dst and the
//   weights are contiguous rows. Every value is that of the ops apart.
// sync: the outputs may sit on any input but the weights (ggml-alloc gives a dead input's memory to the norm), so every
//   block reads its inputs before any block stores (flags, see ggml_cuda_block_sync)
template <int block_size, int cols_per_thread, bool gated, bool q8, bool sync>
static __global__ void __launch_bounds__(block_size) dsv4_hc_post_rms_norm_mul_f32(
        const float * x, const float * residual, const float * post, float * y, float * dst, const float * w,
        const int ncols, const int hc, const int64_t sx1, const int64_t sr1, const int64_t sr2, const int64_t sp0,
        const int64_t sp1, const float ps_in, const float pb_in, const float ps_out, const float pb_out, const float eps,
        const int64_t w_stride_stream, block_q8_1 * q8_dst, unsigned int * flags) {
    ggml_cuda_pdl_lc();
    const int s   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;

    const int64_t row_flat = (int64_t) t*hc + s;
    x        += t*sx1;
    residual += s*sr1 + t*sr2;
    y        += row_flat*ncols;
    dst      += row_flat*ncols;
    w        += s*w_stride_stream;

    float tmp = 0.0f;
    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();
    const float p = dsv4_hc_post_weight<gated>(post[s*sp0 + t*sp1], ps_in, pb_in, ps_out, pb_out);
    float yv[cols_per_thread];
    float wv[cols_per_thread];
#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        const int col = tid + i*block_size;
        yv[i] = col < ncols ? dsv4_hc_post_identity(x[col], p, residual[col]) : 0.0f;
    }
#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        const int col = tid + i*block_size;
        wv[i] = col < ncols ? w[col] : 0.0f;
    }
    if constexpr (sync) {
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            if (tid + i*block_size < ncols) {
                tmp += yv[i] * yv[i];
            }
        }
        ggml_cuda_block_sync(flags, gridDim.x*gridDim.y);
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            const int col = tid + i*block_size;
            if (col < ncols) {
                y[col] = yv[i];
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            const int col = tid + i*block_size;
            if (col < ncols) {
                y[col] = yv[i];
                tmp += yv[i] * yv[i];
            }
        }
        GGML_UNUSED(flags);
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    [[maybe_unused]] block_q8_1 * q8_row = q8 ? q8_dst + row_flat*(ncols/QK8_1) : nullptr;
#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        const int col = tid + i*block_size;
        if (col >= ncols) {
            continue;
        }
        const float v = scale * yv[i] * wv[i];
        dst[col] = v;
        if constexpr (q8) {
            quantize_q8_1_lane(v, q8_row + col/QK8_1, col % QK8_1);
        }
    }
}

// sum = a + b and dst = rms_norm(sum) * mul in one pass: a residual add and the norm that follows it, which also
//   leaves the sum for the next residual. It reduces exactly like rms_norm_f32 with the same block size, so both
//   results are those of the three ops apart. a, b, sum and dst are contiguous. cols_per_thread as in rms_norm_f32.
//   With gated, sum = (a + c * sigmoid(g[row])) + b: the sigmoid-gated shared expert c of a MoE layer is added to its
//   routed output a before the residual b, rounded like the SIGMOID, MUL and ADDs apart.
template <int block_size, int cols_per_thread = 0, bool gated = false>
static __global__ void __launch_bounds__(block_size) rms_norm_pre_add_f32(const float * a, const float * b, float * sum, float * dst, const int ncols,
                                            const float eps, const float * mul, const int64_t mul_stride_row,
                                            const int64_t mul_stride_channel, const int64_t mul_stride_sample,
                                            const uint3 mul_ncols_packed, const uint3 mul_nrows_packed,
                                            const uint3 mul_nchannels_packed, const uint3 mul_nsamples_packed,
                                            const float * c = nullptr, const float * g = nullptr,
                                            block_q8_1 * q8_dst = nullptr, const int nq8 = 0, unsigned int * flags = nullptr) {
    ggml_cuda_pdl_lc();
    // With q8_dst there is one row, and block 1 + i writes the q8_1 copy of the columns in register slot i of block 0
    //   (one block of 32 per warp). It repeats block 0's reduction, in the same order, so it gets the same values. The
    //   outputs may sit on the inputs: with flags, block 0 writes nothing before every other block has read them.
    const bool emitter = q8_dst != nullptr && blockIdx.x > 0;
    const int nrows     = q8_dst != nullptr ? 1 : gridDim.x;
    const int nchannels = gridDim.y;

    const int row     = q8_dst != nullptr ? 0 : blockIdx.x;
    const int channel = blockIdx.y;
    const int sample  = blockIdx.z;
    const int tid     = threadIdx.x;

    const int64_t row_flat = (int64_t(sample)*nchannels + channel)*nrows + row;
    const int64_t offset   = row_flat*ncols;
    a   += offset;
    b   += offset;
    sum += offset;
    dst += offset;
    if constexpr (gated) {
        c += offset;
    }

    const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
    const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
    const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
    mul += mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;

    float tmp = 0.0f;
    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();
    [[maybe_unused]] float gate = 0.0f;
    if constexpr (gated) {
        gate = ggml_cuda_op_sigmoid_single(g[row_flat]);
    }
    const auto x_at = [&](const int col) {
        if constexpr (gated) {
            return (a[col] + __fmul_rn(c[col], gate)) + b[col];
        } else {
            return a[col] + b[col];
        }
    };

    if constexpr (cols_per_thread > 0) {
        float xv[cols_per_thread];
        float mv[cols_per_thread];
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            const int col = tid + i*block_size;
            xv[i] = col < ncols ? x_at(col) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            const int col = tid + i*block_size;
            mv[i] = col < ncols ? mul[fastmodulo(col, mul_ncols_packed)] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            const int col = tid + i*block_size;
            if (col < ncols) {
                tmp += xv[i] * xv[i];
            }
        }

        // the inputs have been read (tmp used them): tell block 0
        if (emitter && flags != nullptr) {
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                atomicAdd(flags, 1u);
            }
        }

        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

        const float mean  = tmp / ncols;
        const float scale = rsqrtf(mean + eps);

        if (emitter) {
            // the slot of this block, the padding blocks of the q8_1 row included (zeros)
            const int slot = blockIdx.x - 1;
            const int ib   = slot*(block_size/WARP_SIZE) + tid/WARP_SIZE;
            float v = 0.0f;
#pragma unroll
            for (int i = 0; i < cols_per_thread; ++i) {
                if (i == slot && tid + i*block_size < ncols) {
                    v = scale * xv[i] * mv[i];
                }
            }
            if (ib < nq8) {
                quantize_q8_1_lane(v, q8_dst + ib, tid % WARP_SIZE);
            }
            return;
        }

        // the other blocks have read the inputs, which the outputs may sit on; lower the flag for the next launch
        if (q8_dst != nullptr && flags != nullptr) {
            if (tid == 0) {
                if (!ggml_cuda_spin_until([&]() { return atomicAdd(flags, 0u) >= gridDim.x - 1; })) {
                    ggml_cuda_spin_trap(GGML_CUDA_SPIN_SITE_NORM_Q8, -1, GGML_CUDA_SPIN_PEER_BLOCKS);
                }
                atomicExch(flags, 0u);
            }
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            const int col = tid + i*block_size;
            if (col < ncols) {
                sum[col] = xv[i];
                dst[col] = scale * xv[i] * mv[i];
            }
        }
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = x_at(col);
            sum[col] = xi;
            tmp += xi * xi;
        }

        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

        const float mean  = tmp / ncols;
        const float scale = rsqrtf(mean + eps);

        for (int col = tid; col < ncols; col += block_size) {
            const int mul_col = fastmodulo(col, mul_ncols_packed);
            dst[col] = scale * sum[col] * mul[mul_col];
        }
    }
}

// rms_norm_pre_add_f32 of one row (cols_per_thread > 0) whose all-reduced input is polled from the LL lines of a fold
//   (ggml_cuda_ar_fold_sum), not read: x = (sum over the ranks) + b, the sum being that of the LL kernels and x that of
//   rms_norm_pre_add_f32. Block 0 moves the call's sequence numbers on once the q8_1 blocks have polled their lines
//   (flags), and writes the sum into t if t.
template <int block_size, int cols_per_thread>
static __global__ void __launch_bounds__(block_size) rms_norm_pre_add_ar_f32(const ggml_cuda_ar_fold_args ar, const float * b,
        float * sum, float * dst, float * t, const int ncols, const float eps, const float * mul, block_q8_1 * q8_dst,
        const int nq8, unsigned int * flags) {
    static_assert(cols_per_thread > 0, "one row in registers");
    ggml_cuda_pdl_lc();
    const bool emitter = q8_dst != nullptr && blockIdx.x > 0;
    const int  tid     = threadIdx.x;

    int64_t cols[cols_per_thread];
    bool    valid[cols_per_thread];
#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        cols[i]  = tid + i*block_size;
        valid[i] = cols[i] < ncols;
    }

    ggml_cuda_pdl_sync();
    float mv[cols_per_thread];
    float bv[cols_per_thread];
#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        mv[i] = valid[i] ? mul[cols[i]] : 0.0f;
        bv[i] = valid[i] ? b[cols[i]]   : 0.0f;
    }
    float sv[cols_per_thread];
    ggml_cuda_ar_fold_sum<cols_per_thread>(ar, cols, valid, sv, GGML_CUDA_SPIN_SITE_FOLD_NORM);

    float xv[cols_per_thread];
#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        xv[i] = valid[i] ? sv[i] + bv[i] : 0.0f;
    }
    float tmp = 0.0f;
#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        if (valid[i]) {
            tmp += xv[i] * xv[i];
        }
    }

    // the lines have been polled (tmp used them): tell block 0
    if (emitter) {
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            atomicAdd(flags, 1u);
        }
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    if (emitter) {
        const int slot = blockIdx.x - 1;
        const int ib   = slot*(block_size/WARP_SIZE) + tid/WARP_SIZE;
        float v = 0.0f;
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            if (i == slot && valid[i]) {
                v = scale * xv[i] * mv[i];
            }
        }
        if (ib < nq8) {
            quantize_q8_1_lane(v, q8_dst + ib, tid % WARP_SIZE);
        }
        return;
    }

    // every block has polled its lines and read b, which the outputs may sit on; lower the flag for the next launch
    if (q8_dst != nullptr) {
        if (tid == 0) {
            if (!ggml_cuda_spin_until([&]() { return atomicAdd(flags, 0u) >= gridDim.x - 1; })) {
                ggml_cuda_spin_trap(GGML_CUDA_SPIN_SITE_FOLD_NORM_Q8, -1, GGML_CUDA_SPIN_PEER_BLOCKS);
            }
            atomicExch(flags, 0u);
        }
        __syncthreads();
    }
    ggml_cuda_ar_fold_done(ar, ncols, tid);

#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        if (valid[i]) {
            if (t != nullptr) {
                t[cols[i]] = sv[i];
            }
            sum[cols[i]] = xv[i];
            dst[cols[i]] = scale * xv[i] * mv[i];
        }
    }
}

// The sum of a row split over the blocks of a launch (gridDim.x blocks of blockDim.x threads), in the order block_reduce
//   sums the row with one block of all those threads: the shuffle tree of each warp, then the tree over the warp sums in
//   warp order. Each warp stores its sum with the launch's tag in one 8-byte store per value (slots: one uint4 per warp
//   of the row), and lane l of every warp polls the slot of warp l until it holds the tag, so no block waits on a
//   counter. Every block must be resident at once.
static __device__ __forceinline__ void row_split_put(uint4 * slot, const float2 v, const unsigned int tag) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::
        "l"(slot), "r"(__float_as_uint(v.x)), "r"(tag), "r"(__float_as_uint(v.y)), "r"(tag) : "memory");
}

static __device__ __forceinline__ float2 row_split_get(const uint4 * slot, const unsigned int tag) {
    unsigned int x, tx, y, ty;
    if (!ggml_cuda_spin_until([&]() {
            asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" :
                "=r"(x), "=r"(tx), "=r"(y), "=r"(ty) : "l"(slot) : "memory");
            return tx == tag && ty == tag;
        })) {
        ggml_cuda_spin_trap(GGML_CUDA_SPIN_SITE_ROW_SPLIT, -1, GGML_CUDA_SPIN_PEER_BLOCKS);
    }
    return make_float2(__uint_as_float(x), __uint_as_float(y));
}

template <typename T>
static __device__ __forceinline__ T row_split_reduce(T val, uint4 * slots, const unsigned int tag, const int nwarps_row) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, float2>, "float or float2");
    val = warp_reduce_sum(val);
    const int lane = threadIdx.x % WARP_SIZE;
    if (lane == 0) {
        float2 v;
        if constexpr (std::is_same_v<T, float>) {
            v = make_float2(val, 0.0f);
        } else {
            v = val;
        }
        row_split_put(slots + (blockIdx.x*blockDim.x + threadIdx.x) / WARP_SIZE, v, tag);
    }
    val = T{};
    if (lane < nwarps_row) {
        const float2 v = row_split_get(slots + lane, tag);
        if constexpr (std::is_same_v<T, float>) {
            val = v.x;
        } else {
            val = v;
        }
    }
    return warp_reduce_sum(val);
}

// In block_flags: the epoch of row_split_reduce at ROW_SPLIT_EPOCH (a launch tags its sums with epoch + 1, and block 0
//   moves the epoch on once every block has stored its first sum, i.e. read the epoch), its slots from ROW_SPLIT_SLOTS
//   on: 32 uint4 for each of the (up to three) reductions of a launch.
#define ROW_SPLIT_EPOCH 4
#define ROW_SPLIT_SLOTS 8

// rms_norm_pre_add_ar_f32 of a row of the 1024-thread layout over nsplit blocks: each thread polls only the lines of the
//   columns it has in that layout and the sums of row_split_reduce keep its order, so the results are the same. Each warp
//   writes the q8_1 blocks of its own columns. Block 0 moves the sequence numbers on after its reduction, when every
//   block has polled its lines (its sums came after them). Every block must be resident at once.
// l2pf: first prefetch the weights of pf into L2, DRAM being idle while the lines come
template <int row_threads, int cols_per_thread, int nsplit, bool l2pf>
static __global__ void __launch_bounds__(row_threads/nsplit) rms_norm_pre_add_ar_split_f32(const ggml_cuda_ar_fold_args ar,
        const float * b, float * sum, float * dst, float * t, const int ncols, const float eps, const float * mul,
        block_q8_1 * q8_dst, const int nq8, unsigned int * flags,
        const std::conditional_t<l2pf, ggml_cuda_l2_prefetch_args, ggml_cuda_no_args> pf) {
    constexpr int block_size = row_threads/nsplit;
    constexpr int nwarps_row = row_threads/WARP_SIZE;
    ggml_cuda_pdl_lc();
    const int tid = blockIdx.x*block_size + threadIdx.x;

    uint4 * slots = (uint4 *) (flags + ROW_SPLIT_SLOTS);
    const unsigned int tag = *(volatile unsigned int *) (flags + ROW_SPLIT_EPOCH) + 1;

    int64_t cols[cols_per_thread];
    bool    valid[cols_per_thread];
#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        cols[i]  = tid + i*row_threads;
        valid[i] = cols[i] < ncols;
    }

    ggml_cuda_pdl_sync();
    float mv[cols_per_thread];
    float bv[cols_per_thread];
#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        mv[i] = valid[i] ? mul[cols[i]] : 0.0f;
        bv[i] = valid[i] ? b[cols[i]]   : 0.0f;
    }
    if constexpr (l2pf) {
        // prefetch.global.L2 fetches 64 bytes on Volta
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            for (int off = tid*64; off < pf.bytes[k]; off += nsplit*block_size*64) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(pf.ptr[k] + off));
            }
        }
    }
    float sv[cols_per_thread];
    ggml_cuda_ar_fold_sum<cols_per_thread>(ar, cols, valid, sv, GGML_CUDA_SPIN_SITE_FOLD_NORM_SPLIT);

    float xv[cols_per_thread];
#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        xv[i] = valid[i] ? sv[i] + bv[i] : 0.0f;
    }
    float tmp = 0.0f;
#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        if (valid[i]) {
            tmp += xv[i] * xv[i];
        }
    }
    tmp = row_split_reduce(tmp, slots, tag, nwarps_row);
    if (blockIdx.x == 0) {
        if (threadIdx.x == 0) {
            *(volatile unsigned int *) (flags + ROW_SPLIT_EPOCH) = tag;
        }
        ggml_cuda_ar_fold_done(ar, ncols, threadIdx.x);
    }

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        if (valid[i]) {
            if (t != nullptr) {
                t[cols[i]] = sv[i];
            }
            sum[cols[i]] = xv[i];
            dst[cols[i]] = scale * xv[i] * mv[i];
        }
    }
    // q8_1 block i*nwarps_row + w holds the columns of warp w in register slot i, past the row zeros (padding)
    if (q8_dst != nullptr) {
#pragma unroll
        for (int i = 0; i <= cols_per_thread; ++i) {
            const int ib = i*nwarps_row + tid/WARP_SIZE;
            float v = 0.0f;
#pragma unroll
            for (int k = 0; k < cols_per_thread; ++k) {
                if (k == i && valid[k]) {
                    v = scale * xv[k] * mv[k];
                }
            }
            if (ib < nq8) {
                quantize_q8_1_lane(v, q8_dst + ib, tid % WARP_SIZE);
            }
        }
    }
}

// y = rms_norm(x) * w1 + r, with has_scale y *= s (one value or one per column), and dst = rms_norm(y) * w2: the
//   post-norm of a gemma attention or FFN block, its residual add (and the layer output scale) and the pre-norm of the
//   next block on the same row in one launch. Both norms reduce like rms_norm_f32 with the same block size and the y
//   of the separate kernels is written, so both outputs are those of the ops apart. Every input is read before the
//   first reduction, so an output may sit exactly on an input; the second reduction has its own shared slots.
// has_pre: x is not read but made as rms_norm(a) * wa + rms_norm(b) * wb, the two post-norms of a gemma4 MoE block (the
//   dense MLP and the experts) summed, rounded like the RMS_NORM -> MUL and RMS_NORM -> MUL -> ADD kernels apart.
// nsplit > 1: one row over nsplit blocks of block_size threads, each thread with the columns it would have in one block
//   of nsplit*block_size threads, and the sums of row_split_reduce in the same order: the same results. All inputs are
//   read before the first reduction, which every block waits for, so the outputs may still sit on them. No q8_1 copy.
struct rms_norm_pre_pair {
    const float * a  = nullptr;
    const float * wa = nullptr;
    const float * b  = nullptr;
    const float * wb = nullptr;
    float eps_a = 0.0f;
    float eps_b = 0.0f;
};

template <int block_size, int cols_per_thread, bool has_scale, bool has_pre = false, int nsplit = 1>
static __global__ void __launch_bounds__(block_size) rms_norm_add_rms_norm_f32(
        const float * x, const float * w1, const float * r, const float * s, const float * w2, float * y_out, float * dst,
        const int ncols, const float eps1, const float eps2, const bool s_per_col,
        block_q8_1 * q8_dst = nullptr, const int nq8 = 0, unsigned int * flags = nullptr, const rms_norm_pre_pair pre = {},
        const float out_scale = 1.0f) {
    ggml_cuda_pdl_lc();
    constexpr int row_threads = block_size*nsplit; // the threads of the row, whose order the sums keep
    // the q8_1 copy of dst as in rms_norm_pre_add_f32: blocks after the first, one row
    const bool emitter  = q8_dst != nullptr && blockIdx.x > 0;
    const int nrows     = q8_dst != nullptr ? 1 : gridDim.x;
    const int nchannels = gridDim.y;
    const int tid       = (nsplit > 1 ? blockIdx.x*block_size : 0) + threadIdx.x;

    const int64_t offset = q8_dst != nullptr || nsplit > 1 ? 0 : ((int64_t(blockIdx.z)*nchannels + blockIdx.y)*nrows + blockIdx.x)*ncols;
    r     += offset;
    y_out += offset;
    dst   += offset;

    // nsplit > 1: the slots and the tag of row_split_reduce
    [[maybe_unused]] uint4 *      slots = nullptr;
    [[maybe_unused]] unsigned int tag   = 0;
    if constexpr (nsplit > 1) {
        slots = (uint4 *) (flags + ROW_SPLIT_SLOTS);
        tag   = *(volatile unsigned int *) (flags + ROW_SPLIT_EPOCH) + 1;
    }

    float xv[cols_per_thread];
    float w1v[cols_per_thread];
    float rv[cols_per_thread];
    float w2v[cols_per_thread];
    [[maybe_unused]] float sv[cols_per_thread];
    [[maybe_unused]] float av[cols_per_thread];
    [[maybe_unused]] float bv[cols_per_thread];
    // the post-norm weights of has_pre are read before the reductions too, up to the width where they still fit the
    //   registers of 1024 threads
    constexpr bool pre_w_early = cols_per_thread <= 6;
    [[maybe_unused]] float wav[cols_per_thread];
    [[maybe_unused]] float wbv[cols_per_thread];

    ggml_cuda_pdl_sync();
    if constexpr (has_pre) {
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            const int col = tid + i*row_threads;
            av[i] = col < ncols ? pre.a[offset + col] : 0.0f;
            bv[i] = col < ncols ? pre.b[offset + col] : 0.0f;
            if constexpr (pre_w_early) {
                wav[i] = col < ncols ? pre.wa[col] : 0.0f;
                wbv[i] = col < ncols ? pre.wb[col] : 0.0f;
            }
        }
    } else {
        x += offset;
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            const int col = tid + i*row_threads;
            xv[i] = col < ncols ? x[col] : 0.0f;
        }
    }
#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        const int col = tid + i*row_threads;
        w1v[i] = col < ncols ? w1[col] : 0.0f;
        rv[i]  = col < ncols ? r[col]  : 0.0f;
        w2v[i] = col < ncols ? w2[col] : 0.0f;
        if constexpr (has_scale) {
            sv[i] = col < ncols ? s[s_per_col ? col : 0] : 0.0f;
        }
    }

    // the inputs the outputs may sit on have been read (the predicate waits for them): tell block 0
    if (emitter && flags != nullptr) {
        bool nan = false;
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            if constexpr (has_pre) {
                nan = nan || av[i] != av[i] || bv[i] != bv[i] || rv[i] != rv[i];
            } else {
                nan = nan || xv[i] != xv[i] || rv[i] != rv[i];
            }
            if constexpr (has_scale) {
                nan = nan || sv[i] != sv[i];
            }
        }
        __syncthreads_or(nan);
        if (tid == 0) {
            __threadfence();
            atomicAdd(flags, 1u);
        }
    }

    extern __shared__ float s_sum[];

    if constexpr (has_pre) {
        float ta = 0.0f;
        float tb = 0.0f;
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            if (tid + i*row_threads < ncols) {
                ta += av[i] * av[i];
                tb += bv[i] * bv[i];
            }
        }
        // both sums in one reduction, each with the shuffle tree of its own
        float2 tab;
        if constexpr (nsplit > 1) {
            tab = row_split_reduce(make_float2(ta, tb), slots + 64, tag, row_threads/WARP_SIZE);
        } else {
            tab = block_reduce<block_reduce_method::SUM, block_size>(make_float2(ta, tb), (float2 *) (s_sum + 64));
        }
        const float scale_a = rsqrtf(tab.x / ncols + pre.eps_a);
        const float scale_b = rsqrtf(tab.y / ncols + pre.eps_b);
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            const int   col = tid + i*row_threads;
            const float wa  = pre_w_early ? wav[i] : (col < ncols ? pre.wa[col] : 0.0f);
            const float wb  = pre_w_early ? wbv[i] : (col < ncols ? pre.wb[col] : 0.0f);
            const float ya  = __fmul_rn(__fmul_rn(scale_a, av[i]), wa);
            xv[i] = col < ncols ? scale_b * bv[i] * wb + ya : 0.0f;
        }
    }

    float tmp = 0.0f;
#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        if (tid + i*row_threads < ncols) {
            tmp += xv[i] * xv[i];
        }
    }
    if constexpr (nsplit > 1) {
        tmp = row_split_reduce(tmp, slots, tag, row_threads/WARP_SIZE);
        // every block has read the epoch
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            *(volatile unsigned int *) (flags + ROW_SPLIT_EPOCH) = tag;
        }
    } else {
        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    }
    const float scale1 = rsqrtf(tmp / ncols + eps1);

    // the other blocks have read the inputs; lower the flag for the next launch
    if (q8_dst != nullptr && !emitter && flags != nullptr) {
        if (tid == 0) {
            if (!ggml_cuda_spin_until([&]() { return atomicAdd(flags, 0u) >= gridDim.x - 1; })) {
                ggml_cuda_spin_trap(GGML_CUDA_SPIN_SITE_NORM_PAIR_Q8, -1, GGML_CUDA_SPIN_PEER_BLOCKS);
            }
            atomicExch(flags, 0u);
        }
        __syncthreads();
    }

    float tmp2 = 0.0f;
#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        const int col = tid + i*row_threads;
        if (col >= ncols) {
            continue;
        }
        float y = scale1 * xv[i] * w1v[i] + rv[i];
        if constexpr (has_scale) {
            y = __fmul_rn(y, sv[i]);
        }
        if (!emitter) {
            y_out[col] = y;
        }
        xv[i] = y;
        tmp2 += y * y;
    }
    if constexpr (nsplit > 1) {
        tmp2 = row_split_reduce(tmp2, slots + 32, tag, row_threads/WARP_SIZE);
    } else {
        tmp2 = block_reduce<block_reduce_method::SUM, block_size>(tmp2, s_sum + 32);
    }
    const float scale2 = rsqrtf(tmp2 / ncols + eps2);

    if (emitter) {
        const int slot = blockIdx.x - 1;
        const int ib   = slot*(block_size/WARP_SIZE) + tid/WARP_SIZE;
        float v = 0.0f;
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            if (i == slot && tid + i*block_size < ncols) {
                v = (out_scale * (scale2 * xv[i])) * w2v[i];
            }
        }
        if (ib < nq8) {
            quantize_q8_1_lane(v, q8_dst + ib, tid % WARP_SIZE);
        }
        return;
    }

#pragma unroll
    for (int i = 0; i < cols_per_thread; ++i) {
        const int col = tid + i*row_threads;
        // out_scale: a SCALE between the second norm and its weight, applied as rms_norm_f32 does (exact at 1)
        if (col < ncols) {
            dst[col] = (out_scale * (scale2 * xv[i])) * w2v[i];
        }
    }
}

// row_split_reduce of a row whose warps are the first row_warps warps of each block of the launch (the block's other
//   warps do not take part): the same sum
template <int row_warps>
static __device__ __forceinline__ float row_split_reduce_lead(float val, uint4 * slots, const unsigned int tag, const int nwarps_row) {
    val = warp_reduce_sum(val);
    const int lane = threadIdx.x % WARP_SIZE;
    if (lane == 0) {
        row_split_put(slots + blockIdx.x*row_warps + threadIdx.x/WARP_SIZE, make_float2(val, 0.0f), tag);
    }
    val = 0.0f;
    if (lane < nwarps_row) {
        val = row_split_get(slots + lane, tag).x;
    }
    return warp_reduce_sum(val);
}

// rms_norm_add_rms_norm_f32 of one row whose x is the sum of an all-reduce fold, polled from its LL lines, not read: the
//   threads of the 1024-thread layout, split over nsplit blocks as in rms_norm_pre_add_ar_split_f32, are the first warps of
//   each block of block_size threads, so the values are those of the LL kernel and rms_norm_add_rms_norm_f32. One function
//   for both sandwich norms of a layer: without s, y is scaled by 1, which is exact. t, if not nullptr, gets the sum. Every
//   block must be resident at once.
// A launch this small runs at the speed its warps get their instructions (Volta, cold instruction cache), so each warp
//   runs few: all warps of a block load its columns of w1, r, s and w2 and poll its lines (2 values each, summed in rank
//   order as the LL kernels add them) into shared memory, and make its q8_1 blocks; only the norms are left to the first.
template <int row_threads, int cols_per_thread, int nsplit, int block_size>
static __global__ void __launch_bounds__(block_size) rms_norm_add_rms_norm_ar_split_f32(const ggml_cuda_ar_fold_args ar,
        const float * w1, const float * r, const float * s, const float * w2, float * y_out, float * dst, float * t,
        const int ncols, const float eps1, const float eps2, const bool s_per_col, block_q8_1 * q8_dst, const int nq8,
        unsigned int * flags) {
    constexpr int row_block  = row_threads/nsplit;       // the threads of the 1024-thread layout in a block
    constexpr int row_warps  = row_block/WARP_SIZE;
    constexpr int nwarps_row = row_threads/WARP_SIZE;
    constexpr int ncb        = cols_per_thread*row_block; // the block's columns: row_block of them in each slot
    static_assert(row_block % WARP_SIZE == 0 && ncb/2 <= block_size, "one line per thread");
    __shared__ float4 vs[4][ncb/4]; // x, w1, r and w2 of the block's columns
    __shared__ float  ss[ncb];      // s of the block's columns, if one per column
    float * xs  = (float *) vs[0];
    float * w1s = (float *) vs[1];
    float * rs  = (float *) vs[2];
    float * w2s = (float *) vs[3];
    ggml_cuda_pdl_lc();
    const int tx = threadIdx.x;

    uint4 * slots = (uint4 *) (flags + ROW_SPLIT_SLOTS);
    const unsigned int tag = *(volatile unsigned int *) (flags + ROW_SPLIT_EPOCH) + 1;

    ggml_cuda_pdl_sync();
    // float4 tx of the block: slot tx/(row_block/4), the row's float4 fi
    if (tx < ncb/4) {
        const int fi = (tx/(row_block/4))*(row_threads/4) + blockIdx.x*(row_block/4) + tx % (row_block/4);
        const bool ok = 4*fi < ncols;
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        vs[1][tx] = ok ? ((const float4 *) w1)[fi] : z;
        vs[2][tx] = ok ? ((const float4 *) r)[fi]  : z;
        vs[3][tx] = ok ? ((const float4 *) w2)[fi] : z;
        if (s_per_col) {
            ((float4 *) ss)[tx] = ok ? ((const float4 *) s)[fi] : z;
        }
    }
    const float s0 = s != nullptr && !s_per_col ? s[0] : 1.0f;

    // line tx of the block: line k = (tx/(row_block/4)) % 2 of float4 tx % (row_block/4) of slot tx/(row_block/2)
    if (tx < ncb/2) {
        const int  slot = tx/(row_block/2);
        const int  k    = (tx/(row_block/4)) % 2;
        const int  f    = tx % (row_block/4);
        const int  fi   = slot*(row_threads/4) + blockIdx.x*(row_block/4) + f;
        const bool ok   = 4*fi < ncols;
        const uint32_t seq  = ok ? ar.ll_seq[fi/GGML_CUDA_P2P_AR_LL_NTHREADS] + 1 : 0;
        const uint32_t flag = seq | 1u;
        const uint4 * p = ar.own + (int64_t) ((seq % GGML_CUDA_P2P_AR_NSLOTS)*ar.n_devs)*ar.ll_stride + ggml_cuda_ar_ll_line(fi, k);
        uint4 rl[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (ok && j < ar.n_devs) {
                rl[j] = ggml_cuda_ar_ld_ll(p + j*ar.ll_stride);
            }
        }
        const bool arrived = ggml_cuda_spin_until([&]() {
            bool done = true;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (ok && j < ar.n_devs && (rl[j].y != flag || rl[j].w != flag)) {
                    rl[j] = ggml_cuda_ar_ld_ll(p + j*ar.ll_stride);
                    done = false;
                }
            }
            return done;
        });
        if (!arrived) {
            ggml_cuda_spin_trap(GGML_CUDA_SPIN_SITE_FOLD_NORM_PAIR, ar.rank, GGML_CUDA_SPIN_PEER_DEVICE);
        }
        float a0 = 0.0f;
        float a1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < ar.n_devs) {
                a0 += __uint_as_float(rl[j].x);
                a1 += __uint_as_float(rl[j].z);
            }
        }
        xs[slot*row_block + 4*f + 2*k + 0] = ok ? a0 : 0.0f;
        xs[slot*row_block + 4*f + 2*k + 1] = ok ? a1 : 0.0f;
    }
    __syncthreads();

    if (tx < row_block) {
        const int tid = blockIdx.x*row_block + tx;
        float xv[cols_per_thread];
        float tmp = 0.0f;
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            xv[i] = xs[i*row_block + tx];
            if (tid + i*row_threads < ncols) {
                tmp += xv[i] * xv[i];
            }
        }
        tmp = row_split_reduce_lead<row_warps>(tmp, slots, tag, nwarps_row);
        // every block has polled its lines and read the epoch
        if (blockIdx.x == 0) {
            if (tx == 0) {
                *(volatile unsigned int *) (flags + ROW_SPLIT_EPOCH) = tag;
            }
            ggml_cuda_ar_fold_done(ar, ncols, tx);
        }
        const float scale1 = rsqrtf(tmp / ncols + eps1);

        float tmp2 = 0.0f;
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            const int col = tid + i*row_threads;
            if (col >= ncols) {
                continue;
            }
            if (t != nullptr) {
                t[col] = xv[i];
            }
            float y = scale1 * xv[i] * w1s[i*row_block + tx] + rs[i*row_block + tx];
            y = __fmul_rn(y, s_per_col ? ss[i*row_block + tx] : s0);
            y_out[col] = y;
            xv[i] = y;
            tmp2 += y * y;
        }
        tmp2 = row_split_reduce_lead<row_warps>(tmp2, slots + 32, tag, nwarps_row);
        const float scale2 = rsqrtf(tmp2 / ncols + eps2);

        // the outputs, in the places of x for the q8_1 blocks (zeros past the row: the padding)
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            const int   col = tid + i*row_threads;
            const float v   = (scale2 * xv[i]) * w2s[i*row_block + tx];
            if (col < ncols) {
                dst[col] = v;
            }
            xs[i*row_block + tx] = col < ncols ? v : 0.0f;
        }
    }

    // q8_1 block i*nwarps_row + w holds the columns of warp w of the 1024-thread layout in slot i: the block's warps take
    //   its row_warps*cols_per_thread blocks in turn
    if (q8_dst != nullptr) {
        __syncthreads();
        for (int g = tx/WARP_SIZE; g < row_warps*cols_per_thread; g += block_size/WARP_SIZE) {
            const int i  = g/row_warps;
            const int w  = g % row_warps;
            const int ib = i*nwarps_row + blockIdx.x*row_warps + w;
            if (ib < nq8) {
                quantize_q8_1_lane(xs[i*row_block + w*WARP_SIZE + tx % WARP_SIZE], q8_dst + ib, tx % WARP_SIZE);
            }
        }
    }
}

// rms_norm_add_rms_norm_ar_split_f32 of the rows of a batch of up to GGML_CUDA_ROW_SPLIT_MT_ROWS tokens (a draft's verify
//   batch), row blockIdx.y as there with its own epoch and slots in block_flags. The rows of the call are its values one
//   after the other, so an LL block can hold the end of a row and the start of the next: the last row whose blocks have
//   all polled their lines (counted after the first reduction) moves the sequence numbers of the whole call on. A row's
//   q8_1 blocks start at row*nq8 (padded rows). Every block must be resident at once.
template <int row_threads, int cols_per_thread, int nsplit, int block_size>
static __global__ void __launch_bounds__(block_size) rms_norm_add_rms_norm_ar_rows_f32(const ggml_cuda_ar_fold_args ar,
        const float * w1, const float * r, const float * s, const float * w2, float * y_out, float * dst, float * t,
        const int ncols, const float eps1, const float eps2, const bool s_per_col, block_q8_1 * q8_dst, const int nq8,
        unsigned int * flags) {
    constexpr int row_block  = row_threads/nsplit;
    constexpr int row_warps  = row_block/WARP_SIZE;
    constexpr int nwarps_row = row_threads/WARP_SIZE;
    constexpr int ncb        = cols_per_thread*row_block;
    static_assert(row_block % WARP_SIZE == 0 && ncb/2 <= block_size, "one line per thread");
    __shared__ float4 vs[4][ncb/4];
    __shared__ float  ss[ncb];
    __shared__ bool   last_row;
    float * xs  = (float *) vs[0];
    float * w1s = (float *) vs[1];
    float * rs  = (float *) vs[2];
    float * w2s = (float *) vs[3];
    ggml_cuda_pdl_lc();
    const int tx    = threadIdx.x;
    const int row   = blockIdx.y;
    const int nrows = gridDim.y;
    const int64_t ro = (int64_t) row*ncols;

    unsigned int * epoch = flags + GGML_CUDA_ROW_SPLIT_MT_EPOCH + row;
    uint4 * slots = (uint4 *) (flags + GGML_CUDA_ROW_SPLIT_MT_SLOTS) + row*64;
    const unsigned int tag = *(volatile unsigned int *) epoch + 1;

    ggml_cuda_pdl_sync();
    if (tx < ncb/4) {
        const int fi = (tx/(row_block/4))*(row_threads/4) + blockIdx.x*(row_block/4) + tx % (row_block/4);
        const bool ok = 4*fi < ncols;
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        vs[1][tx] = ok ? ((const float4 *) w1)[fi] : z;
        vs[2][tx] = ok ? ((const float4 *) (r + ro))[fi] : z;
        vs[3][tx] = ok ? ((const float4 *) w2)[fi] : z;
        if (s_per_col) {
            ((float4 *) ss)[tx] = ok ? ((const float4 *) s)[fi] : z;
        }
    }
    const float s0 = s != nullptr && !s_per_col ? s[0] : 1.0f;

    if (tx < ncb/2) {
        const int  slot = tx/(row_block/2);
        const int  k    = (tx/(row_block/4)) % 2;
        const int  f    = tx % (row_block/4);
        const int  fi   = slot*(row_threads/4) + blockIdx.x*(row_block/4) + f;
        const bool ok   = 4*fi < ncols;
        const int64_t gi = ro/4 + fi; // the float4 of the call
        const uint32_t seq  = ok ? ar.ll_seq[gi/GGML_CUDA_P2P_AR_LL_NTHREADS] + 1 : 0;
        const uint32_t flag = seq | 1u;
        const uint4 * p = ar.own + (int64_t) ((seq % GGML_CUDA_P2P_AR_NSLOTS)*ar.n_devs)*ar.ll_stride + ggml_cuda_ar_ll_line(gi, k);
        uint4 rl[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (ok && j < ar.n_devs) {
                rl[j] = ggml_cuda_ar_ld_ll(p + j*ar.ll_stride);
            }
        }
        const bool arrived = ggml_cuda_spin_until([&]() {
            bool done = true;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (ok && j < ar.n_devs && (rl[j].y != flag || rl[j].w != flag)) {
                    rl[j] = ggml_cuda_ar_ld_ll(p + j*ar.ll_stride);
                    done = false;
                }
            }
            return done;
        });
        if (!arrived) {
            ggml_cuda_spin_trap(GGML_CUDA_SPIN_SITE_FOLD_NORM_PAIR, ar.rank, GGML_CUDA_SPIN_PEER_DEVICE);
        }
        float a0 = 0.0f;
        float a1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < ar.n_devs) {
                a0 += __uint_as_float(rl[j].x);
                a1 += __uint_as_float(rl[j].z);
            }
        }
        xs[slot*row_block + 4*f + 2*k + 0] = ok ? a0 : 0.0f;
        xs[slot*row_block + 4*f + 2*k + 1] = ok ? a1 : 0.0f;
    }
    if (tx == 0) {
        last_row = false;
    }
    __syncthreads();

    if (tx < row_block) {
        const int tid = blockIdx.x*row_block + tx;
        float xv[cols_per_thread];
        float tmp = 0.0f;
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            xv[i] = xs[i*row_block + tx];
            if (tid + i*row_threads < ncols) {
                tmp += xv[i] * xv[i];
            }
        }
        tmp = row_split_reduce_lead<row_warps>(tmp, slots, tag, nwarps_row);
        // every block of the row has polled its lines and read its epoch
        if (blockIdx.x == 0 && tx == 0) {
            *(volatile unsigned int *) epoch = tag;
            __threadfence();
            last_row = atomicAdd(flags + GGML_CUDA_ROW_SPLIT_MT_COUNT, 1u) == (unsigned int) nrows - 1;
        }
        const float scale1 = rsqrtf(tmp / ncols + eps1);

        float tmp2 = 0.0f;
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            const int col = tid + i*row_threads;
            if (col >= ncols) {
                continue;
            }
            if (t != nullptr) {
                t[ro + col] = xv[i];
            }
            float y = scale1 * xv[i] * w1s[i*row_block + tx] + rs[i*row_block + tx];
            y = __fmul_rn(y, s_per_col ? ss[i*row_block + tx] : s0);
            y_out[ro + col] = y;
            xv[i] = y;
            tmp2 += y * y;
        }
        tmp2 = row_split_reduce_lead<row_warps>(tmp2, slots + 32, tag, nwarps_row);
        const float scale2 = rsqrtf(tmp2 / ncols + eps2);

#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            const int   col = tid + i*row_threads;
            const float v   = (scale2 * xv[i]) * w2s[i*row_block + tx];
            if (col < ncols) {
                dst[ro + col] = v;
            }
            xs[i*row_block + tx] = col < ncols ? v : 0.0f;
        }
    }
    __syncthreads();

    // the last row: every row has polled its lines, the call's sequence numbers move on
    if (last_row) {
        const int64_t nb = ((int64_t) nrows*ncols/4 + GGML_CUDA_P2P_AR_LL_NTHREADS - 1) / GGML_CUDA_P2P_AR_LL_NTHREADS;
        for (int64_t b = tx; b < nb; b += block_size) {
            ar.ll_seq[b] = ar.ll_seq[b] + 1;
        }
        if (tx == 0) {
            flags[GGML_CUDA_ROW_SPLIT_MT_COUNT] = 0;
        }
    }

    if (q8_dst != nullptr) {
        block_q8_1 * q8_row = q8_dst + (int64_t) row*nq8;
        for (int g = tx/WARP_SIZE; g < row_warps*cols_per_thread; g += block_size/WARP_SIZE) {
            const int i  = g/row_warps;
            const int w  = g % row_warps;
            const int ib = i*nwarps_row + blockIdx.x*row_warps + w;
            if (ib < nq8) {
                quantize_q8_1_lane(xs[i*row_block + w*WARP_SIZE + tx % WARP_SIZE], q8_row + ib, tx % WARP_SIZE);
            }
        }
    }
}

// rms_norm_pre_add_ar_split_f32 with the work of a block spread over block_size threads (the 1024-thread layout over
//   nsplit blocks is the first warps of each block), as in rms_norm_add_rms_norm_ar_split_f32: a launch this small runs at
//   the speed its warps get their instructions, so the warps that poll the lines and reduce the row run little else.
//   Threads that poll no line load b and mul (and prefetch with l2pf); the polling threads sum the 2 values of a line in
//   rank order; after the reduction all warps make the q8_1 blocks and write the outputs from shared memory. The values
//   are those of rms_norm_pre_add_ar_split_f32.
template <int row_threads, int cols_per_thread, int nsplit, int block_size, bool l2pf>
static __global__ void __launch_bounds__(block_size) rms_norm_pre_add_ar_lean_f32(const ggml_cuda_ar_fold_args ar,
        const float * b, float * sum, float * dst, float * t, const int ncols, const float eps, const float * mul,
        block_q8_1 * q8_dst, const int nq8, unsigned int * flags,
        const std::conditional_t<l2pf, ggml_cuda_l2_prefetch_args, ggml_cuda_no_args> pf) {
    constexpr int row_block  = row_threads/nsplit;       // the threads of the 1024-thread layout in a block
    constexpr int row_warps  = row_block/WARP_SIZE;
    constexpr int nwarps_row = row_threads/WARP_SIZE;
    constexpr int ncb        = cols_per_thread*row_block; // the block's columns: row_block of them in each slot
    constexpr int nlines     = ncb/2;                     // its lines, one per thread from 0
    constexpr int nload      = (ncb + block_size - 1)/block_size;
    constexpr int pf_first   = block_size - nlines >= block_size/4 ? nlines : 0; // the threads that prefetch
    static_assert(row_block % WARP_SIZE == 0 && nlines <= block_size, "one line per thread");
    __shared__ float xs[ncb]; // the sums of the lines
    __shared__ float bs[ncb];
    __shared__ float ms[ncb];
    __shared__ float scale_s;
    ggml_cuda_pdl_lc();
    const int tx   = threadIdx.x;
    const int lane = tx % WARP_SIZE;

    uint4 * slots = (uint4 *) (flags + ROW_SPLIT_SLOTS);
    const unsigned int tag = *(volatile unsigned int *) (flags + ROW_SPLIT_EPOCH) + 1;

    // column c of the block is this column of the row
    const auto row_col = [](const int c) {
        return (c/row_block)*row_threads + blockIdx.x*row_block + c % row_block;
    };

    ggml_cuda_pdl_sync();
    // b and mul, from the threads past the lines first, into shared memory after the lines
    float bv[nload];
    float mv[nload];
#pragma unroll
    for (int i = 0; i < nload; ++i) {
        const int  c  = (tx + block_size - nlines) % block_size + i*block_size;
        const bool ok = c < ncb && row_col(c) < ncols;
        bv[i] = ok ? b[row_col(c)]   : 0.0f;
        mv[i] = ok ? mul[row_col(c)] : 0.0f;
    }
    if constexpr (l2pf) {
        // prefetch.global.L2 fetches 64 bytes on Volta
        if (tx >= pf_first) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                for (int off = (blockIdx.x*(block_size - pf_first) + tx - pf_first)*64; off < pf.bytes[k]; off += nsplit*(block_size - pf_first)*64) {
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(pf.ptr[k] + off));
                }
            }
        }
    }

    // line tx of the block: line k = (tx/(row_block/4)) % 2 of float4 tx % (row_block/4) of slot tx/(row_block/2)
    if (tx < nlines) {
        const int  slot = tx/(row_block/2);
        const int  k    = (tx/(row_block/4)) % 2;
        const int  f    = tx % (row_block/4);
        const int  fi   = slot*(row_threads/4) + blockIdx.x*(row_block/4) + f;
        const bool ok   = 4*fi < ncols;
        // the line in the region of rank 0 of the first LL slot, made while the sequence number comes
        const uint4 *  p0   = ar.own + ggml_cuda_ar_ll_line(fi, k);
        const int64_t  d1   = (int64_t) ar.n_devs*ar.ll_stride;
        const uint32_t seq  = ok ? ar.ll_seq[fi/GGML_CUDA_P2P_AR_LL_NTHREADS] + 1 : 0;
        const uint32_t flag = seq | 1u;
        const uint4 *  p    = seq % GGML_CUDA_P2P_AR_NSLOTS != 0 ? p0 + d1 : p0;
        uint4 rl[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (ok && j < ar.n_devs) {
                rl[j] = ggml_cuda_ar_ld_ll(p + j*ar.ll_stride);
            }
        }
        const bool arrived = ggml_cuda_spin_until([&]() {
            bool done = true;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (ok && j < ar.n_devs && (rl[j].y != flag || rl[j].w != flag)) {
                    rl[j] = ggml_cuda_ar_ld_ll(p + j*ar.ll_stride);
                    done = false;
                }
            }
            return done;
        });
        if (!arrived) {
            ggml_cuda_spin_trap(GGML_CUDA_SPIN_SITE_FOLD_NORM_SPLIT, ar.rank, GGML_CUDA_SPIN_PEER_DEVICE);
        }
        float a0 = 0.0f;
        float a1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < ar.n_devs) {
                a0 += __uint_as_float(rl[j].x);
                a1 += __uint_as_float(rl[j].z);
            }
        }
        xs[slot*row_block + 4*f + 2*k + 0] = ok ? a0 : 0.0f;
        xs[slot*row_block + 4*f + 2*k + 1] = ok ? a1 : 0.0f;
    }
#pragma unroll
    for (int i = 0; i < nload; ++i) {
        const int c = (tx + block_size - nlines) % block_size + i*block_size;
        if (c < ncb) {
            bs[c] = bv[i];
            ms[c] = mv[i];
        }
    }
    __syncthreads();

    if (tx < row_block) {
        const int tid = blockIdx.x*row_block + tx;
        float tmp = 0.0f;
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            if (tid + i*row_threads < ncols) {
                const float x = xs[i*row_block + tx] + bs[i*row_block + tx];
                tmp += x * x;
            }
        }
        tmp = row_split_reduce_lead<row_warps>(tmp, slots, tag, nwarps_row);
        if (tx == 0) {
            const float mean = tmp / ncols;
            scale_s = rsqrtf(mean + eps);
        }
    }
    __syncthreads();
    const float scale = scale_s;

    // every block has polled its lines and read the epoch: the last warp of block 0 moves them on
    if (blockIdx.x == 0 && tx >= block_size - WARP_SIZE) {
        if (lane == 0) {
            *(volatile unsigned int *) (flags + ROW_SPLIT_EPOCH) = tag;
        }
        ggml_cuda_ar_fold_done(ar, ncols, lane);
    }

    // q8_1 block i*nwarps_row + w holds the columns of warp w of the 1024-thread layout in slot i (zeros past the row: the
    //   padding): the block's warps take its row_warps*cols_per_thread blocks in turn
    if (q8_dst != nullptr) {
        for (int g = tx/WARP_SIZE; g < row_warps*cols_per_thread; g += block_size/WARP_SIZE) {
            const int i  = g/row_warps;
            const int w  = g % row_warps;
            const int ib = i*nwarps_row + blockIdx.x*row_warps + w;
            const int c  = i*row_block + w*WARP_SIZE + lane;
            if (ib < nq8) {
                const float v = row_col(c) < ncols ? scale * (xs[c] + bs[c]) * ms[c] : 0.0f;
                quantize_q8_1_lane(v, q8_dst + ib, lane);
            }
        }
    }

    // the outputs, from the threads past the first q8_1 blocks first
    for (int c = (tx + block_size/2) % block_size; c < ncb; c += block_size) {
        const int col = row_col(c);
        if (col < ncols) {
            const float s = xs[c];
            const float x = s + bs[c];
            if (t != nullptr) {
                t[col] = s;
            }
            sum[col] = x;
            dst[col] = scale * x * ms[c];
        }
    }
}

// rms_norm_pre_add_ar_lean_f32 of the rows of a batch of up to GGML_CUDA_ROW_SPLIT_MT_ROWS tokens (a draft's verify batch of
//   a qwen35 model: the residual add and the next norm after each all-reduce), row blockIdx.y with its own epoch and slots
//   in block_flags and the last row to finish polling moving the sequence numbers of the call on, as in
//   rms_norm_add_rms_norm_ar_rows_f32. A row's q8_1 blocks start at row*nq8 (padded rows). Each row gets the values
//   rms_norm_pre_add_ar_lean_f32 gives it. Every block must be resident at once.
template <int row_threads, int cols_per_thread, int nsplit, int block_size>
static __global__ void __launch_bounds__(block_size) rms_norm_pre_add_ar_rows_f32(const ggml_cuda_ar_fold_args ar,
        const float * b, float * sum, float * dst, float * t, const int ncols, const float eps, const float * mul,
        block_q8_1 * q8_dst, const int nq8, unsigned int * flags) {
    constexpr int row_block  = row_threads/nsplit;
    constexpr int row_warps  = row_block/WARP_SIZE;
    constexpr int nwarps_row = row_threads/WARP_SIZE;
    constexpr int ncb        = cols_per_thread*row_block;
    constexpr int nlines     = ncb/2;
    constexpr int nload      = (ncb + block_size - 1)/block_size;
    static_assert(row_block % WARP_SIZE == 0 && nlines <= block_size, "one line per thread");
    __shared__ float xs[ncb];
    __shared__ float bs[ncb];
    __shared__ float ms[ncb];
    __shared__ float scale_s;
    __shared__ bool  last_row;
    ggml_cuda_pdl_lc();
    const int tx    = threadIdx.x;
    const int lane  = tx % WARP_SIZE;
    const int row   = blockIdx.y;
    const int nrows = gridDim.y;
    const int64_t ro = (int64_t) row*ncols;

    unsigned int * epoch = flags + GGML_CUDA_ROW_SPLIT_MT_EPOCH + row;
    uint4 * slots = (uint4 *) (flags + GGML_CUDA_ROW_SPLIT_MT_SLOTS) + row*64;
    const unsigned int tag = *(volatile unsigned int *) epoch + 1;

    const auto row_col = [](const int c) {
        return (c/row_block)*row_threads + blockIdx.x*row_block + c % row_block;
    };

    ggml_cuda_pdl_sync();
    float bv[nload];
    float mv[nload];
#pragma unroll
    for (int i = 0; i < nload; ++i) {
        const int  c  = (tx + block_size - nlines) % block_size + i*block_size;
        const bool ok = c < ncb && row_col(c) < ncols;
        bv[i] = ok ? b[ro + row_col(c)] : 0.0f;
        mv[i] = ok ? mul[row_col(c)]    : 0.0f;
    }

    if (tx < nlines) {
        const int  slot = tx/(row_block/2);
        const int  k    = (tx/(row_block/4)) % 2;
        const int  f    = tx % (row_block/4);
        const int  fi   = slot*(row_threads/4) + blockIdx.x*(row_block/4) + f;
        const bool ok   = 4*fi < ncols;
        const int64_t gi = ro/4 + fi; // the float4 of the call
        const uint32_t seq  = ok ? ar.ll_seq[gi/GGML_CUDA_P2P_AR_LL_NTHREADS] + 1 : 0;
        const uint32_t flag = seq | 1u;
        const uint4 * p = ar.own + (int64_t) ((seq % GGML_CUDA_P2P_AR_NSLOTS)*ar.n_devs)*ar.ll_stride + ggml_cuda_ar_ll_line(gi, k);
        uint4 rl[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (ok && j < ar.n_devs) {
                rl[j] = ggml_cuda_ar_ld_ll(p + j*ar.ll_stride);
            }
        }
        const bool arrived = ggml_cuda_spin_until([&]() {
            bool done = true;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (ok && j < ar.n_devs && (rl[j].y != flag || rl[j].w != flag)) {
                    rl[j] = ggml_cuda_ar_ld_ll(p + j*ar.ll_stride);
                    done = false;
                }
            }
            return done;
        });
        if (!arrived) {
            ggml_cuda_spin_trap(GGML_CUDA_SPIN_SITE_FOLD_NORM_SPLIT, ar.rank, GGML_CUDA_SPIN_PEER_DEVICE);
        }
        float a0 = 0.0f;
        float a1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < ar.n_devs) {
                a0 += __uint_as_float(rl[j].x);
                a1 += __uint_as_float(rl[j].z);
            }
        }
        xs[slot*row_block + 4*f + 2*k + 0] = ok ? a0 : 0.0f;
        xs[slot*row_block + 4*f + 2*k + 1] = ok ? a1 : 0.0f;
    }
#pragma unroll
    for (int i = 0; i < nload; ++i) {
        const int c = (tx + block_size - nlines) % block_size + i*block_size;
        if (c < ncb) {
            bs[c] = bv[i];
            ms[c] = mv[i];
        }
    }
    if (tx == 0) {
        last_row = false;
    }
    __syncthreads();

    if (tx < row_block) {
        const int tid = blockIdx.x*row_block + tx;
        float tmp = 0.0f;
#pragma unroll
        for (int i = 0; i < cols_per_thread; ++i) {
            if (tid + i*row_threads < ncols) {
                const float x = xs[i*row_block + tx] + bs[i*row_block + tx];
                tmp += x * x;
            }
        }
        tmp = row_split_reduce_lead<row_warps>(tmp, slots, tag, nwarps_row);
        if (tx == 0) {
            const float mean = tmp / ncols;
            scale_s = rsqrtf(mean + eps);
            // every block of the row has polled its lines and read its epoch
            if (blockIdx.x == 0) {
                *(volatile unsigned int *) epoch = tag;
                __threadfence();
                last_row = atomicAdd(flags + GGML_CUDA_ROW_SPLIT_MT_COUNT, 1u) == (unsigned int) nrows - 1;
            }
        }
    }
    __syncthreads();
    const float scale = scale_s;

    // the last row: every row has polled its lines, the call's sequence numbers move on
    if (last_row) {
        const int64_t nb = ((int64_t) nrows*ncols/4 + GGML_CUDA_P2P_AR_LL_NTHREADS - 1) / GGML_CUDA_P2P_AR_LL_NTHREADS;
        for (int64_t i = tx; i < nb; i += block_size) {
            ar.ll_seq[i] = ar.ll_seq[i] + 1;
        }
        if (tx == 0) {
            flags[GGML_CUDA_ROW_SPLIT_MT_COUNT] = 0;
        }
    }

    if (q8_dst != nullptr) {
        block_q8_1 * q8_row = q8_dst + (int64_t) row*nq8;
        for (int g = tx/WARP_SIZE; g < row_warps*cols_per_thread; g += block_size/WARP_SIZE) {
            const int i  = g/row_warps;
            const int w  = g % row_warps;
            const int ib = i*nwarps_row + blockIdx.x*row_warps + w;
            const int c  = i*row_block + w*WARP_SIZE + lane;
            if (ib < nq8) {
                const float v = row_col(c) < ncols ? scale * (xs[c] + bs[c]) * ms[c] : 0.0f;
                quantize_q8_1_lane(v, q8_row + ib, lane);
            }
        }
    }

    for (int c = (tx + block_size/2) % block_size; c < ncb; c += block_size) {
        const int col = row_col(c);
        if (col < ncols) {
            const float s = xs[c];
            const float x = s + bs[c];
            if (t != nullptr) {
                t[ro + col] = s;
            }
            sum[ro + col] = x;
            dst[ro + col] = scale * x * ms[c];
        }
    }
}

// dst = op(gate) * (rms_norm(x) * mul): the gated output norm of a gated delta net layer (build_norm_gated) in one launch
//   instead of two. The norm reduces exactly like rms_norm_f32 with the same block size and the gate is applied like in
//   unary_gated_op_kernel, so the values are those of the separate kernels. x and gate have contiguous rows, dst is
//   contiguous.
template <int block_size, float (*op)(float)>
static __global__ void rms_norm_gated_f32(const float * x, const float * gate, float * dst, const int ncols,
                                          const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
                                          const int64_t gate_stride_row, const int64_t gate_stride_channel,
                                          const int64_t gate_stride_sample, const float eps, const float * mul,
                                          const int64_t mul_stride_row, const int64_t mul_stride_channel,
                                          const int64_t mul_stride_sample, const uint3 mul_ncols_packed,
                                          const uint3 mul_nrows_packed, const uint3 mul_nchannels_packed,
                                          const uint3 mul_nsamples_packed, block_q8_1 * q8_dst) {
    ggml_cuda_pdl_lc();
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row     = blockIdx.x;
    const int channel = blockIdx.y;
    const int sample  = blockIdx.z;
    const int tid     = threadIdx.x;

    const int64_t row_flat = (int64_t(sample)*nchannels + channel)*nrows + row;
    x    += sample*stride_sample + channel*stride_channel + row*stride_row;
    gate += sample*gate_stride_sample + channel*gate_stride_channel + row*gate_stride_row;
    dst  += row_flat*ncols;

    const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
    const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
    const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
    mul += mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;

    float tmp = 0.0f;

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    float v = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const int   mul_col = fastmodulo(col, mul_ncols_packed);
        const float normed  = scale * x[col] * mul[mul_col];
        v = op(gate[col]) * normed;
        dst[col] = v;
    }

    // the q8_1 copy of the output as one row, as quantize_q8_1 writes it: the launcher asks for it only with one value
    //   per thread and whole warps per block of 32, the lanes of which are those of quantize_q8_1
    if (q8_dst != nullptr && tid < ncols) {
        quantize_q8_1_lane(v, q8_dst + (row_flat*ncols + tid)/QK8_1, tid % QK8_1);
    }
}

template <int block_size>
static __global__ void __launch_bounds__(block_size, 1) rms_norm_back_f32(
        const float * grad, const float * xf, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    grad += int64_t(row)*ncols;
    xf   += int64_t(row)*ncols;
    dst  += int64_t(row)*ncols;

    float sum_xx = 0.0f; // sum for squares of x, equivalent to forward pass
    float sum_xg = 0.0f; // sum for x * gradient, needed because RMS norm mixes inputs

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xfi = xf[col];
        sum_xx += xfi * xfi;
        sum_xg += xfi * grad[col];
    }

    // sum up partial sums
    sum_xx = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xx);
    sum_xg = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xg);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum_xx[32];
        __shared__ float s_sum_xg[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum_xx[warp_id] = sum_xx;
            s_sum_xg[warp_id] = sum_xg;
        }
        __syncthreads();

        sum_xx = s_sum_xx[lane_id];
        sum_xx = warp_reduce_sum(sum_xx);

        sum_xg = s_sum_xg[lane_id];
        sum_xg = warp_reduce_sum(sum_xg);
    }

    const float mean_eps = sum_xx / ncols + eps;
    const float sum_eps  = sum_xx + ncols*eps;

    const float scale_grad = rsqrtf(mean_eps);
    const float scale_x    = -scale_grad * sum_xg/sum_eps;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale_grad*grad[col] + scale_x*xf[col];
    }
}

// template <int block_size>
// static __global__ void l2_norm_f32(const float * x, float * dst, const int ncols, const float eps) {
//     const int row = blockIdx.x*blockDim.y + threadIdx.y;
//     const int tid = threadIdx.x;

//     float tmp = 0.0f; // partial sum for thread in warp

//     for (int col = tid; col < ncols; col += block_size) {
//         const float xi = x[row*ncols + col];
//         tmp += xi * xi;
//     }

//     // sum up partial sums
//     tmp = warp_reduce_sum(tmp);
//     if (block_size > WARP_SIZE) {
//         __shared__ float s_sum[32];
//         int warp_id = threadIdx.x / WARP_SIZE;
//         int lane_id = threadIdx.x % WARP_SIZE;
//         if (lane_id == 0) {
//             s_sum[warp_id] = tmp;
//         }
//         __syncthreads();
//         tmp = s_sum[lane_id];
//         tmp = warp_reduce_sum(tmp);
//     }

//     // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
//     const float scale = rsqrtf(fmaxf(tmp, eps * eps));

//     for (int col = tid; col < ncols; col += block_size) {
//         dst[row*ncols + col] = scale * x[row*ncols + col];
//     }
// }

template <int block_size>
static __global__ void __launch_bounds__(block_size, 1) l2_norm_f32(
        const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f; // partial sum for thread in warp

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                tmp += xi * xi;
            }

            // sum up partial sums
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
            const float scale = rsqrtf(fmaxf(tmp, eps * eps));

            for (int col = tid; col < ncols; col += block_size) {
                dstc[col] = scale * xc[col];
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

static void norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE><<<blocks_num, block_dims, 0, stream>>>(x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float2): 0, stream>>>(x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    }
}

static void group_norm_f32_cuda(
        const float * x, float * dst, const int num_groups, const float eps, const int group_size, const int ne_elements, cudaStream_t stream) {
    if (group_size < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        group_norm_f32<WARP_SIZE><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        group_norm_f32<1024><<<num_groups, block_dims, block_dims.x > WARP_SIZE ? 2 * 32 * sizeof(float): 0, stream>>>(x, dst, group_size, ne_elements, eps);
    }
}

// calls launch(std::integral_constant<int, n>()) with the cols_per_thread of the rms_norm kernels, n = ceil(ncols /
//   block_size) up to n_max and 0 (the column loop) above it. n fits the row exactly: unused register slots still
//   issue their predicated loads, ~0.5 us on a one-block row.
template <int block_size, int n_max, int n = 1, typename F>
static void rms_norm_launch_cols(const int ncols, F && launch) {
    if constexpr (n > n_max) {
        launch(std::integral_constant<int, 0>());
    } else {
        if (ncols <= n*block_size) {
            launch(std::integral_constant<int, n>());
        } else {
            rms_norm_launch_cols<block_size, n_max, n + 1>(ncols, launch);
        }
    }
}

// rms_norm_launch_cols for rms_norm_f32, whose grid has the channels on y and the samples on z: past 65535 the grid is
//   clamped, and only the column loop (cols_per_thread 0) walks the rest
template <int block_size, int n_max, typename F>
static void rms_norm_launch_cols_grid(const int ncols, const int nchannels, const int nsamples, F && launch) {
    if (nchannels > UINT16_MAX || nsamples > UINT16_MAX) {
        launch(std::integral_constant<int, 0>());
    } else {
        rms_norm_launch_cols<block_size, n_max>(ncols, launch);
    }
}

template <bool do_scale = false>
static void rms_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream,
        const float scale_out = 1.0f) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = {blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        rms_norm_launch_cols_grid<256, 4>(ncols, nchannels, nsamples, [&](auto cols) {
            ggml_cuda_kernel_launch(rms_norm_f32<256, false, false, do_scale, decltype(cols)::value>, launch_params,
                x, dst, ncols, nchannels, stride_row, stride_channel, stride_sample, eps, nsamples,
            // underlying cudaLaunchKernelEx does not support default params
            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), scale_out);
        });
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        rms_norm_launch_cols_grid<1024, 8>(ncols, nchannels, nsamples, [&](auto cols) {
            ggml_cuda_kernel_launch(rms_norm_f32<1024, false, false, do_scale, decltype(cols)::value>, launch_params,
                x, dst, ncols, nchannels, stride_row, stride_channel, stride_sample, eps, nsamples,
            // underlying cudaLaunchKernelEx does not support default params
            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), scale_out);
        });
    }
}

// do_scale multiplies the norm by scale_out before the mul, as a SCALE between them
template <bool do_scale = false>
static void rms_norm_mul_f32_cuda(const float *  x,
                                  const float *  mul,
                                  const float *  add,
                                  float *        dst,
                                  const int      ncols,
                                  const int      nrows,
                                  const int      nchannels,
                                  const int      nsamples,
                                  const int64_t  stride_row,
                                  const int64_t  stride_channel,
                                  const int64_t  stride_sample,
                                  const int64_t  mul_stride_row,
                                  const int64_t  mul_stride_channel,
                                  const int64_t  mul_stride_sample,
                                  const uint32_t mul_ncols,
                                  const uint32_t mul_nrows,
                                  const uint32_t mul_nchannels,
                                  const uint32_t mul_nsamples,
                                  const int64_t  add_stride_row,
                                  const int64_t  add_stride_channel,
                                  const int64_t  add_stride_sample,
                                  const uint32_t add_ncols,
                                  const uint32_t add_nrows,
                                  const uint32_t add_nchannels,
                                  const uint32_t add_nsamples,
                                  const float    eps,
                                  cudaStream_t   stream,
                                  const float    scale_out = 1.0f) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    GGML_ASSERT(!do_scale || (mul != nullptr && add == nullptr));
    if (mul == nullptr) {
        rms_norm_f32_cuda(x, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return;
    }
    if (add == nullptr) {
        const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
        const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
        const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
        const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
        if (ncols < 1024) {
            const dim3 block_dims(256, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            rms_norm_launch_cols_grid<256, 4>(ncols, nchannels, nsamples, [&](auto cols) {
                ggml_cuda_kernel_launch(rms_norm_f32<256, true, false, do_scale, decltype(cols)::value>, launch_params,
                    x, dst, ncols, nchannels, stride_row, stride_channel, stride_sample, eps, nsamples, mul, mul_stride_row, mul_stride_channel,
                    mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                    // underlying cudaLaunchKernelEx does not support default params
                nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), scale_out);
            });
        } else {
            const dim3 block_dims(1024, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            rms_norm_launch_cols_grid<1024, 8>(ncols, nchannels, nsamples, [&](auto cols) {
                ggml_cuda_kernel_launch(rms_norm_f32<1024, true, false, do_scale, decltype(cols)::value>, launch_params,
                    x, dst, ncols, nchannels, stride_row, stride_channel, stride_sample, eps, nsamples, mul, mul_stride_row, mul_stride_channel,
                    mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                    // underlying cudaLaunchKernelEx does not support default params
                nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), scale_out);
            });
        }
    } else {
        const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
        const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
        const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
        const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);

        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        if (ncols < 1024) {
            const dim3 block_dims(256, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims,block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            rms_norm_launch_cols_grid<256, 4>(ncols, nchannels, nsamples, [&](auto cols) {
                ggml_cuda_kernel_launch(rms_norm_f32<256, true, true, false, decltype(cols)::value>, launch_params,
                    x, dst, ncols, nchannels, stride_row, stride_channel, stride_sample, eps, nsamples, mul, mul_stride_row, mul_stride_channel,
                    mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, add,
                    add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed,
                    add_nchannels_packed, add_nsamples_packed, 1.0f);
            });
        } else {
            const dim3 block_dims(1024, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            rms_norm_launch_cols_grid<1024, 8>(ncols, nchannels, nsamples, [&](auto cols) {
                ggml_cuda_kernel_launch(rms_norm_f32<1024, true, true, false, decltype(cols)::value>, launch_params,
                    x, dst, ncols, nchannels, stride_row, stride_channel, stride_sample, eps, nsamples, mul, mul_stride_row, mul_stride_channel,
                    mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, add,
                    add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed,
                    add_nchannels_packed, add_nsamples_packed, 1.0f);
            });
        }
    }
}

static void rms_norm_back_f32_cuda(const float * grad, const float * xf, float * dst, const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        rms_norm_back_f32<WARP_SIZE><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_back_f32<1024><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    }
}

static void l2_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<WARP_SIZE>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<1024>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

bool ggml_cuda_should_fuse_norm_mul_add(const ggml_tensor * norm, const ggml_tensor * mul, const ggml_tensor * add) {
    if (norm->op != GGML_OP_NORM || mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD) {
        return false;
    }
    const ggml_tensor * x = norm->src[0];
    const ggml_tensor * w = mul->src[0] == norm ? mul->src[1] : (mul->src[1] == norm ? mul->src[0] : nullptr);
    const ggml_tensor * b = add->src[0] == mul  ? add->src[1] : (add->src[1] == mul  ? add->src[0] : nullptr);
    if (w == nullptr || b == nullptr || w == norm || b == mul) {
        return false;
    }
    for (const ggml_tensor * t : { x, w, b, norm, mul, add }) {
        if (t->type != GGML_TYPE_F32) {
            return false;
        }
    }
    // one warp per row (a block of 1024 from 1024 columns, like norm_f32), weight and bias one row each; dst may sit
    //   exactly on x, not partly
    const int64_t ncols = norm->ne[0];
    return x->nb[0] == sizeof(float) && ggml_is_contiguous(w) && ggml_is_contiguous(b) &&
        w->ne[0] == ncols && ggml_nrows(w) == 1 && b->ne[0] == ncols && ggml_nrows(b) == 1 &&
        ggml_are_same_shape(norm, mul) && ggml_are_same_shape(norm, add) && ggml_is_contiguous(add) &&
        ggml_cuda_same_or_disjoint(add, x) && (add->data != x->data || ggml_is_contiguous(x)) &&
        !ggml_cuda_tensors_overlap(add, w) && !ggml_cuda_tensors_overlap(add, b) &&
        norm->ne[1] <= INT_MAX && norm->ne[2] <= INT_MAX && norm->ne[3] <= INT_MAX;
}

void ggml_cuda_op_norm_mul_add(ggml_backend_cuda_context & ctx, ggml_tensor * norm, ggml_tensor * mul, ggml_tensor * add) {
    const ggml_tensor * x = norm->src[0];
    const ggml_tensor * w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    const ggml_tensor * b = add->src[0] == mul  ? add->src[1] : add->src[0];

    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(x->type);
    const dim3 blocks_num(norm->ne[1], MIN(norm->ne[2], UINT16_MAX), MIN(norm->ne[3], UINT16_MAX));
    if (norm->ne[0] < 1024) {
        norm_mul_add_f32<<<blocks_num, WARP_SIZE, 0, ctx.stream()>>>((const float *) x->data, (const float *) w->data,
            (const float *) b->data, (float *) add->data, (int) norm->ne[0], (int) norm->ne[2], (int) norm->ne[3],
            x->nb[1] / ts0, x->nb[2] / ts0, x->nb[3] / ts0, eps);
    } else {
        // the same reduction as norm_f32_cuda, so the result does not change with the fusion
        norm_f32<1024, true><<<blocks_num, 1024, 32 * sizeof(float2), ctx.stream()>>>((const float *) x->data,
            (float *) add->data, (int) norm->ne[0], (int) norm->ne[2], (int) norm->ne[3],
            x->nb[1] / ts0, x->nb[2] / ts0, x->nb[3] / ts0, eps, (const float *) w->data, (const float *) b->data);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_cuda(src0_d, dst_d, num_groups * src0->ne[3], eps, group_size, ggml_nelements(src0), stream);
}

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    float *             dst_d  = (float *) scale_tensor->data;
    cudaStream_t        stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_tensor->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    float scale;
    memcpy(&scale, (const float *) scale_tensor->op_params + 0, sizeof(float));

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda<true>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, scale);
}

int ggml_cuda_should_fuse_dsv4_hc_post_rms_norm(const ggml_tensor * post, const ggml_tensor * rms_norm, const ggml_tensor * mul,
        const ggml_tensor * raw) {
    if (post->op != GGML_OP_DSV4_HC_POST || rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL ||
            rms_norm->src[0] != post || post->src[3] != nullptr) {
        return 0;
    }
    const ggml_tensor * x = post->src[0];
    const ggml_tensor * r = post->src[1];
    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : (mul->src[1] == rms_norm ? mul->src[0] : nullptr);
    if (w == nullptr || w == rms_norm) {
        return 0;
    }
    for (const ggml_tensor * t : { x, r, w, post, rms_norm, mul }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    const int64_t ncols = post->ne[0];
    const int64_t hc    = post->ne[1];
    // rows held in registers; one weight row per stream (or one for all); the outputs on neither the weights nor each other
    if (!(ncols <= 8*1024 && ncols % QK8_1 == 0 && x->nb[0] == sizeof(float) && r->nb[0] == sizeof(float) &&
            ggml_is_contiguous(post) && ggml_is_contiguous(mul) && ggml_are_same_shape(mul, post) && post->ne[3] == 1 &&
            ggml_is_contiguous(w) && w->ne[0] == ncols && (ggml_nelements(w) == ncols || ggml_nelements(w) == ncols*hc) &&
            post->ne[2] <= 65535 && hc <= INT_MAX && !ggml_cuda_tensors_overlap(post, w) && !ggml_cuda_tensors_overlap(mul, w) &&
            !ggml_cuda_tensors_overlap(mul, post))) {
        return 0;
    }
    // the combine and the norm output may each sit exactly on the residual (ggml-alloc gives its memory to the norm), as a
    //   block reads its row of it before it writes the same row
    if (ggml_cuda_same_or_disjoint(post, r) && !ggml_cuda_tensors_overlap(post, x) && !ggml_cuda_tensors_overlap(mul, x) &&
            ggml_cuda_same_or_disjoint(mul, r) && (raw == nullptr || !ggml_cuda_tensors_overlap(mul, raw))) {
        return 1;
    }
    // else on any input, with the blocks waiting for each other: up to 32 of them (8 tokens), all resident
    return hc*post->ne[2] <= 32 ? 2 : 0;
}

void ggml_cuda_op_dsv4_hc_post_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * post, const ggml_tensor * scale_in,
                                        const ggml_tensor * scale_out, ggml_tensor * rms_norm, ggml_tensor * mul, const bool sync) {
    const ggml_tensor * x = post->src[0];
    const ggml_tensor * r = post->src[1];
    const bool          gated = scale_in != nullptr;
    const ggml_tensor * p = gated ? scale_in->src[0] : post->src[2];
    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    float ps_in = 1.0f, pb_in = 0.0f, ps_out = 1.0f, pb_out = 0.0f;
    if (gated) {
        memcpy(&ps_in,  (const float *) scale_in->op_params  + 0, sizeof(float));
        memcpy(&pb_in,  (const float *) scale_in->op_params  + 1, sizeof(float));
        memcpy(&ps_out, (const float *) scale_out->op_params + 0, sizeof(float));
        memcpy(&pb_out, (const float *) scale_out->op_params + 1, sizeof(float));
    }

    const int     ncols    = post->ne[0];
    const int     hc       = post->ne[1];
    const int64_t n_tokens = post->ne[2];
    const int64_t w_stride = ggml_nelements(w) == ncols ? 0 : ncols;

    // the q8_1 copy of the output for the matmul that reads all of it, as in ggml_cuda_op_rms_norm_fused; written in
    //   element order, which is the matmul's layout for its rows of any length without padding (see ggml_cuda_q8_1_request)
    block_q8_1 * q8 = nullptr;
    if (ctx.q8_1_emit == mul && ggml_nelements(mul) % MATRIX_ROW_PADDING == 0) {
        int64_t ne_padded = 0;
        q8 = (block_q8_1 *) ctx.q8_1_emit_alloc(mul, ne_padded, ggml_nrows(mul));
        GGML_ASSERT(q8 == nullptr || ggml_nelements(mul) % ne_padded == 0);
    }

    const dim3 blocks_num(hc, n_tokens, 1);
    unsigned int * flags = sync ? ctx.block_flags_get() : nullptr;
    const auto launch = [&](auto block, auto cols, auto gated_c, auto q8_c) {
        constexpr int bs = decltype(block)::value;
        constexpr int nc = decltype(cols)::value;
        if constexpr (nc > 0) {
            const ggml_cuda_kernel_launch_params launch_params{blocks_num, dim3(bs, 1, 1), 32 * sizeof(float), ctx.stream()};
            const auto kernel = sync ?
                dsv4_hc_post_rms_norm_mul_f32<bs, nc, decltype(gated_c)::value, decltype(q8_c)::value, true> :
                dsv4_hc_post_rms_norm_mul_f32<bs, nc, decltype(gated_c)::value, decltype(q8_c)::value, false>;
            ggml_cuda_kernel_launch(kernel,
                launch_params, (const float *) x->data, (const float *) r->data, (const float *) p->data,
                (float *) post->data, (float *) mul->data, (const float *) w->data, ncols, hc,
                (int64_t) (x->nb[1]/sizeof(float)), (int64_t) (r->nb[1]/sizeof(float)), (int64_t) (r->nb[2]/sizeof(float)),
                (int64_t) (p->nb[0]/sizeof(float)), (int64_t) (p->nb[1]/sizeof(float)),
                ps_in, pb_in, ps_out, pb_out, eps, w_stride, q8, flags);
        } else {
            GGML_ABORT("fatal error");
        }
    };
    const auto with_flags = [&](auto block, auto cols) {
        if (gated) {
            if (q8) { launch(block, cols, std::true_type(), std::true_type()); } else { launch(block, cols, std::true_type(), std::false_type()); }
        } else {
            if (q8) { launch(block, cols, std::false_type(), std::true_type()); } else { launch(block, cols, std::false_type(), std::false_type()); }
        }
    };
    // the block size rms_norm_f32 would pick, which fixes the order of the reduction
    if (ncols < 1024) {
        rms_norm_launch_cols<256, 4>(ncols, [&](auto cols) { with_flags(std::integral_constant<int, 256>(), cols); });
    } else {
        rms_norm_launch_cols<1024, 8>(ncols, [&](auto cols) { with_flags(std::integral_constant<int, 1024>(), cols); });
    }
}

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor,
                                 const ggml_tensor * scale_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float eps = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    // the mul reads the scaled norm when a SCALE sits between them
    const ggml_tensor * mul_in = scale_tensor ? scale_tensor : dst;
    float scale_out = 1.0f;
    if (scale_tensor) {
        GGML_ASSERT(scale_tensor->src[0] == dst && ggml_get_op_params_f32(scale_tensor, 1) == 0.0f);
        scale_out = ggml_get_op_params_f32(scale_tensor, 0);
    }

    const float * src0_d = (const float *) rms_norm_src->data;
    const float * mul_d = nullptr;
    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == mul_in) {
        mul_d = (float *) mul_tensor->src[1]->data;
        mul_src = mul_tensor->src[1];
    } else if(mul_tensor->src[1] == mul_in) {
        mul_d = (float *) mul_tensor->src[0]->data;
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float * dst_d = (float *) mul_tensor->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    // the q8_1 copy of the output for the MMVQ matmul that reads all of it, see ggml_cuda_q8_1_request; whole q8_1
    //   blocks per row, and padding blocks past the row only for one row whose block slots reach them
    const int64_t ne_q8      = GGML_PAD(ggml_nelements(mul_tensor), MATRIX_ROW_PADDING);
    const int     norm_block = ne00 < 1024 ? 256 : 1024;
    const bool    q8_padded  = ne_q8 == ggml_nelements(mul_tensor) ||
        (ggml_nrows(mul_tensor) == 1 && ne_q8 <= (int64_t) norm_block*((ne00 + norm_block - 1)/norm_block));
    // rms_norm_mul_q8_f32 takes one (row, channel, sample) per block of an unclamped grid
    if (!scale_tensor && ctx.q8_1_emit == mul_tensor && ggml_is_contiguous(mul_tensor) && ne00 % QK8_1 == 0 &&
            ne00 <= 8*1024 && q8_padded && ne02 <= UINT16_MAX && ne03 <= UINT16_MAX) {
        int64_t ne_padded = 0;
        block_q8_1 * q8 = (block_q8_1 *) ctx.q8_1_emit_alloc(mul_tensor, ne_padded, ggml_nrows(mul_tensor));
        if (q8 != nullptr) {
            // the rows read as one row (the grouped norm of qwen4exp), or as the rows of a batch of whole q8_1 rows
            GGML_ASSERT(ne_padded == ne_q8 || ne_padded*ggml_nrows(mul_tensor) == ne_q8);
            const dim3 blocks_num(ne01, ne02, ne03);
            const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
            const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
            const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
            const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
            const auto launch = [&](auto block, auto cols) {
                constexpr int bs = decltype(block)::value;
                constexpr int nc = decltype(cols)::value;
                if constexpr (nc > 0) {
                    const dim3 block_dims(bs, 1, 1);
                    const ggml_cuda_kernel_launch_params launch_params{blocks_num, block_dims, 32 * sizeof(float), stream};
                    ggml_cuda_kernel_launch(rms_norm_mul_q8_f32<bs, nc>, launch_params, src0_d, dst_d, (int) ne00, s01, s02, s03,
                        eps, mul_d, mul_s01, mul_s02, mul_s03, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed,
                        mul_nsamples_packed, q8, (int) (ggml_nrows(mul_tensor) == 1 ? ne_padded : ne00));
                } else {
                    GGML_ABORT("fatal error");
                }
            };
            if (ne00 < 1024) {
                rms_norm_launch_cols<256, 4>(ne00, [&](auto cols) { launch(std::integral_constant<int, 256>(), cols); });
            } else {
                rms_norm_launch_cols<1024, 8>(ne00, [&](auto cols) { launch(std::integral_constant<int, 1024>(), cols); });
            }
            return;
        }
    }

    if (scale_tensor) {
        rms_norm_mul_f32_cuda<true>(src0_d, mul_d, nullptr, dst_d,
                                    ne00, ne01, ne02, ne03,
                                    /*s00*/ s01, s02, s03,
                                    /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                                    mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                                    /*add_s00*/ 0, 0, 0,
                                    0, 0, 0, 0,
                                    eps, stream, scale_out);
        return;
    }
    rms_norm_mul_f32_cuda(src0_d, mul_d, nullptr, dst_d,
                          ne00, ne01, ne02, ne03,
                          /*s00*/ s01, s02, s03,
                          /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                          mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                          /*add_s00*/ 0, 0, 0,
                          0, 0, 0, 0,
                          eps, stream);
}

bool ggml_cuda_should_fuse_rms_norm_pre_add(const ggml_tensor * add, const ggml_tensor * rms_norm, const ggml_tensor * mul) {
    if (add->op != GGML_OP_ADD || rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rms_norm->src[0] != add) {
        return false;
    }
    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : (mul->src[1] == rms_norm ? mul->src[0] : nullptr);
    if (w == nullptr || w == rms_norm) {
        return false;
    }
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    for (const ggml_tensor * t : { a, b, add, rms_norm, mul, w }) {
        if (t->type != GGML_TYPE_F32) {
            return false;
        }
    }
    // no broadcast in the add, contiguous rows everywhere, and a weight the norm's mul can broadcast. A block reads its
    //   rows of a and b and writes its row of dst only after the reduction, so an output may sit exactly on an input
    //   but not partly over one: ggml-alloc frees b once the add is allocated, and the elided norm (with the mul in
    //   place over it) can then start a few rows before b - one block overwrites rows another has not read yet
    return ggml_are_same_shape(a, add) && ggml_are_same_shape(b, add) && ggml_are_same_shape(mul, add) &&
        ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(add) && ggml_is_contiguous(mul) &&
        w->nb[0] == sizeof(float) && ggml_can_repeat(w, add) &&
        add->ne[1] <= INT_MAX && add->ne[2] <= 65535 && add->ne[3] <= 65535 &&
        ggml_cuda_same_or_disjoint(add, a) && ggml_cuda_same_or_disjoint(add, b) && ggml_cuda_same_or_disjoint(mul, a) &&
        ggml_cuda_same_or_disjoint(mul, b) && ggml_cuda_same_or_disjoint(mul, add) &&
        !ggml_cuda_tensors_overlap(add, w) && !ggml_cuda_tensors_overlap(mul, w);
}

template <bool gated>
static void rms_norm_pre_add_cuda(ggml_backend_cuda_context & ctx, const float * a_d, const float * b_d, const float * c_d,
                                  const float * g_d, ggml_tensor * add, ggml_tensor * rms_norm, ggml_tensor * mul) {
    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const int ncols = add->ne[0];
    const dim3 blocks_num(add->ne[1], add->ne[2], add->ne[3]);

    const size_t ts_w = ggml_type_size(w->type);
    const uint3 mul_ncols_packed     = init_fastdiv_values(w->ne[0]);
    const uint3 mul_nrows_packed     = init_fastdiv_values(w->ne[1]);
    const uint3 mul_nchannels_packed = init_fastdiv_values(w->ne[2]);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(w->ne[3]);

    float       * sum_d = (float *) add->data;
    float       * dst_d = (float *) mul->data;
    const float * w_d   = (const float *) w->data;

    // the block size rms_norm_f32 would pick, which fixes the order of the reduction
    const int block_size = ncols < 1024 ? 256 : 1024;

    // the q8_1 copy for the matmul that reads the output, see ggml_cuda_q8_1_request and rms_norm_pre_add_f32
    block_q8_1   * q8_d  = nullptr;
    int            nq8   = 0;
    unsigned int * flags = nullptr;
    dim3 grid = blocks_num;
    if (ctx.q8_1_emit == mul && ggml_nrows(mul) == 1 && ggml_is_contiguous(mul) && ncols <= 8*block_size) {
        int64_t ne_padded = 0;
        q8_d   = (block_q8_1 *) ctx.q8_1_emit_alloc(mul, ne_padded);
        nq8    = (int) (ne_padded / QK8_1);
        grid.x = 1 + (nq8 + block_size/WARP_SIZE - 1) / (block_size/WARP_SIZE);
        // whether an output sits on an input, checked over the row bytes (g is one value)
        const auto overlaps = [&](const void * p) {
            const char * p0 = (const char *) p;
            const char * s0 = (const char *) sum_d;
            return p0 != nullptr && p0 < s0 + ggml_nbytes(add) && s0 < p0 + ggml_nbytes(add);
        };
        const auto overlaps_dst = [&](const void * p) {
            const char * p0 = (const char *) p;
            const char * d0 = (const char *) dst_d;
            return p0 != nullptr && p0 < d0 + ggml_nbytes(mul) && d0 < p0 + ggml_nbytes(add);
        };
        if (overlaps(a_d) || overlaps(b_d) || overlaps(c_d) || overlaps(g_d) || overlaps_dst(a_d) || overlaps_dst(b_d) ||
                overlaps_dst(c_d) || overlaps_dst(g_d)) {
            flags = ctx.block_flags_get();
        }
    }

    if (block_size == 256) {
        const dim3 block_dims(256, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params{grid, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, ctx.stream()};
        rms_norm_launch_cols<256, 4>(ncols, [&](auto cols) {
            ggml_cuda_kernel_launch(rms_norm_pre_add_f32<256, decltype(cols)::value, gated>, launch_params, a_d, b_d, sum_d, dst_d, ncols, eps, w_d,
                (int64_t) (w->nb[1]/ts_w), (int64_t) (w->nb[2]/ts_w), (int64_t) (w->nb[3]/ts_w),
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, c_d, g_d, q8_d, nq8, flags);
        });
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params{grid, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, ctx.stream()};
        rms_norm_launch_cols<1024, 8>(ncols, [&](auto cols) {
            ggml_cuda_kernel_launch(rms_norm_pre_add_f32<1024, decltype(cols)::value, gated>, launch_params, a_d, b_d, sum_d, dst_d, ncols, eps, w_d,
                (int64_t) (w->nb[1]/ts_w), (int64_t) (w->nb[2]/ts_w), (int64_t) (w->nb[3]/ts_w),
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, c_d, g_d, q8_d, nq8, flags);
        });
    }
}

// GGML_CUDA_AR_FOLD_TEST=1: a row the polling kernel of a fold can take runs it on lines this device pushes to itself (a
//   fold of one rank), so that test-backend-ops reaches it on one device; =2 takes the instances that prefetch. The lines
//   of each device are made at first use.
static int ggml_cuda_ar_fold_test_mode() {
    static const char * env  = getenv("GGML_CUDA_AR_FOLD_TEST");
    static const int    mode = env == nullptr ? 0 : (atoi(env) == 2 ? 2 : 1);
    return mode;
}

// the lines of such a fold of one rank, with the rows of x pushed into them
static ggml_cuda_ar_fold_args ggml_cuda_ar_fold_test_push(ggml_backend_cuda_context & ctx, const ggml_tensor * x) {
    constexpr int64_t ne_max = GGML_CUDA_ROW_SPLIT_MT_ROWS*8*1024;
    static uint4 *        ll[GGML_CUDA_MAX_DEVICES]     = {};
    static unsigned int * ll_seq[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(ggml_nelements(x) <= ne_max && ggml_is_contiguous(x));
    ggml_cuda_ar_fold_args ar;
    ar.ll_stride = 2*ne_max/4;
    if (ll[ctx.device] == nullptr) {
        const size_t nb_seq = ne_max/4/GGML_CUDA_P2P_AR_LL_NTHREADS;
        CUDA_CHECK(cudaMalloc(&ll[ctx.device], GGML_CUDA_P2P_AR_NSLOTS*ar.ll_stride*sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&ll_seq[ctx.device], nb_seq*sizeof(unsigned int)));
        CUDA_CHECK(cudaMemsetAsync(ll[ctx.device], 0, GGML_CUDA_P2P_AR_NSLOTS*ar.ll_stride*sizeof(uint4), ctx.stream()));
        CUDA_CHECK(cudaMemsetAsync(ll_seq[ctx.device], 0, nb_seq*sizeof(unsigned int), ctx.stream()));
    }
    ar.ll[0]  = ll[ctx.device];
    ar.own    = ll[ctx.device];
    ar.ll_seq = ll_seq[ctx.device];
    ar.rank   = 0;
    ar.n_devs = 1;

    ggml_cuda_ar_fold_launch_push(ar, (const float *) x->data, ggml_nelements(x), ctx.stream());
    return ar;
}

void ggml_cuda_op_rms_norm_pre_add(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms_norm, ggml_tensor * mul) {
    // the test of the fold: the first input of the add is the reduced tensor
    ggml_tensor * t = add->src[0];
    if (ggml_cuda_ar_fold_test_mode() != 0 && ggml_cuda_rms_norm_pre_add_ar_supported(add, rms_norm, mul, t)) {
        const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        ggml_cuda_l2_prefetch_args pf;
        pf.ptr[0]   = (const char *) w->data;
        pf.bytes[0] = (int) ggml_nbytes(w);
        ggml_cuda_op_rms_norm_pre_add_ar(ctx, add, rms_norm, mul, ggml_cuda_ar_fold_test_push(ctx, t), t,
            ggml_cuda_ar_fold_test_mode() == 2 ? &pf : nullptr);
        return;
    }
    rms_norm_pre_add_cuda<false>(ctx, (const float *) add->src[0]->data, (const float *) add->src[1]->data, nullptr, nullptr,
                                 add, rms_norm, mul);
}

// rms_norm_launch_cols without the column loop (n = 0), up to n_max columns per thread
template <int block_size, int n_max, int n = 1, typename F>
static void rms_norm_pre_add_ar_cols(const int ncols, F && launch) {
    if constexpr (n < n_max) {
        if (ncols > n*block_size) {
            rms_norm_pre_add_ar_cols<block_size, n_max, n + 1>(ncols, launch);
            return;
        }
    }
    launch(std::integral_constant<int, n>());
}

bool ggml_cuda_rms_norm_pre_add_ar_supported(const ggml_tensor * add, const ggml_tensor * rms_norm, const ggml_tensor * mul,
        const ggml_tensor * t) {
    const int ncols      = add->ne[0];
    const int block_size = ncols < 1024 ? 256 : 1024;
    // up to GGML_CUDA_ROW_SPLIT_MT_ROWS rows of the 1024-thread layout (rms_norm_pre_add_ar_rows_f32, the rows of a draft's
    //   verify batch; GGML_CUDA_NO_AR_FOLD_MT=1 keeps one)
    static const bool no_mt = getenv("GGML_CUDA_NO_AR_FOLD_MT") != nullptr;
    const int64_t max_rows = no_mt || block_size != 1024 ? 1 : GGML_CUDA_ROW_SPLIT_MT_ROWS;
    if (!ggml_cuda_should_fuse_rms_norm_pre_add(add, rms_norm, mul) || ggml_nrows(add) > max_rows || add->ne[0] % 4 != 0) {
        return false;
    }
    const auto is_t = [&](const ggml_tensor * x) {
        return x->data == t->data && ggml_are_same_shape(x, t) && ggml_is_contiguous(x);
    };
    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    // the row in registers: up to 4 columns per thread of one block of 256, 8 per thread of the 1024-thread layout split
    //   over blocks
    return (is_t(add->src[0]) != is_t(add->src[1])) && ggml_is_contiguous(w) && ggml_nelements(w) == ncols &&
        ncols <= (block_size == 256 ? 4 : 8)*block_size;
}

void ggml_cuda_op_rms_norm_pre_add_ar(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms_norm, ggml_tensor * mul,
        const ggml_cuda_ar_fold_args & ar, ggml_tensor * t, const ggml_cuda_l2_prefetch_args * pf) {
    const ggml_tensor * b = add->src[0]->data == t->data ? add->src[1] : add->src[0];
    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const int ncols      = add->ne[0];
    const int nrows      = (int) ggml_nrows(add);
    const int block_size = ncols < 1024 ? 256 : 1024;

    // the sum is written into t too unless an output sits on it (t is then dead after the add)
    float * t_d = ggml_cuda_tensors_overlap(t, add) || ggml_cuda_tensors_overlap(t, mul) ? nullptr : (float *) t->data;

    // the q8_1 copy for the matmul that reads the output, as rms_norm_pre_add_cuda writes it; rows at the padded stride
    block_q8_1 * q8_d = nullptr;
    int          nq8  = 0;
    if (ctx.q8_1_emit == mul && ggml_is_contiguous(mul)) {
        int64_t ne_padded = 0;
        q8_d = (block_q8_1 *) ctx.q8_1_emit_alloc(mul, ne_padded, nrows);
        nq8  = (int) (ne_padded / QK8_1);
    }

    // the rows of a batch, each in its own 16 blocks as rms_norm_pre_add_ar_lean_f32 runs one
    if (nrows > 1) {
        constexpr int nsplit     = 16;
        constexpr int lean_block = 256;
        GGML_ASSERT(block_size == 1024 && ncols <= 8*block_size && nrows <= GGML_CUDA_ROW_SPLIT_MT_ROWS);
        const ggml_cuda_kernel_launch_params launch_params{dim3(nsplit, nrows, 1), dim3(lean_block, 1, 1), 0, ctx.stream()};
        rms_norm_pre_add_ar_cols<1024, 8>(ncols, [&](auto cols) {
            constexpr int n = decltype(cols)::value;
            GGML_ASSERT(nq8 <= n*1024/QK8_1);
            ggml_cuda_kernel_launch(rms_norm_pre_add_ar_rows_f32<1024, n, nsplit, lean_block>, launch_params, ar,
                (const float *) b->data, (float *) add->data, (float *) mul->data, t_d, ncols, eps, (const float *) w->data,
                q8_d, nq8, ctx.block_flags_get());
        });
        return;
    }

    // the 1024-thread layout over 16 blocks of 64 threads: one block (and each q8_1 block) polling the whole row was bound
    //   by its SM's loads, 4 ranks x 8 bytes per value (Ornith, 2048 values: tg +1.6%; Qwen3.8-27B, 5120: the fold went
    //   from 4% slower than none to 0.9% faster)
    // each block of 64 threads of that layout the first warps of 256 that share its loads, lines and q8_1 blocks (see
    //   rms_norm_pre_add_ar_lean_f32): Ornith tg +0.5%, Sage-A1.5 +1.0% (d0), Qwen3.8-27B +0.45% (d8192).
    //   GGML_CUDA_NO_AR_FOLD_LEAN=1 turns it off.
    static const bool no_lean = getenv("GGML_CUDA_NO_AR_FOLD_LEAN") != nullptr;
    if (block_size == 1024 && !no_lean) {
        constexpr int nsplit     = 16;
        constexpr int lean_block = 256;
        GGML_ASSERT(ncols <= 8*block_size);
        const ggml_cuda_kernel_launch_params launch_params{dim3(nsplit, 1, 1), dim3(lean_block, 1, 1), 0, ctx.stream()};
        rms_norm_pre_add_ar_cols<1024, 8>(ncols, [&](auto cols) {
            constexpr int n = decltype(cols)::value;
            GGML_ASSERT(nq8 <= n*1024/QK8_1);
            if (pf != nullptr) {
                ggml_cuda_kernel_launch(rms_norm_pre_add_ar_lean_f32<1024, n, nsplit, lean_block, true>, launch_params, ar,
                    (const float *) b->data, (float *) add->data, (float *) mul->data, t_d, ncols, eps, (const float *) w->data,
                    q8_d, nq8, ctx.block_flags_get(), *pf);
            } else {
                ggml_cuda_kernel_launch(rms_norm_pre_add_ar_lean_f32<1024, n, nsplit, lean_block, false>, launch_params, ar,
                    (const float *) b->data, (float *) add->data, (float *) mul->data, t_d, ncols, eps, (const float *) w->data,
                    q8_d, nq8, ctx.block_flags_get(), ggml_cuda_no_args{});
            }
        });
        return;
    }
    if (block_size == 1024) {
        constexpr int nsplit = 16;
        GGML_ASSERT(ncols <= 8*block_size);
        const ggml_cuda_kernel_launch_params launch_params{dim3(nsplit, 1, 1), dim3(block_size/nsplit, 1, 1), 0, ctx.stream()};
        rms_norm_pre_add_ar_cols<1024, 8>(ncols, [&](auto cols) {
            constexpr int n = decltype(cols)::value;
            if (pf != nullptr) {
                ggml_cuda_kernel_launch(rms_norm_pre_add_ar_split_f32<1024, n, nsplit, true>, launch_params, ar,
                    (const float *) b->data, (float *) add->data, (float *) mul->data, t_d, ncols, eps, (const float *) w->data,
                    q8_d, nq8, ctx.block_flags_get(), *pf);
            } else {
                ggml_cuda_kernel_launch(rms_norm_pre_add_ar_split_f32<1024, n, nsplit, false>, launch_params, ar,
                    (const float *) b->data, (float *) add->data, (float *) mul->data, t_d, ncols, eps, (const float *) w->data,
                    q8_d, nq8, ctx.block_flags_get(), ggml_cuda_no_args{});
            }
        });
        return;
    }

    // the blocks of the q8_1 copy always tell block 0 they have polled, which then moves the sequence numbers on
    unsigned int * flags = nullptr;
    dim3 grid(1, 1, 1);
    if (q8_d != nullptr) {
        grid.x = 1 + (nq8 + block_size/WARP_SIZE - 1) / (block_size/WARP_SIZE);
        flags  = ctx.block_flags_get();
    }

    GGML_ASSERT(ncols <= 4*block_size);
    const ggml_cuda_kernel_launch_params launch_params{grid, dim3(block_size, 1, 1), 32 * sizeof(float), ctx.stream()};
    rms_norm_pre_add_ar_cols<256, 4>(ncols, [&](auto cols) {
        ggml_cuda_kernel_launch(rms_norm_pre_add_ar_f32<256, decltype(cols)::value>, launch_params, ar,
            (const float *) b->data, (float *) add->data, (float *) mul->data, t_d, ncols, eps, (const float *) w->data,
            q8_d, nq8, flags);
    });
}

// the inputs of the gated chain: a the routed experts, c the shared expert, g its gate, b the residual
static bool ggml_cuda_rms_norm_pre_add_gated_srcs(const ggml_tensor * sigmoid, const ggml_tensor * mul_gate,
                                                  const ggml_tensor * add_shexp, const ggml_tensor * add,
                                                  const ggml_tensor *& a, const ggml_tensor *& b, const ggml_tensor *& c,
                                                  const ggml_tensor *& g) {
    if (sigmoid->op != GGML_OP_UNARY || ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID || mul_gate->op != GGML_OP_MUL ||
            add_shexp->op != GGML_OP_ADD || add->op != GGML_OP_ADD) {
        return false;
    }
    c = mul_gate->src[0] == sigmoid ? mul_gate->src[1] : (mul_gate->src[1] == sigmoid ? mul_gate->src[0] : nullptr);
    a = add_shexp->src[0] == mul_gate ? add_shexp->src[1] : (add_shexp->src[1] == mul_gate ? add_shexp->src[0] : nullptr);
    b = add->src[0] == add_shexp ? add->src[1] : (add->src[1] == add_shexp ? add->src[0] : nullptr);
    g = sigmoid->src[0];
    return c != nullptr && c != sigmoid && a != nullptr && a != mul_gate && b != nullptr && b != add_shexp;
}

bool ggml_cuda_should_fuse_rms_norm_pre_add_gated(const ggml_tensor * sigmoid, const ggml_tensor * mul_gate, const ggml_tensor * add_shexp,
                                                  const ggml_tensor * add, const ggml_tensor * rms_norm, const ggml_tensor * mul) {
    const ggml_tensor * a;
    const ggml_tensor * b;
    const ggml_tensor * c;
    const ggml_tensor * g;
    if (!ggml_cuda_rms_norm_pre_add_gated_srcs(sigmoid, mul_gate, add_shexp, add, a, b, c, g) ||
            rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rms_norm->src[0] != add) {
        return false;
    }
    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : (mul->src[1] == rms_norm ? mul->src[0] : nullptr);
    if (w == nullptr || w == rms_norm) {
        return false;
    }
    for (const ggml_tensor * t : { a, b, c, g, w, sigmoid, mul_gate, add_shexp, add, rms_norm, mul }) {
        if (t->type != GGML_TYPE_F32) {
            return false;
        }
    }
    // one gate value per row; the outputs as in ggml_cuda_should_fuse_rms_norm_pre_add, and neither may touch g or w,
    //   which every thread of the row reads
    return ggml_are_same_shape(a, add) && ggml_are_same_shape(b, add) && ggml_are_same_shape(c, add) &&
        ggml_are_same_shape(mul, add) && g->ne[0] == 1 && ggml_nelements(g) == ggml_nrows(add) && ggml_is_contiguous(g) &&
        ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(c) && ggml_is_contiguous(add) &&
        ggml_is_contiguous(mul) && w->nb[0] == sizeof(float) && ggml_can_repeat(w, add) &&
        add->ne[1] <= INT_MAX && add->ne[2] <= 65535 && add->ne[3] <= 65535 &&
        ggml_cuda_same_or_disjoint(add, a) && ggml_cuda_same_or_disjoint(add, b) && ggml_cuda_same_or_disjoint(add, c) &&
        ggml_cuda_same_or_disjoint(mul, a) && ggml_cuda_same_or_disjoint(mul, b) && ggml_cuda_same_or_disjoint(mul, c) &&
        ggml_cuda_same_or_disjoint(mul, add) && !ggml_cuda_tensors_overlap(add, g) && !ggml_cuda_tensors_overlap(mul, g) &&
        !ggml_cuda_tensors_overlap(add, w) && !ggml_cuda_tensors_overlap(mul, w);
}

void ggml_cuda_op_rms_norm_pre_add_gated(ggml_backend_cuda_context & ctx, ggml_tensor * sigmoid, ggml_tensor * mul_gate,
                                         ggml_tensor * add_shexp, ggml_tensor * add, ggml_tensor * rms_norm, ggml_tensor * mul) {
    const ggml_tensor * a;
    const ggml_tensor * b;
    const ggml_tensor * c;
    const ggml_tensor * g;
    GGML_ASSERT(ggml_cuda_rms_norm_pre_add_gated_srcs(sigmoid, mul_gate, add_shexp, add, a, b, c, g));
    rms_norm_pre_add_cuda<true>(ctx, (const float *) a->data, (const float *) b->data, (const float *) c->data,
                                (const float *) g->data, add, rms_norm, mul);
}

// the other operand of a binary op whose one operand is t, or nullptr
static const ggml_tensor * ggml_cuda_other_src(const ggml_tensor * op, const ggml_tensor * t) {
    return op->src[0] == t ? op->src[1] : (op->src[1] == t ? op->src[0] : nullptr);
}

bool ggml_cuda_should_fuse_rms_norm_add_rms_norm(const ggml_tensor * norm1, const ggml_tensor * mul1, const ggml_tensor * add,
                                                 const ggml_tensor * scale, const ggml_tensor * norm2, const ggml_tensor * mul2,
                                                 const ggml_tensor * scale2) {
    if (norm1->op != GGML_OP_RMS_NORM || mul1->op != GGML_OP_MUL || add->op != GGML_OP_ADD ||
            (scale != nullptr && scale->op != GGML_OP_MUL) || norm2->op != GGML_OP_RMS_NORM || mul2->op != GGML_OP_MUL) {
        return false;
    }
    // the router input of a gemma4 MoE block, rms_norm(y) * s * w: a scalar SCALE without bias between norm and weight
    if (scale2 != nullptr && (scale2->op != GGML_OP_SCALE || scale2->src[0] != norm2 || scale2->type != GGML_TYPE_F32 ||
            ggml_get_op_params_f32(scale2, 1) != 0.0f || !ggml_are_same_shape(scale2, norm2))) {
        return false;
    }
    const ggml_tensor * norm2_out = scale2 != nullptr ? scale2 : norm2;
    const ggml_tensor * y  = scale != nullptr ? scale : add;
    const ggml_tensor * x  = norm1->src[0];
    const ggml_tensor * w1 = ggml_cuda_other_src(mul1, norm1);
    const ggml_tensor * r  = ggml_cuda_other_src(add, mul1);
    const ggml_tensor * s  = scale != nullptr ? ggml_cuda_other_src(scale, add) : nullptr;
    const ggml_tensor * w2 = ggml_cuda_other_src(mul2, norm2_out);
    if (w1 == nullptr || w1 == norm1 || r == nullptr || r == mul1 || (scale != nullptr && (s == nullptr || s == add)) ||
            norm2->src[0] != y || w2 == nullptr || w2 == norm2_out) {
        return false;
    }
    for (const ggml_tensor * t : { x, w1, r, w2, norm1, mul1, add, norm2, mul2 }) {
        if (t->type != GGML_TYPE_F32) {
            return false;
        }
    }
    const int64_t ncols = x->ne[0];
    if (scale != nullptr && (s->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(s) ||
            !(ggml_nelements(s) == 1 || (s->ne[0] == ncols && ggml_nelements(s) == ncols)) || !ggml_are_same_shape(scale, x))) {
        return false;
    }
    // rows held in registers (at most 8 columns per thread), weights of one row, and outputs that sit exactly on an
    //   input or apart from it: blocks of other rows still read their rows when this one writes
    return ncols <= 8*1024 && ggml_is_contiguous(x) && ggml_is_contiguous(r) && ggml_are_same_shape(r, x) &&
        ggml_are_same_shape(add, x) && ggml_are_same_shape(mul2, x) && ggml_is_contiguous(y) && ggml_is_contiguous(mul2) &&
        ggml_is_contiguous(w1) && ggml_nelements(w1) == ncols && ggml_is_contiguous(w2) && ggml_nelements(w2) == ncols &&
        x->ne[1] <= INT_MAX && x->ne[2] <= 65535 && x->ne[3] <= 65535 &&
        ggml_cuda_same_or_disjoint(y, x) && ggml_cuda_same_or_disjoint(y, r) && ggml_cuda_same_or_disjoint(mul2, x) &&
        ggml_cuda_same_or_disjoint(mul2, r) && !ggml_cuda_tensors_overlap(y, mul2) &&
        !ggml_cuda_tensors_overlap(y, w1) && !ggml_cuda_tensors_overlap(y, w2) &&
        !ggml_cuda_tensors_overlap(mul2, w1) && !ggml_cuda_tensors_overlap(mul2, w2) &&
        (s == nullptr || (!ggml_cuda_tensors_overlap(y, s) && !ggml_cuda_tensors_overlap(mul2, s)));
}

bool ggml_cuda_should_fuse_rms_norm_pair_add(const ggml_tensor * norm_a, const ggml_tensor * mul_a, const ggml_tensor * norm_b,
                                             const ggml_tensor * mul_b, const ggml_tensor * add_ab, const ggml_tensor * norm1,
                                             const ggml_tensor * y, const ggml_tensor * mul2) {
    if (norm_a->op != GGML_OP_RMS_NORM || mul_a->op != GGML_OP_MUL || norm_b->op != GGML_OP_RMS_NORM ||
            mul_b->op != GGML_OP_MUL || add_ab->op != GGML_OP_ADD || norm1->src[0] != add_ab) {
        return false;
    }
    const ggml_tensor * a  = norm_a->src[0];
    const ggml_tensor * b  = norm_b->src[0];
    const ggml_tensor * wa = ggml_cuda_other_src(mul_a, norm_a);
    const ggml_tensor * wb = ggml_cuda_other_src(mul_b, norm_b);
    if (wa == nullptr || wa == norm_a || wb == nullptr || wb == norm_b ||
            !((add_ab->src[0] == mul_a && add_ab->src[1] == mul_b) || (add_ab->src[0] == mul_b && add_ab->src[1] == mul_a))) {
        return false;
    }
    const int64_t ncols = add_ab->ne[0];
    for (const ggml_tensor * t : { a, b, wa, wb, norm_a, mul_a, norm_b, mul_b, add_ab }) {
        if (t->type != GGML_TYPE_F32) {
            return false;
        }
    }
    // a and b are read before the first reduction, as x is: an output may sit exactly on them
    return ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_are_same_shape(a, add_ab) && ggml_are_same_shape(b, add_ab) &&
        ggml_are_same_shape(mul_a, add_ab) && ggml_are_same_shape(mul_b, add_ab) &&
        ggml_is_contiguous(wa) && ggml_nelements(wa) == ncols && ggml_is_contiguous(wb) && ggml_nelements(wb) == ncols &&
        ggml_cuda_same_or_disjoint(y, a) && ggml_cuda_same_or_disjoint(y, b) && ggml_cuda_same_or_disjoint(mul2, a) &&
        ggml_cuda_same_or_disjoint(mul2, b) && !ggml_cuda_tensors_overlap(y, wa) && !ggml_cuda_tensors_overlap(y, wb) &&
        !ggml_cuda_tensors_overlap(mul2, wa) && !ggml_cuda_tensors_overlap(mul2, wb);
}

bool ggml_cuda_rms_norm_add_rms_norm_ar_supported(const ggml_tensor * norm1, const ggml_tensor * mul1, const ggml_tensor * add,
                                                  const ggml_tensor * scale, const ggml_tensor * norm2, const ggml_tensor * mul2,
                                                  const ggml_tensor * t) {
    if (!ggml_cuda_should_fuse_rms_norm_add_rms_norm(norm1, mul1, add, scale, norm2, mul2)) {
        return false;
    }
    const ggml_tensor * x  = norm1->src[0];
    const ggml_tensor * w1 = ggml_cuda_other_src(mul1, norm1);
    const ggml_tensor * r  = ggml_cuda_other_src(add, mul1);
    const ggml_tensor * s  = scale != nullptr ? ggml_cuda_other_src(scale, add) : nullptr;
    const ggml_tensor * w2 = ggml_cuda_other_src(mul2, norm2);
    const int64_t ncols = x->ne[0];
    const auto aligned = [](const ggml_tensor * a) { return (uintptr_t) a->data % 16 == 0; };
    // up to GGML_CUDA_ROW_SPLIT_MT_ROWS rows (rms_norm_add_rms_norm_ar_rows_f32, GGML_CUDA_NO_AR_FOLD_MT=1 keeps one)
    static const bool no_mt = getenv("GGML_CUDA_NO_AR_FOLD_MT") != nullptr;
    const int64_t max_rows = no_mt ? 1 : GGML_CUDA_ROW_SPLIT_MT_ROWS;
    // one row of the 1024-thread layout in registers (up to 8 columns per thread) whose x is t, the inputs read as float4s;
    //   the other inputs are read, and t is not written before the kernel
    return ggml_nrows(x) <= max_rows && ncols >= 1024 && ncols <= 8*1024 && ncols % 4 == 0 && x->data == t->data &&
        ggml_are_same_shape(x, t) && ggml_is_contiguous(t) && aligned(w1) && aligned(r) && aligned(w2) &&
        (s == nullptr || ggml_nelements(s) == 1 || aligned(s)) && !ggml_cuda_tensors_overlap(t, w1) &&
        !ggml_cuda_tensors_overlap(t, r) && !ggml_cuda_tensors_overlap(t, w2) && (s == nullptr || !ggml_cuda_tensors_overlap(t, s));
}

void ggml_cuda_op_rms_norm_add_rms_norm_ar(ggml_backend_cuda_context & ctx, ggml_tensor * norm1, ggml_tensor * mul1, ggml_tensor * add,
                                           ggml_tensor * scale, ggml_tensor * norm2, ggml_tensor * mul2,
                                           const ggml_cuda_ar_fold_args & ar, ggml_tensor * t) {
    const ggml_tensor * w1 = ggml_cuda_other_src(mul1, norm1);
    const ggml_tensor * r  = ggml_cuda_other_src(add, mul1);
    const ggml_tensor * s  = scale != nullptr ? ggml_cuda_other_src(scale, add) : nullptr;
    const ggml_tensor * w2 = ggml_cuda_other_src(mul2, norm2);
    ggml_tensor       * y  = scale != nullptr ? scale : add;

    float eps1 = 0.0f;
    float eps2 = 0.0f;
    memcpy(&eps1, norm1->op_params, sizeof(float));
    memcpy(&eps2, norm2->op_params, sizeof(float));
    GGML_ASSERT(eps1 >= 0.0f && eps2 >= 0.0f);

    const int  ncols     = norm1->src[0]->ne[0];
    const int  nrows     = (int) ggml_nrows(norm1->src[0]);
    const bool s_per_col = s != nullptr && ggml_nelements(s) > 1;

    // the sum is written into t too unless an output sits on it (t is then dead after the norm)
    float * t_d = t == nullptr || ggml_cuda_tensors_overlap(t, y) || ggml_cuda_tensors_overlap(t, mul2) ? nullptr : (float *) t->data;

    // the q8_1 copy for the matmul that reads the output, see ggml_cuda_q8_1_request; rows at the padded stride
    block_q8_1 * q8_d = nullptr;
    int          nq8  = 0;
    if (ctx.q8_1_emit == mul2 && ggml_is_contiguous(mul2)) {
        int64_t ne_padded = 0;
        q8_d = (block_q8_1 *) ctx.q8_1_emit_alloc(mul2, ne_padded, nrows);
        nq8  = (int) (ne_padded / QK8_1);
    }

    // the 1024-thread layout over 16 blocks, its 64 threads the first two warps of 256; a block row per row
    constexpr int nsplit     = 16;
    constexpr int block_size = 256;
    GGML_ASSERT(ncols >= 1024 && ncols <= 8*1024 && nrows >= 1 && nrows <= GGML_CUDA_ROW_SPLIT_MT_ROWS);
    const ggml_cuda_kernel_launch_params launch_params{dim3(nsplit, nrows, 1), dim3(block_size, 1, 1), 0, ctx.stream()};
    rms_norm_pre_add_ar_cols<1024, 8>(ncols, [&](auto cols) {
        constexpr int n = decltype(cols)::value;
        GGML_ASSERT(q8_d == nullptr || nq8 <= n*1024/QK8_1);
        if (nrows > 1) {
            ggml_cuda_kernel_launch(rms_norm_add_rms_norm_ar_rows_f32<1024, n, nsplit, block_size>, launch_params, ar,
                (const float *) w1->data, (const float *) r->data, s != nullptr ? (const float *) s->data : nullptr,
                (const float *) w2->data, (float *) y->data, (float *) mul2->data, t_d, ncols, eps1, eps2, s_per_col, q8_d, nq8,
                ctx.block_flags_get());
            return;
        }
        ggml_cuda_kernel_launch(rms_norm_add_rms_norm_ar_split_f32<1024, n, nsplit, block_size>, launch_params, ar,
            (const float *) w1->data, (const float *) r->data, s != nullptr ? (const float *) s->data : nullptr,
            (const float *) w2->data, (float *) y->data, (float *) mul2->data, t_d, ncols, eps1, eps2, s_per_col, q8_d, nq8,
            ctx.block_flags_get());
    });
}

// the test of the fold, see ggml_cuda_ar_fold_test_mode
static bool ggml_cuda_rms_norm_add_rms_norm_ar_test(ggml_backend_cuda_context & ctx, ggml_tensor * norm1, ggml_tensor * mul1,
                                                    ggml_tensor * add, ggml_tensor * scale, ggml_tensor * norm2, ggml_tensor * mul2) {
    ggml_tensor * x = norm1->src[0];
    if (ggml_cuda_ar_fold_test_mode() == 0 || !ggml_cuda_rms_norm_add_rms_norm_ar_supported(norm1, mul1, add, scale, norm2, mul2, x)) {
        return false;
    }
    ggml_cuda_op_rms_norm_add_rms_norm_ar(ctx, norm1, mul1, add, scale, norm2, mul2, ggml_cuda_ar_fold_test_push(ctx, x), nullptr);
    return true;
}

void ggml_cuda_op_rms_norm_add_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * norm1, ggml_tensor * mul1, ggml_tensor * add,
                                        ggml_tensor * scale, ggml_tensor * norm2, ggml_tensor * mul2,
                                        const ggml_tensor * norm_a, const ggml_tensor * mul_a,
                                        const ggml_tensor * norm_b, const ggml_tensor * mul_b,
                                        const ggml_tensor * scale2) {
    if (norm_a == nullptr && scale2 == nullptr && ggml_cuda_rms_norm_add_rms_norm_ar_test(ctx, norm1, mul1, add, scale, norm2, mul2)) {
        return;
    }
    const ggml_tensor * x  = norm1->src[0];
    const ggml_tensor * w1 = ggml_cuda_other_src(mul1, norm1);
    const ggml_tensor * r  = ggml_cuda_other_src(add, mul1);
    const ggml_tensor * s  = scale != nullptr ? ggml_cuda_other_src(scale, add) : nullptr;
    const ggml_tensor * w2 = ggml_cuda_other_src(mul2, scale2 != nullptr ? scale2 : norm2);
    const float out_scale  = scale2 != nullptr ? ggml_get_op_params_f32(scale2, 0) : 1.0f;
    ggml_tensor       * y  = scale != nullptr ? scale : add;

    float eps1 = 0.0f;
    float eps2 = 0.0f;
    memcpy(&eps1, norm1->op_params, sizeof(float));
    memcpy(&eps2, norm2->op_params, sizeof(float));
    GGML_ASSERT(eps1 >= 0.0f && eps2 >= 0.0f);

    const bool has_pre = norm_a != nullptr;
    rms_norm_pre_pair pre;
    if (has_pre) {
        pre.a  = (const float *) norm_a->src[0]->data;
        pre.b  = (const float *) norm_b->src[0]->data;
        pre.wa = (const float *) ggml_cuda_other_src(mul_a, norm_a)->data;
        pre.wb = (const float *) ggml_cuda_other_src(mul_b, norm_b)->data;
        memcpy(&pre.eps_a, norm_a->op_params, sizeof(float));
        memcpy(&pre.eps_b, norm_b->op_params, sizeof(float));
    }

    const int  ncols     = x->ne[0];
    const bool s_per_col = s != nullptr && ggml_nelements(s) > 1;
    const dim3 blocks_num(x->ne[1], x->ne[2], x->ne[3]);

    // the q8_1 copy for the matmul that reads the output, see ggml_cuda_q8_1_request and rms_norm_pre_add_f32
    const int      block_size = ncols < 1024 ? 256 : 1024;
    block_q8_1   * q8_d  = nullptr;
    int            nq8   = 0;
    unsigned int * flags = nullptr;
    dim3 grid = blocks_num;
    if (ctx.q8_1_emit == mul2 && ggml_nrows(mul2) == 1 && ggml_is_contiguous(mul2) && ncols <= 8*block_size) {
        int64_t ne_padded = 0;
        q8_d   = (block_q8_1 *) ctx.q8_1_emit_alloc(mul2, ne_padded);
        nq8    = (int) (ne_padded / QK8_1);
        grid.x = 1 + (nq8 + block_size/WARP_SIZE - 1) / (block_size/WARP_SIZE);
        const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
            const char * a0 = (const char *) a->data;
            const char * b0 = (const char *) b->data;
            return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
        };
        const ggml_tensor * ins[4] = { has_pre ? norm_a->src[0] : x, has_pre ? norm_b->src[0] : nullptr, r, s };
        for (const ggml_tensor * in : ins) {
            if (in != nullptr && (overlaps(in, y) || overlaps(in, mul2))) {
                flags = ctx.block_flags_get();
            }
        }
    }

    // one row of the 1024-thread kernel over 8 blocks (see rms_norm_add_rms_norm_f32) for rows of more than 4 columns per
    //   thread: Muse-Glimmer (6656 columns) 8.0 -> 6.3 us in situ under CUDA graphs. Not with the q8_1 copy, whose
    //   blocks of 32 each warp would then quantize in turn (gemma-4-31B 7.9 -> 9.1 us), nor for rows of 3 columns per
    //   thread (Goetia's 2816: 4.3 -> 6.0 us). GGML_CUDA_NO_NORM_SPLIT=1 turns it off.
    static const bool no_split = getenv("GGML_CUDA_NO_NORM_SPLIT") != nullptr;
    const int nsplit = !no_split && ggml_nrows(x) == 1 && block_size == 1024 && ncols > 4*1024 && q8_d == nullptr ? 8 : 1;
    if (nsplit > 1) {
        grid  = dim3(nsplit, 1, 1);
        flags = ctx.block_flags_get();
    }

    const auto launch = [&](auto has_scale, auto block_size, auto cols) {
        constexpr int nc = decltype(cols)::value;
        if constexpr (nc > 0) {
            constexpr int bs = decltype(block_size)::value;
            constexpr bool hs = decltype(has_scale)::value;
            const auto run = [&](auto kernel, const int threads) {
                const ggml_cuda_kernel_launch_params launch_params{grid, dim3(threads, 1, 1), 128 * sizeof(float), ctx.stream()};
                ggml_cuda_kernel_launch(kernel, launch_params,
                    (const float *) x->data, (const float *) w1->data, (const float *) r->data,
                    s != nullptr ? (const float *) s->data : nullptr, (const float *) w2->data, (float *) y->data,
                    (float *) mul2->data, ncols, eps1, eps2, s_per_col, q8_d, nq8, flags, pre, out_scale);
            };
            if constexpr (bs == 1024 && nc > 4) {
                if (nsplit == 8) {
                    run(has_pre ? rms_norm_add_rms_norm_f32<128, nc, hs, true, 8> : rms_norm_add_rms_norm_f32<128, nc, hs, false, 8>, 128);
                    return;
                }
            }
            run(has_pre ? rms_norm_add_rms_norm_f32<bs, nc, hs, true> : rms_norm_add_rms_norm_f32<bs, nc, hs, false>, bs);
        } else {
            GGML_ABORT("fatal error");
        }
    };
    // the block size rms_norm_f32 would pick, which fixes the order of the reductions
    const auto with_scale = [&](auto has_scale) {
        if (ncols < 1024) {
            rms_norm_launch_cols<256, 4>(ncols, [&](auto cols) { launch(has_scale, std::integral_constant<int, 256>(), cols); });
        } else {
            rms_norm_launch_cols<1024, 8>(ncols, [&](auto cols) { launch(has_scale, std::integral_constant<int, 1024>(), cols); });
        }
    };
    if (s != nullptr) {
        with_scale(std::true_type());
    } else {
        with_scale(std::false_type());
    }
}

// the same functions as op_silu and op_sigmoid of unary_gated_op_kernel
static __device__ __forceinline__ float rms_norm_gate_silu(float x) {
    return ggml_cuda_op_silu_single(x);
}

static __device__ __forceinline__ float rms_norm_gate_sigmoid(float x) {
    return ggml_cuda_op_sigmoid_single(x);
}

bool ggml_cuda_should_fuse_rms_norm_gated(const ggml_tensor * rms_norm, const ggml_tensor * mul, const ggml_tensor * unary,
                                          const ggml_tensor * mul_gate) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || unary->op != GGML_OP_UNARY || mul_gate->op != GGML_OP_MUL) {
        return false;
    }
    const ggml_unary_op uop = ggml_get_unary_op(unary);
    if (uop != GGML_UNARY_OP_SILU && uop != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : (mul->src[1] == rms_norm ? mul->src[0] : nullptr);
    if (w == nullptr || w == rms_norm ||
            !((mul_gate->src[0] == mul && mul_gate->src[1] == unary) || (mul_gate->src[0] == unary && mul_gate->src[1] == mul))) {
        return false;
    }
    const ggml_tensor * x = rms_norm->src[0];
    const ggml_tensor * z = unary->src[0];
    for (const ggml_tensor * t : { x, z, w, rms_norm, mul, unary, mul_gate }) {
        if (t->type != GGML_TYPE_F32) {
            return false;
        }
    }
    // a block reads its rows of x twice and writes its row of dst after the reduction, so dst may sit exactly on a
    //   contiguous x or z (ggml-alloc can reuse them once the elided nodes are done) but not partly over one
    return ggml_are_same_shape(mul, rms_norm) && ggml_are_same_shape(z, rms_norm) && ggml_are_same_shape(mul_gate, rms_norm) &&
        x->nb[0] == sizeof(float) && z->nb[0] == sizeof(float) && w->nb[0] == sizeof(float) && ggml_can_repeat(w, rms_norm) &&
        ggml_is_contiguous(mul_gate) && rms_norm->ne[1] <= INT_MAX && rms_norm->ne[2] <= 65535 && rms_norm->ne[3] <= 65535 &&
        ggml_cuda_same_or_disjoint(mul_gate, x) && (mul_gate->data != x->data || ggml_is_contiguous(x)) &&
        ggml_cuda_same_or_disjoint(mul_gate, z) && (mul_gate->data != z->data || ggml_is_contiguous(z)) &&
        !ggml_cuda_tensors_overlap(mul_gate, w);
}

void ggml_cuda_op_rms_norm_gated(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * unary,
                                 ggml_tensor * mul_gate) {
    const ggml_tensor * x = rms_norm->src[0];
    const ggml_tensor * z = unary->src[0];
    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const int ncols = x->ne[0];
    const dim3 blocks_num(x->ne[1], x->ne[2], x->ne[3]);

    const size_t ts = sizeof(float);
    const uint3 mul_ncols_packed     = init_fastdiv_values(w->ne[0]);
    const uint3 mul_nrows_packed     = init_fastdiv_values(w->ne[1]);
    const uint3 mul_nchannels_packed = init_fastdiv_values(w->ne[2]);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(w->ne[3]);

    const auto launch = [&](auto kernel, const int block_size) {
        // the q8_1 copy for the matmul that reads the output, see ggml_cuda_q8_1_request
        block_q8_1 * q8_dst = nullptr;
        if (ctx.q8_1_emit == mul_gate && ncols <= block_size && ncols % QK8_1 == 0 &&
                ggml_nelements(mul_gate) % MATRIX_ROW_PADDING == 0 && ggml_is_contiguous(mul_gate)) {
            // in element order: the matmul's layout for its rows of any length without padding (several tokens too)
            int64_t ne_padded = 0;
            q8_dst = (block_q8_1 *) ctx.q8_1_emit_alloc(mul_gate, ne_padded, ggml_nrows(mul_gate));
            GGML_ASSERT(q8_dst == nullptr || ggml_nelements(mul_gate) % ne_padded == 0);
        }
        const dim3 block_dims(block_size, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, ctx.stream()};
        ggml_cuda_kernel_launch(kernel, launch_params, (const float *) x->data, (const float *) z->data, (float *) mul_gate->data,
            ncols, (int64_t) (x->nb[1]/ts), (int64_t) (x->nb[2]/ts), (int64_t) (x->nb[3]/ts),
            (int64_t) (z->nb[1]/ts), (int64_t) (z->nb[2]/ts), (int64_t) (z->nb[3]/ts), eps, (const float *) w->data,
            (int64_t) (w->nb[1]/ts), (int64_t) (w->nb[2]/ts), (int64_t) (w->nb[3]/ts),
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, q8_dst);
    };
    // the block size rms_norm_f32 would pick, which fixes the order of the reduction
    const bool silu = ggml_get_unary_op(unary) == GGML_UNARY_OP_SILU;
    if (ncols < 1024) {
        if (silu) {
            launch(rms_norm_gated_f32<256, rms_norm_gate_silu>, 256);
        } else {
            launch(rms_norm_gated_f32<256, rms_norm_gate_sigmoid>, 256);
        }
    } else {
        if (silu) {
            launch(rms_norm_gated_f32<1024, rms_norm_gate_silu>, 1024);
        } else {
            launch(rms_norm_gated_f32<1024, rms_norm_gate_sigmoid>, 1024);
        }
    }
}

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float               eps          = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const float *       src0_d  = (const float *) rms_norm_src->data;
    const float *       mul_d   = nullptr;
    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_d   = (float *) mul_tensor->src[1]->data;
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_d   = (float *) mul_tensor->src[0]->data;
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const float *       add_d   = nullptr;
    const ggml_tensor * add_src = nullptr;

    if (add_tensor->src[0] == mul_tensor) {
        add_d   = (float *) add_tensor->src[1]->data;
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_d   = (float *) add_tensor->src[0]->data;
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float *      dst_d  = (float *) add_tensor->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(add_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;

    const int add_ncols     = add_src->ne[0];
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    rms_norm_mul_f32_cuda(src0_d, mul_d,add_d,dst_d,
                          ne00,ne01, ne02, ne03,
                          /*s00*/ s01, s02, s03,
                          /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                          mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                          /*add_s00*/ add_s01, add_s02, add_s03,
                          add_ncols, add_nrows, add_nchannels, add_nsamples,
                          eps, stream);
}

// MUL_MAT(w, RMS_NORM(x)) for one token, a weightless norm and a few f32 rows of a long K: DeepSeek-V4's hyper-connection
//   mixes, 24 rows of the 20480 values of the four streams. As two ops that is a one-block norm of the whole row (7-9 us)
//   and a matvec of 24 blocks (9-10 us). Here the blocks take slices of K: each sums the squares of its slice of x and its
//   partial dot products with the raw x, and the last block to finish (a ticket in block_flags) adds the slices in order
//   and scales the sums, rms_norm(x)*w = (x*w)*rsqrt(mean(x*x) + eps). The scale meets the sum, not each x, so this
//   rounds differently from the two ops.
// A q8_0 w (GLM-5.3's) is dequantized as dequantize_q8_0 does, q*d, and meets the raw f32 x: the matvec of the two ops
//   would read the q8_1 copy of the normalized x instead.
// With hc_post, x is the DSV4_HC_POST (with comb, not gated) of one token right before the norm, n_embd*hc values as one
//   row: each block forms its slice as dsv4_hc_post_f32 does and writes it to that op's dst. n_embd % RMS_NORM_MM_CHUNK
//   == 0, so a block is in one stream.
// With fold, the post weights and the comb of the combine are not read but computed in every block from the mixes of the
//   block's own DSV4_HC_PRE, as the MUL -> ADD -> SIGMOID -> SCALE (mul_add_sigmoid_scale_f32) and the DSV4_HC_COMB
//   before the combine would (dsv4_hc_comb_one, one thread while the weight loads are in flight), and those launches go.
// A combine without comb (hy_v4, hy_v4_flash) has only the post weights to fold, with a second SCALE, and then also the
//   RMS_NORM -> MUL that makes its x, which every block reduces in the order of rms_norm_f32<1024>.
// With hc_pre as well, the launch goes on to the input of the next block: the stream weights of its DSV4_HC_PRE from
//   their slice of the mixes (dsv4_hc_pre_coef_f32), the mix of the streams the blocks wrote and its RMS_NORM -> MUL with
//   the q8_1 copy for the matmul after it, rounded as rms_norm_mul_q8_f32<1024> rounds them. Not in one block (an SM
//   pulls ~10 bytes a cycle, and the streams are 64 KB): every block goes on past a barrier of the whole grid, sums the
//   slices itself and stands in for its share of the threads of that block's layout, whose sums of squares meet past a
//   second barrier in that block's order; then it writes its share of the output. Every block must be resident at once.
#define RMS_NORM_MM_MAX_ROWS 31  // the sum of squares of a slice goes after them, 32 floats a slice
#define RMS_NORM_MM_CHUNK    256
#define RMS_NORM_MM_MAX_BLOCKS 128 // 16 slices for each of the 8 threads of a sum in the last block
#define RMS_NORM_MM_TICKET   3 // in block_flags, after the topk_moe ticket; zero between launches

enum rms_norm_mm_post {
    RMS_NORM_MM_POST_NONE,     // the norm reads x
    RMS_NORM_MM_POST_COMB,     // the DSV4_HC_POST with comb before it
    RMS_NORM_MM_POST_IDENTITY, // the one without
};

#define RMS_NORM_MM_PRE_BLOCK 1024 // the block of rms_norm_mul_q8_f32 the tail rounds as
#define RMS_NORM_MM_PRE_VIRT  (RMS_NORM_MM_PRE_BLOCK/RMS_NORM_MM_CHUNK)
#define RMS_NORM_MM_PRE_MAX_NC 6

// 8 threads per sum of the slices (the rows, then the squares at RMS_NORM_MM_MAX_ROWS), each over every 8th slice with all
//   its loads in flight at once, then a fixed tree; a warp per sum with its loads in turn took 5 us more
//   rows [r0, r1) only, and the squares
static __device__ __forceinline__ void rms_norm_mm_slice_sums(const float * __restrict__ partial, const int r0, const int r1,
        float * __restrict__ sum_s) {
    static_assert(RMS_NORM_MM_CHUNK == 8*(RMS_NORM_MM_MAX_ROWS + 1), "8 threads per sum");
    const int r   = threadIdx.x / 8;
    const int sub = threadIdx.x % 8;
    float t = 0.0f;
    if ((r >= r0 && r < r1) || r == RMS_NORM_MM_MAX_ROWS) {
        float v[RMS_NORM_MM_MAX_BLOCKS/8];
#pragma unroll
        for (int j = 0; j < RMS_NORM_MM_MAX_BLOCKS/8; ++j) {
            const int b = sub + 8*j;
            v[j] = b < (int) gridDim.x ? __ldcg(partial + (size_t) b*(RMS_NORM_MM_MAX_ROWS + 1) + r) : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < RMS_NORM_MM_MAX_BLOCKS/8; ++j) {
            t += v[j];
        }
    }
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        t += __shfl_xor_sync(0xffffffff, t, offset, WARP_SIZE);
    }
    if (sub == 0) {
        sum_s[r] = t;
    }
}

// one column of the DSV4_HC_PRE mix of the streams the blocks wrote (through L2), as dsv4_hc_pre_coef_f32 forms it
static __device__ __forceinline__ float rms_norm_mm_pre_mix(const rms_norm_mm_hc_post & hp, const rms_norm_mm_hc_pre & hq,
        const float * wpre, const int c) {
    float x[DSV4_HC];
#pragma unroll
    for (int ih = 0; ih < DSV4_HC; ++ih) {
        x[ih] = ih < hp.hc ? __ldcg(hp.dst + c*hp.sd0 + ih*hp.sd1) : 0.0f;
    }
    float sum = 0.0f;
#pragma unroll
    for (int ih = 0; ih < DSV4_HC; ++ih) {
        if (ih < hp.hc) {
            sum += x[ih] * wpre[ih];
        }
    }
    return hq.scale * sum;
}

// The hc_pre part of rms_norm_mul_mat_f32 in every block, see there. The partials of the launch follow the slices' in
//   the scratch: the sum of squares of each of the RMS_NORM_MM_PRE_BLOCK threads of rms_norm_mul_q8_f32's layout.
template <int pre_nc, bool ar>
static __device__ __forceinline__ void rms_norm_mm_pre_grid(const float * __restrict__ partial, float * __restrict__ dst,
        const int ncols, const int nrows, const float eps, unsigned int * __restrict__ flags,
        const rms_norm_mm_hc_post & hp, const rms_norm_mm_hc_pre & hq) {
    constexpr int nwarps = RMS_NORM_MM_CHUNK/WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    float * vsum_g = (float *) partial + (size_t) gridDim.x*(RMS_NORM_MM_MAX_ROWS + 1);

    __threadfence();
    ggml_cuda_block_sync(flags, gridDim.x*gridDim.y);
    if constexpr (ar) {
        // every block has polled its lines and read the epoch
        if (blockIdx.x == 0) {
            if (threadIdx.x == 0) {
                *(volatile unsigned int *) (flags + ROW_SPLIT_EPOCH) = *(volatile unsigned int *) (flags + ROW_SPLIT_EPOCH) + 1;
            }
            ggml_cuda_ar_fold_done(hp.ar, hp.n_embd, threadIdx.x);
        }
    }

    __shared__ float sum_s[RMS_NORM_MM_MAX_ROWS + 1];
    __shared__ float wpre_s[DSV4_HC];
    __shared__ float red_s[RMS_NORM_MM_PRE_BLOCK/WARP_SIZE];
    // block 0 writes the mixes, the others want the stream weights' rows
    rms_norm_mm_slice_sums(partial, blockIdx.x == 0 ? 0 : hq.off, blockIdx.x == 0 ? nrows : hq.off + hp.hc, sum_s);
    __syncthreads();
    const float scale = rsqrtf(sum_s[RMS_NORM_MM_MAX_ROWS]/ncols + eps);
    if (blockIdx.x == 0 && threadIdx.x < nrows) {
        dst[threadIdx.x] = sum_s[threadIdx.x]*scale;
    }
    // the stream weights from the mixes as written
    if (threadIdx.x < hp.hc) {
        const int   ih  = threadIdx.x;
        const float mix = sum_s[hq.off + ih]*scale;
        const float sv  = ggml_cuda_op_sigmoid_single(__fadd_rn(__fmul_rn(mix, hq.m[ih % hq.ne_m]), hq.a[ih % hq.ne_a]));
        wpre_s[ih] = hq.ws * sv + hq.wb;
    }
    __syncthreads();

    const int n_embd = hp.n_embd;
    const int n_out  = hq.q8 ? hq.ne_padded : n_embd;
    // this block's output columns, whole q8_1 blocks, and its threads of rms_norm_mul_q8_f32's layout
    const int opb = ((n_out/QK8_1 + gridDim.x - 1)/gridDim.x)*QK8_1;
    const int vpb = (RMS_NORM_MM_PRE_BLOCK + gridDim.x - 1)/gridDim.x;
    float o_h = 0.0f;
    float o_w = 0.0f;
    const int c_out = blockIdx.x*opb + threadIdx.x;
    if (threadIdx.x < opb && c_out < n_embd) {
        o_h = rms_norm_mm_pre_mix(hp, hq, wpre_s, c_out);
        o_w = hq.nw[c_out];
    }
    // the columns vt + i*RMS_NORM_MM_PRE_BLOCK of the layout's threads vt, a thread each, then each one's sum of squares
    //   over them in order
    __shared__ float hv_s[RMS_NORM_MM_CHUNK/2];
    const int iv = threadIdx.x - RMS_NORM_MM_CHUNK/2;
    if (iv >= 0 && iv < vpb*pre_nc) {
        const int vt = blockIdx.x*vpb + iv/pre_nc;
        const int c  = vt + (iv % pre_nc)*RMS_NORM_MM_PRE_BLOCK;
        float h = 0.0f;
        if (vt < RMS_NORM_MM_PRE_BLOCK && c < n_embd) {
            h = rms_norm_mm_pre_mix(hp, hq, wpre_s, c);
            if (hq.pre) {
                hq.pre[c] = h;
            }
        }
        hv_s[iv] = h;
    }
    __syncthreads();
    const int vt = blockIdx.x*vpb + threadIdx.x;
    if (threadIdx.x < vpb && vt < RMS_NORM_MM_PRE_BLOCK) {
        float tmp = 0.0f;
#pragma unroll
        for (int i = 0; i < pre_nc; ++i) {
            if (vt + i*RMS_NORM_MM_PRE_BLOCK < n_embd) {
                const float h = hv_s[threadIdx.x*pre_nc + i];
                tmp += h * h;
            }
        }
        vsum_g[vt] = tmp;
    }
    static_assert(RMS_NORM_MM_CHUNK/2 >= 64, "room for the output columns and the layout's columns");

    __threadfence();
    ggml_cuda_block_sync(flags, gridDim.x*gridDim.y);

    // block_reduce<SUM, RMS_NORM_MM_PRE_BLOCK> of those sums: each warp of that block (v*nwarps + warp here) sums its
    //   lanes, then one warp sums the warps in order
#pragma unroll
    for (int v = 0; v < RMS_NORM_MM_PRE_VIRT; ++v) {
        const float t = warp_reduce_sum(__ldcg(vsum_g + v*RMS_NORM_MM_CHUNK + threadIdx.x));
        if (lane == 0) {
            red_s[v*nwarps + warp] = t;
        }
    }
    __syncthreads();
    const float ss  = warp_reduce_sum(red_s[lane]);
    const float nrm = rsqrtf(__fmaf_rn(ss, 1.0f/n_embd, hq.eps)); // written out: only some instances got the FMA of rms_norm_mul_q8_f32

    // the outputs, a warp per q8_1 block; zero blocks past the row up to the padded length
    if (threadIdx.x < opb && blockIdx.x*opb + warp*WARP_SIZE < n_out) {
        if (c_out < n_embd) {
            const float o = nrm * o_h * o_w;
            hq.dst[c_out] = o;
            if (hq.q8) {
                quantize_q8_1_lane(o, hq.q8 + c_out/QK8_1, lane);
            }
        } else {
            quantize_q8_1_lane(0.0f, hq.q8 + c_out/QK8_1, lane);
        }
    }
}

// ar: the input row of the combine comes from the lines of an all-reduce. A block polls those of its own slice; for the
//   sum of squares before the post norm warp k of block b stands in for warp b + k*gridDim.x of rms_norm_f32<1024>, and
//   the blocks exchange the sums of those warps as row_split_reduce does.
template <ggml_type wtype, rms_norm_mm_post hc_post, int pre_nc, bool ar>
static __global__ void __launch_bounds__(RMS_NORM_MM_CHUNK) rms_norm_mul_mat_f32(const float * __restrict__ x,
        const char * __restrict__ w, const int64_t stride_w, float * __restrict__ partial, float * __restrict__ dst,
        const int ncols, const int nrows, const float eps, unsigned int * __restrict__ flags,
        const rms_norm_mm_hc_post hp, const rms_norm_mm_hc_pre hq) {
    static_assert(wtype == GGML_TYPE_F32 || wtype == GGML_TYPE_Q8_0, "f32 or q8_0 rows");
    static_assert(hc_post != RMS_NORM_MM_POST_NONE || pre_nc == 0, "the mix reads the streams of the combine");
    static_assert(!ar || pre_nc > 0, "the lines are done after the barrier of the mix");
    constexpr bool hc_pre = pre_nc > 0;
    constexpr int nwarps        = RMS_NORM_MM_CHUNK/WARP_SIZE;
    constexpr int rows_per_warp = (RMS_NORM_MM_MAX_ROWS + nwarps - 1)/nwarps;
    constexpr int nk            = RMS_NORM_MM_CHUNK/WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int col0 = blockIdx.x*RMS_NORM_MM_CHUNK;
    const int col  = col0 + threadIdx.x;

    // the slice of a q8_0 row, RMS_NORM_MM_CHUNK/QK8_0 blocks of 34 bytes: 272 = 17*16 bytes from a 16-byte aligned start
    constexpr int q8_vecs = (RMS_NORM_MM_CHUNK/QK8_0)*sizeof(block_q8_0)/sizeof(uint4);
    static_assert(q8_vecs*sizeof(uint4) == (RMS_NORM_MM_CHUNK/QK8_0)*sizeof(block_q8_0), "whole uint4s");

    __shared__ float x_s[RMS_NORM_MM_CHUNK];
    __shared__ float sq_s[nwarps];
    __shared__ bool  last;
    __shared__ uint4 wq_s[wtype == GGML_TYPE_Q8_0 ? RMS_NORM_MM_MAX_ROWS : 1][q8_vecs];

    // a warp per row of w, its lanes over the slice. The weights first: they do not depend on x, so their loads are in
    //   flight while x is formed. An f32 row goes to registers. A q8_0 row goes to shared memory as uint4s, the slices
    //   of the warp's rows spread over its lanes: a few wide requests (an SM keeps only so many in flight, and a
    //   one-sector load per block and lane took most of the launch), read after the barrier below.
    [[maybe_unused]] float wv[wtype == GGML_TYPE_F32 ? rows_per_warp : 1][nk];
    constexpr int q8_n_vecs  = rows_per_warp*q8_vecs;
    constexpr int q8_rounds  = (q8_n_vecs + WARP_SIZE - 1)/WARP_SIZE;
    [[maybe_unused]] uint4 wq_r[wtype == GGML_TYPE_Q8_0 ? q8_rounds : 1];
    if constexpr (wtype == GGML_TYPE_F32) {
#pragma unroll
        for (int j = 0; j < nk; ++j) {
            const int k = j*WARP_SIZE + lane;
#pragma unroll
            for (int i = 0; i < rows_per_warp; ++i) {
                const int r = warp + i*nwarps;
                wv[i][j] = r < nrows && col0 + k < ncols ? ((const float *) (w + r*stride_w))[col0 + k] : 0.0f;
            }
        }
    } else {
#pragma unroll
        for (int m = 0; m < q8_rounds; ++m) {
            const int it = lane + m*WARP_SIZE;
            const int r  = warp + (it / q8_vecs)*nwarps;
            if (it < q8_n_vecs && r < nrows) {
                wq_r[m] = ((const uint4 *) (w + r*stride_w + (col0/QK8_0)*sizeof(block_q8_0)))[it % q8_vecs];
            }
        }
    }

    // the combine's inputs, then with fold its weights (their loads and the comb's serial math overlap the above)
    [[maybe_unused]] int   idst = 0;
    [[maybe_unused]] int   i0   = 0;
    [[maybe_unused]] float xin  = 0.0f;
    [[maybe_unused]] float rin[DSV4_HC];
    __shared__ float post_s[DSV4_HC];
    __shared__ float comb_s[DSV4_HC*DSV4_HC];
    if constexpr (hc_post == RMS_NORM_MM_POST_IDENTITY) {
        idst   = col0 / hp.n_embd;
        i0     = col - idst*hp.n_embd;
        xin    = ar ? 0.0f : hp.x[i0*hp.sx0];
        rin[0] = hp.residual[i0*hp.sr0 + idst*hp.sr1];

        __shared__ float xsum_s[RMS_NORM_MM_PRE_BLOCK/WARP_SIZE];
        constexpr int xnc = pre_nc > 0 ? pre_nc : RMS_NORM_MM_PRE_MAX_NC;
        float xw = 1.0f;
        if constexpr (ar) {
            constexpr int row_warps = RMS_NORM_MM_PRE_BLOCK/WARP_SIZE;
            const bool norm = hp.xw != nullptr;
            xw = norm ? hp.xw[i0] : 1.0f;
            uint4 * slots = (uint4 *) (flags + ROW_SPLIT_SLOTS);
            const unsigned int tag = *(volatile unsigned int *) (flags + ROW_SPLIT_EPOCH) + 1;
            const int row_warp = blockIdx.x + warp*gridDim.x;
            int64_t cols[1 + xnc];
            bool    valid[1 + xnc];
            float   sums[1 + xnc];
            cols[0]  = i0;
            valid[0] = true;
#pragma unroll
            for (int j = 0; j < xnc; ++j) {
                cols[1 + j]  = row_warp*WARP_SIZE + lane + j*RMS_NORM_MM_PRE_BLOCK;
                valid[1 + j] = norm && row_warp < row_warps && cols[1 + j] < hp.n_embd;
            }
            ggml_cuda_ar_fold_sum<1 + xnc>(hp.ar, cols, valid, sums, GGML_CUDA_SPIN_SITE_HC_POST_AR);
            xin = sums[0];
            if (hp.ar_t != nullptr && idst == 0) {
                hp.ar_t[i0] = xin;
            }
            if (norm) {
                float t = 0.0f;
#pragma unroll
                for (int j = 0; j < xnc; ++j) {
                    t += sums[1 + j] * sums[1 + j];
                }
                t = warp_reduce_sum(t);
                if (lane == 0 && row_warp < row_warps) {
                    row_split_put(slots + row_warp, make_float2(t, 0.0f), tag);
                }
                if (threadIdx.x < row_warps) {
                    xsum_s[threadIdx.x] = row_split_get(slots + threadIdx.x, tag).x;
                }
            }
        } else if (hp.xw != nullptr) {
            // thread t of rms_norm_f32<1024> is thread t % RMS_NORM_MM_CHUNK here, all the loads in flight at once
            xw = hp.xw[i0];
            float xs[RMS_NORM_MM_PRE_VIRT][xnc];
#pragma unroll
            for (int v = 0; v < RMS_NORM_MM_PRE_VIRT; ++v) {
#pragma unroll
                for (int j = 0; j < xnc; ++j) {
                    const int c = threadIdx.x + v*RMS_NORM_MM_CHUNK + j*RMS_NORM_MM_PRE_BLOCK;
                    xs[v][j] = c < hp.n_embd ? hp.x[c*hp.sx0] : 0.0f;
                }
            }
#pragma unroll
            for (int v = 0; v < RMS_NORM_MM_PRE_VIRT; ++v) {
                float t = 0.0f;
#pragma unroll
                for (int j = 0; j < xnc; ++j) {
                    t += xs[v][j] * xs[v][j];
                }
                t = warp_reduce_sum(t);
                if (lane == 0) {
                    xsum_s[v*nwarps + warp] = t;
                }
            }
        }
        if (hp.fold && threadIdx.x < hp.hc) {
            // mul_add_sigmoid_scale_f32, then scale_f32
            const int   ih = threadIdx.x;
            const float v  = ggml_cuda_op_sigmoid_single(__fadd_rn(__fmul_rn(hp.f_x[ih], hp.f_m[ih % hp.f_ne_m]), hp.f_a[ih % hp.f_ne_a]));
            const float p  = hp.f_ps * v + hp.f_pb;
            post_s[ih] = hp.f_ps2 * p + hp.f_pb2;
        }
        __syncthreads();
        if (hp.xw != nullptr) {
            const float mean  = warp_reduce_sum(xsum_s[lane]) / hp.n_embd;
            const float scale = rsqrtf(mean + hp.x_eps);
            xin = scale * xin * xw;
        }
    }
    if constexpr (hc_post == RMS_NORM_MM_POST_COMB) {
        idst = col0 / hp.n_embd;
        i0   = col - idst*hp.n_embd;
        if constexpr (ar) {
            const int64_t c     = i0;
            const bool    valid = true;
            ggml_cuda_ar_fold_sum<1>(hp.ar, &c, &valid, &xin, GGML_CUDA_SPIN_SITE_HC_POST_AR);
            if (hp.ar_t != nullptr && idst == 0) {
                hp.ar_t[i0] = xin;
            }
        } else {
            xin = hp.x[i0*hp.sx0];
        }
        if (hp.fold) {
#pragma unroll
            for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                rin[isrc] = hp.residual[i0*hp.sr0 + isrc*hp.sr1];
            }
            if (threadIdx.x == 0) {
                float comb[DSV4_HC*DSV4_HC];
                dsv4_hc_comb_one(hp.f_mixes, hp.f_sm0, hp.f_cscale[2*hp.f_ss0], hp.f_cbase, hp.f_sb0, hp.f_eps, hp.f_iter, comb);
#pragma unroll
                for (int k = 0; k < DSV4_HC*DSV4_HC; ++k) {
                    comb_s[k] = comb[k];
                }
            } else if (threadIdx.x >= WARP_SIZE && threadIdx.x < WARP_SIZE + DSV4_HC) {
                // mul_add_sigmoid_scale_f32
                const int   ih = threadIdx.x - WARP_SIZE;
                const float v  = ggml_cuda_op_sigmoid_single(__fadd_rn(__fmul_rn(hp.f_x[ih], hp.f_m[ih % hp.f_ne_m]), hp.f_a[ih % hp.f_ne_a]));
                post_s[ih] = hp.f_ps * v + hp.f_pb;
            }
            __syncthreads();
        }
    }
    if constexpr (wtype == GGML_TYPE_Q8_0) {
#pragma unroll
        for (int m = 0; m < q8_rounds; ++m) {
            const int it = lane + m*WARP_SIZE;
            const int r  = warp + (it / q8_vecs)*nwarps;
            if (it < q8_n_vecs && r < nrows) {
                wq_s[r][it % q8_vecs] = wq_r[m];
            }
        }
    }

    float xv;
    if constexpr (hc_post == RMS_NORM_MM_POST_IDENTITY) {
        xv = dsv4_hc_post_identity(xin, hp.fold ? post_s[idst] : hp.post[idst*hp.sp0], rin[0]);
        hp.dst[i0*hp.sd0 + idst*hp.sd1] = xv;
    } else if constexpr (hc_post == RMS_NORM_MM_POST_COMB) {
        // dsv4_hc_post_f32<true, false>: x*p, then the residual streams times their comb weights in order, an FMUL and an
        //   FFMA chain as that kernel compiles (written out: unrolled, the compiler may contract x*p instead)
        float sum;
        if (hp.fold) {
            sum = __fmul_rn(xin, post_s[idst]);
#pragma unroll
            for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                sum = __fmaf_rn(rin[isrc], comb_s[idst + DSV4_HC*isrc], sum);
            }
        } else {
            sum = __fmul_rn(xin, hp.post[idst*hp.sp0]);
            for (int isrc = 0; isrc < hp.hc; ++isrc) {
                sum = __fmaf_rn(hp.residual[i0*hp.sr0 + isrc*hp.sr1], hp.comb[idst*hp.sc0 + isrc*hp.sc1], sum);
            }
        }
        hp.dst[i0*hp.sd0 + idst*hp.sd1] = sum;
        xv = sum;
    } else {
        xv = col < ncols ? x[col] : 0.0f;
    }
    x_s[threadIdx.x] = xv;
    const float sq = warp_reduce_sum(xv*xv);
    if (lane == 0) {
        sq_s[warp] = sq;
    }
    __syncthreads();

    float * partial_b = partial + (size_t) blockIdx.x*(RMS_NORM_MM_MAX_ROWS + 1);
    float acc[rows_per_warp] = { 0.0f };
#pragma unroll
    for (int j = 0; j < nk; ++j) {
        const int k = j*WARP_SIZE + lane;
#pragma unroll
        for (int i = 0; i < rows_per_warp; ++i) {
            const int r = warp + i*nwarps;
            if (r < nrows && col0 + k < ncols) {
                if constexpr (wtype == GGML_TYPE_F32) {
                    acc[i] += x_s[k]*wv[i][j];
                } else {
                    // lane = the value of block j, as dequantize_q8_0 forms it
                    const block_q8_0 * b = (const block_q8_0 *) wq_s[r] + j;
                    acc[i] += x_s[k]*(b->qs[lane]*__half2float(b->d));
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < rows_per_warp; ++i) {
        const int r = warp + i*nwarps;
        const float a = warp_reduce_sum(acc[i]);
        if (r < nrows && lane == 0) {
            partial_b[r] = a;
        }
    }
    if (threadIdx.x == 0) {
        float t = 0.0f;
#pragma unroll
        for (int i = 0; i < nwarps; ++i) {
            t += sq_s[i];
        }
        partial_b[RMS_NORM_MM_MAX_ROWS] = t;
    }

    if constexpr (hc_pre) {
        rms_norm_mm_pre_grid<pre_nc, ar>(partial, dst, ncols, nrows, eps, flags, hp, hq);
        return;
    }

    // the last block sums the slices
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(flags + RMS_NORM_MM_TICKET, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) {
        return;
    }
    __threadfence();

    __shared__ float sum_s[RMS_NORM_MM_MAX_ROWS + 1];
    rms_norm_mm_slice_sums(partial, 0, nrows, sum_s);
    __syncthreads();
    const float scale = rsqrtf(sum_s[RMS_NORM_MM_MAX_ROWS]/ncols + eps);
    if (threadIdx.x < nrows) {
        dst[threadIdx.x] = sum_s[threadIdx.x]*scale;
    }
    if (threadIdx.x == 0) {
        flags[RMS_NORM_MM_TICKET] = 0;
    }
}

static bool ggml_cuda_rms_norm_mul_mat_w_ok(const ggml_tensor * w) {
    switch (w->type) {
        case GGML_TYPE_F32:
            return w->nb[0] == sizeof(float) && w->nb[1] % sizeof(float) == 0;
        case GGML_TYPE_Q8_0:
            // whole slices of 16-byte aligned uint4s, see rms_norm_mul_mat_f32
            return w->nb[0] == sizeof(block_q8_0) && w->ne[0] % RMS_NORM_MM_CHUNK == 0 && w->nb[1] % 16 == 0 &&
                (uintptr_t) w->data % 16 == 0;
        default:
            return false;
    }
}

bool ggml_cuda_should_fuse_rms_norm_mul_mat(const ggml_tensor * rms_norm, const ggml_tensor * mul_mat) {
    static const bool off    = getenv("GGML_CUDA_NO_NORM_MUL_MAT") != nullptr;
    static const bool no_q80 = getenv("GGML_CUDA_NO_NORM_MUL_MAT_Q8_0") != nullptr;
    const ggml_tensor * x = rms_norm->src[0];
    const ggml_tensor * w = mul_mat->src[0];
    return !off && GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) &&
        rms_norm->op == GGML_OP_RMS_NORM && mul_mat->op == GGML_OP_MUL_MAT && mul_mat->src[1] == rms_norm &&
        x->type == GGML_TYPE_F32 && rms_norm->type == GGML_TYPE_F32 && mul_mat->type == GGML_TYPE_F32 &&
        ggml_cuda_rms_norm_mul_mat_w_ok(w) && !(no_q80 && w->type == GGML_TYPE_Q8_0) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(rms_norm) && ggml_nrows(x) == 1 &&
        w->ne[0] == x->ne[0] && w->ne[1] <= RMS_NORM_MM_MAX_ROWS && w->ne[2] == 1 && w->ne[3] == 1 &&
        ggml_is_contiguous(mul_mat) && ggml_nrows(mul_mat) == 1 &&
        x->ne[0] >= 4*RMS_NORM_MM_CHUNK && x->ne[0] <= RMS_NORM_MM_MAX_BLOCKS*RMS_NORM_MM_CHUNK;
}

bool ggml_cuda_should_fuse_dsv4_hc_post_rms_norm_mul_mat(const ggml_tensor * post, const ggml_tensor * rms_norm,
        const ggml_tensor * mul_mat, const ggml_tensor * streams) {
    static const bool off = getenv("GGML_CUDA_NO_HC_POST_NORM_MUL_MAT") != nullptr;
    if (off || post->op != GGML_OP_DSV4_HC_POST || !ggml_cuda_should_fuse_rms_norm_mul_mat(rms_norm, mul_mat)) {
        return false;
    }
    const ggml_tensor * x        = post->src[0];
    const ggml_tensor * residual = post->src[1];
    const ggml_tensor * p        = post->src[2];
    const ggml_tensor * comb     = post->src[3];
    const ggml_tensor * flat     = rms_norm->src[0];
    // the norm reads the streams as one row, through a view of them or the dst itself
    const bool reads_post = flat == streams || (flat->view_src == streams && flat->view_offs == 0);
    return reads_post && (comb != nullptr ? comb->type == GGML_TYPE_F32 : residual->ne[1] <= DSV4_HC) && x->type == GGML_TYPE_F32 &&
        residual->type == GGML_TYPE_F32 && p->type == GGML_TYPE_F32 && post->type == GGML_TYPE_F32 &&
        x->ne[1] == 1 && ggml_is_contiguous(streams) && ggml_are_same_shape(streams, post) && ggml_nelements(flat) == ggml_nelements(post) &&
        x->ne[0] % RMS_NORM_MM_CHUNK == 0 && residual->ne[1] <= 8 &&
        !ggml_cuda_tensors_overlap(streams, x) && !ggml_cuda_tensors_overlap(streams, residual) &&
        !ggml_cuda_tensors_overlap(streams, p) && (comb == nullptr || !ggml_cuda_tensors_overlap(streams, comb)) &&
        !ggml_cuda_tensors_overlap(mul_mat, streams);
}

bool ggml_cuda_should_fuse_dsv4_hc_post_pre(const ggml_tensor * post, const ggml_tensor * mul_mat, const ggml_tensor * mul_w,
        const ggml_tensor * add_w, const ggml_tensor * scale_w, const ggml_tensor * pre, const ggml_tensor * norm,
        const ggml_tensor * mul, const bool pre_out) {
    static const bool off = getenv("GGML_CUDA_NO_HC_POST_PRE") != nullptr;
    if (off) {
        return false;
    }
    const ggml_tensor * mixes = mul_w->src[0];
    const ggml_tensor * nw    = mul->src[1];
    const int64_t n_embd = post->ne[0];
    const int64_t hc     = post->ne[1];
    // rms_norm_mul_q8_f32<1024, nc> with nc = ceil(n_embd / 1024) is what the tail rounds as, nc <= 6 in registers
    return mixes->view_src == mul_mat && mixes->view_offs % sizeof(float) == 0 && mixes->ne[0] == hc &&
        (uintptr_t) post->data % 16 == 0 && post->nb[1] % 16 == 0 && (!pre_out || (uintptr_t) pre->data % 16 == 0) &&
        (uintptr_t) mul->data % 16 == 0 && (uintptr_t) mul->src[1]->data % 16 == 0 &&
        (int64_t) (mixes->view_offs/sizeof(float)) + hc <= mul_mat->ne[0] && pre->src[0] == post &&
        ggml_get_op_params_i32(pre, 1) == 0 && pre->type == GGML_TYPE_F32 && ggml_is_contiguous(pre) && pre->ne[2] == 1 &&
        norm->op == GGML_OP_RMS_NORM && norm->src[0] == pre && norm->type == GGML_TYPE_F32 &&
        mul->op == GGML_OP_MUL && mul->src[0] == norm && mul->type == GGML_TYPE_F32 && ggml_is_contiguous(mul) &&
        nw->type == GGML_TYPE_F32 && ggml_is_contiguous(nw) && ggml_nelements(nw) == n_embd &&
        ggml_nelements(mul) == n_embd && n_embd >= RMS_NORM_MM_PRE_BLOCK && n_embd <= RMS_NORM_MM_PRE_MAX_NC*RMS_NORM_MM_PRE_BLOCK && hc <= 4 &&
        n_embd % QK8_1 == 0 && !ggml_cuda_tensors_overlap(mul, post) &&
        // the norm and its weight run in place on the DSV4_HC_PRE dst when only the norm reads it, which is then not written
        (!pre_out || !ggml_cuda_tensors_overlap(mul, pre)) &&
        !ggml_cuda_tensors_overlap(pre, post) && !ggml_cuda_tensors_overlap(mul, mul_mat);
}

bool ggml_cuda_should_fold_dsv4_hc_post(const ggml_tensor * post, const ggml_cuda_hc_post_fold & fold) {
    static const bool off = getenv("GGML_CUDA_NO_HC_POST_FOLD") != nullptr;
    if (off) {
        return false;
    }
    const ggml_tensor * x    = fold.mul->src[0];
    const ggml_tensor * comb = fold.comb;
    // the blocks read the mixes while others write the dst
    if (post->src[2] != (fold.scale2 != nullptr ? fold.scale2 : fold.scale) || post->src[3] != comb || post->ne[2] != 1 ||
            x->ne[1] != 1 || fold.add->src[0] != fold.mul || fold.scale->src[0]->src[0] != fold.add ||
            ggml_cuda_tensors_overlap(post, x)) {
        return false;
    }
    if (comb == nullptr) {
        if (x->ne[0] != post->src[1]->ne[1] || x->ne[0] > DSV4_HC) {
            return false;
        }
        if (fold.norm != nullptr) {
            const ggml_tensor * x0 = fold.norm->src[0];
            const ggml_tensor * w  = fold.norm_mul->src[1];
            const int64_t n_embd = post->ne[0];
            return post->src[0] == fold.norm_mul && fold.norm_mul->src[0] == fold.norm && x0->type == GGML_TYPE_F32 &&
                x0->nb[0] == sizeof(float) && ggml_nelements(x0) == n_embd && x0->ne[0] == n_embd && w->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(w) && ggml_nelements(w) == n_embd && fold.norm_mul->type == GGML_TYPE_F32 &&
                n_embd >= RMS_NORM_MM_PRE_BLOCK && n_embd <= RMS_NORM_MM_PRE_MAX_NC*RMS_NORM_MM_PRE_BLOCK &&
                !ggml_cuda_tensors_overlap(post, x0);
        }
        return true;
    }
    const ggml_tensor * mixes = comb->src[0];
    return fold.scale2 == nullptr && fold.norm == nullptr && comb->op == GGML_OP_DSV4_HC_COMB &&
        post->src[1]->ne[1] == DSV4_HC && x->ne[0] == DSV4_HC &&
        mixes->type == GGML_TYPE_F32 && mixes->ne[0] == (2 + DSV4_HC)*DSV4_HC && mixes->ne[1] == 1 &&
        comb->src[1]->type == GGML_TYPE_F32 && comb->src[1]->ne[0] >= 3 && comb->src[2]->type == GGML_TYPE_F32 &&
        comb->src[2]->ne[0] == mixes->ne[0] && !ggml_cuda_tensors_overlap(post, mixes);
}

const ggml_tensor * ggml_cuda_dsv4_hc_post_ar_input(const ggml_tensor * post, const ggml_cuda_hc_post_fold * fold) {
    const ggml_tensor * x = fold != nullptr && fold->norm != nullptr ? fold->norm->src[0] : post->src[0];
    const int64_t n_embd = post->ne[0];
    return x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && ggml_nelements(x) == n_embd && n_embd % 4 == 0 ? x : nullptr;
}

static engram_params engram_params_of(const ggml_cuda_engram_args & a, ggml_tensor * dst) {
    return {
        (const float *) a.kv->data, (const float *) a.kv_b->data, (const float *) a.x->data, (const float *) a.gate_w->data,
        (const float *) a.gamma->data, (const float *) a.hc_scale->data, (const float *) a.valid->data, (float *) dst->data, (int) a.valid->ne[0],
        a.eps_x, a.eps_key, a.eps_value, a.dot_scale, a.dot_bias, a.clamp_min, a.clamp_max, a.sign_scale, a.sign_bias,
    };
}

// engram: only a launch that takes it, false if there is none; dry: nothing runs
static bool ggml_cuda_rms_norm_mul_mat_launch(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul_mat,
        const ggml_tensor * post, const ggml_tensor * mul_w, const ggml_tensor * add_w, const ggml_tensor * scale_w,
        ggml_tensor * pre, const bool pre_out, ggml_tensor * norm2, ggml_tensor * mul2, const ggml_cuda_hc_post_fold * fold,
        const ggml_cuda_ar_fold_args * ar_args = nullptr, const engram_params * engram = nullptr, const bool dry = false) {
    const ggml_tensor * x = rms_norm->src[0];
    const ggml_tensor * w = mul_mat->src[0];
    float eps;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    rms_norm_mm_hc_post hp = {};
    if (post) {
        const ggml_tensor * px       = post->src[0];
        const ggml_tensor * residual = post->src[1];
        const ggml_tensor * p        = post->src[2];
        const ggml_tensor * comb     = post->src[3];
        hp.x        = (const float *) px->data;
        hp.residual = (const float *) residual->data;
        hp.post     = (const float *) p->data;
        hp.comb     = comb != nullptr ? (const float *) comb->data : nullptr;
        hp.dst      = (float *) post->data;
        hp.sx0      = px->nb[0]/sizeof(float);
        hp.sr0      = residual->nb[0]/sizeof(float);
        hp.sr1      = residual->nb[1]/sizeof(float);
        hp.sp0      = p->nb[0]/sizeof(float);
        hp.sc0      = comb != nullptr ? comb->nb[0]/sizeof(float) : 0;
        hp.sc1      = comb != nullptr ? comb->nb[1]/sizeof(float) : 0;
        hp.sd0      = post->nb[0]/sizeof(float);
        hp.sd1      = post->nb[1]/sizeof(float);
        hp.n_embd   = (int) px->ne[0];
        hp.hc       = (int) residual->ne[1];
        if (fold) {
            const ggml_tensor * mul_p   = fold->mul;
            const ggml_tensor * add_p   = fold->add;
            const ggml_tensor * scale_p = fold->scale;
            const ggml_tensor * cb      = fold->comb;
            hp.fold     = true;
            hp.f_x      = (const float *) mul_p->src[0]->data;
            hp.f_m      = (const float *) mul_p->src[1]->data;
            hp.f_a      = (const float *) add_p->src[1]->data;
            hp.f_ne_m   = (int) mul_p->src[1]->ne[0];
            hp.f_ne_a   = (int) add_p->src[1]->ne[0];
            memcpy(&hp.f_ps, (const float *) scale_p->op_params + 0, sizeof(float));
            memcpy(&hp.f_pb, (const float *) scale_p->op_params + 1, sizeof(float));
            if (cb != nullptr) {
                hp.f_mixes  = (const float *) cb->src[0]->data;
                hp.f_sm0    = cb->src[0]->nb[0]/sizeof(float);
                hp.f_cscale = (const float *) cb->src[1]->data;
                hp.f_ss0    = cb->src[1]->nb[0]/sizeof(float);
                hp.f_cbase  = (const float *) cb->src[2]->data;
                hp.f_sb0    = cb->src[2]->nb[0]/sizeof(float);
                hp.f_eps    = ggml_get_op_params_f32(cb, 0);
                hp.f_iter   = ggml_get_op_params_i32(cb, 1);
            }
            hp.f_ps2    = fold->scale2 != nullptr ? ggml_get_op_params_f32(fold->scale2, 0) : 1.0f;
            hp.f_pb2    = fold->scale2 != nullptr ? ggml_get_op_params_f32(fold->scale2, 1) : 0.0f;
            if (fold->norm != nullptr) {
                hp.x     = (const float *) fold->norm->src[0]->data;
                hp.xw    = (const float *) fold->norm_mul->src[1]->data;
                hp.x_eps = ggml_get_op_params_f32(fold->norm, 0);
            }
        }
    }

    rms_norm_mm_hc_pre hq = {};
    if (pre) {
        const ggml_tensor * m = mul_w->src[1];
        const ggml_tensor * a = add_w->src[1];
        hq.m     = (const float *) m->data;
        hq.a     = (const float *) a->data;
        hq.ne_m  = (int) m->ne[0];
        hq.ne_a  = (int) a->ne[0];
        hq.off   = (int) (mul_w->src[0]->view_offs/sizeof(float));
        memcpy(&hq.ws, (const float *) scale_w->op_params + 0, sizeof(float));
        memcpy(&hq.wb, (const float *) scale_w->op_params + 1, sizeof(float));
        hq.scale = ggml_get_op_params_f32(pre, 0);
        hq.pre   = pre_out ? (float *) pre->data : nullptr;
        memcpy(&hq.eps, norm2->op_params, sizeof(float));
        hq.nw    = (const float *) mul2->src[1]->data;
        hq.dst   = (float *) mul2->data;
        int64_t ne_padded = 0;
        hq.q8        = dry ? nullptr : (block_q8_1 *) ctx.q8_1_emit_alloc(mul2, ne_padded);
        hq.ne_padded = (int) ne_padded;
        hq.nc        = (int) ((pre->ne[0] + RMS_NORM_MM_PRE_BLOCK - 1)/RMS_NORM_MM_PRE_BLOCK);
    }

    if (engram != nullptr) {
        hp.dst = engram->dst;
        if (dry) {
            return ggml_cuda_hc_post_pre_sums(ctx, w, (float *) mul_mat->data, eps, hp, hq, false, engram, true);
        }
    }

    bool ar = ar_args != nullptr;
    if (pre) {
        const ggml_tensor * t = ggml_cuda_dsv4_hc_post_ar_input(post, fold);
        if (ar) {
            GGML_ASSERT(t != nullptr);
            hp.ar = *ar_args;
        } else if (t != nullptr && ggml_cuda_ar_fold_test_mode() != 0) {
            hp.ar = ggml_cuda_ar_fold_test_push(ctx, t);
            ar    = true;
        }
        if (ar) {
            // an output on it: it is dead after the launch
            const bool over = ggml_cuda_tensors_overlap(t, x) || ggml_cuda_tensors_overlap(t, post) || ggml_cuda_tensors_overlap(t, mul_mat) ||
                ggml_cuda_tensors_overlap(t, mul2) || (pre_out && ggml_cuda_tensors_overlap(t, pre));
            hp.ar_t = over ? nullptr : (float *) t->data;
        }
    }
    GGML_ASSERT(!ar || pre != nullptr);
    if (pre && ggml_cuda_hc_post_pre_sums(ctx, w, (float *) mul_mat->data, eps, hp, hq, ar, engram)) {
        return true;
    }
    GGML_ASSERT(engram == nullptr);

    const int ncols   = (int) x->ne[0];
    const int nblocks = (ncols + RMS_NORM_MM_CHUNK - 1)/RMS_NORM_MM_CHUNK;
    ggml_cuda_pool_alloc<float> partial(ctx.pool(), (size_t) nblocks*(RMS_NORM_MM_MAX_ROWS + 1) + (pre ? RMS_NORM_MM_PRE_BLOCK : 0));
    const auto launch = [&](auto kernel) {
        kernel<<<nblocks, RMS_NORM_MM_CHUNK, 0, ctx.stream()>>>((const float *) x->data, (const char *) w->data,
            w->nb[1], partial.get(), (float *) mul_mat->data, ncols, (int) w->ne[1], eps, ctx.block_flags_get(), hp, hq);
    };
    const auto launch_nc = [&](auto wtype, auto post_type, auto nc) {
        constexpr ggml_type        t = decltype(wtype)::value;
        constexpr rms_norm_mm_post p = decltype(post_type)::value;
        constexpr int              n = decltype(nc)::value;
        if (ar) {
            launch(rms_norm_mul_mat_f32<t, p, n, true>);
        } else {
            launch(rms_norm_mul_mat_f32<t, p, n, false>);
        }
    };
    const auto launch_type = [&](auto wtype, auto post_type) {
        constexpr ggml_type        t = decltype(wtype)::value;
        constexpr rms_norm_mm_post p = decltype(post_type)::value;
        if constexpr (p == RMS_NORM_MM_POST_NONE) {
            launch(rms_norm_mul_mat_f32<t, p, 0, false>);
        } else {
            switch (hq.nc) {
                case 0: launch(rms_norm_mul_mat_f32<t, p, 0, false>); break;
                case 1: launch_nc(wtype, post_type, std::integral_constant<int, 1>()); break;
                case 2: launch_nc(wtype, post_type, std::integral_constant<int, 2>()); break;
                case 3: launch_nc(wtype, post_type, std::integral_constant<int, 3>()); break;
                case 4: launch_nc(wtype, post_type, std::integral_constant<int, 4>()); break;
                case 5: launch_nc(wtype, post_type, std::integral_constant<int, 5>()); break;
                case 6: launch_nc(wtype, post_type, std::integral_constant<int, 6>()); break;
                default: GGML_ABORT("fatal error");
            }
        }
    };
    const auto launch_post = [&](auto post_type) {
        if (w->type == GGML_TYPE_Q8_0) {
            launch_type(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>(), post_type);
        } else {
            launch_type(std::integral_constant<ggml_type, GGML_TYPE_F32>(), post_type);
        }
    };
    if (post == nullptr) {
        launch_post(std::integral_constant<rms_norm_mm_post, RMS_NORM_MM_POST_NONE>());
    } else if (post->src[3] != nullptr) {
        launch_post(std::integral_constant<rms_norm_mm_post, RMS_NORM_MM_POST_COMB>());
    } else {
        launch_post(std::integral_constant<rms_norm_mm_post, RMS_NORM_MM_POST_IDENTITY>());
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void ggml_cuda_op_rms_norm_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul_mat) {
    ggml_cuda_rms_norm_mul_mat_launch(ctx, rms_norm, mul_mat, nullptr, nullptr, nullptr, nullptr, nullptr, false, nullptr, nullptr, nullptr);
}

void ggml_cuda_op_dsv4_hc_post_rms_norm_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * post, ggml_tensor * rms_norm,
        ggml_tensor * mul_mat, const ggml_cuda_hc_post_fold * fold) {
    ggml_cuda_rms_norm_mul_mat_launch(ctx, rms_norm, mul_mat, post, nullptr, nullptr, nullptr, nullptr, false, nullptr, nullptr, fold);
}

void ggml_cuda_op_dsv4_hc_post_pre(ggml_backend_cuda_context & ctx, ggml_tensor * post, ggml_tensor * rms_norm,
        ggml_tensor * mul_mat, const ggml_tensor * mul_w, const ggml_tensor * add_w, const ggml_tensor * scale_w,
        ggml_tensor * pre, const bool pre_out, ggml_tensor * norm2, ggml_tensor * mul2, const ggml_cuda_hc_post_fold * fold,
        const ggml_cuda_ar_fold_args * ar) {
    ggml_cuda_rms_norm_mul_mat_launch(ctx, rms_norm, mul_mat, post, mul_w, add_w, scale_w, pre, pre_out, norm2, mul2, fold, ar);
}

bool ggml_cuda_op_dsv4_hc_post_engram_pre(ggml_backend_cuda_context & ctx, const ggml_tensor * post, const ggml_cuda_engram_args & a,
        ggml_tensor * streams, ggml_tensor * rms_norm, ggml_tensor * mul_mat, const ggml_tensor * mul_w, const ggml_tensor * add_w,
        const ggml_tensor * scale_w, ggml_tensor * pre, const bool pre_out, ggml_tensor * norm2, ggml_tensor * mul2,
        const ggml_cuda_hc_post_fold * fold, const ggml_cuda_ar_fold_args * ar, const bool dry) {
    const engram_params p = engram_params_of(a, streams);
    return ggml_cuda_rms_norm_mul_mat_launch(ctx, rms_norm, mul_mat, post, mul_w, add_w, scale_w, pre, pre_out, norm2, mul2, fold, ar, &p, dry);
}

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0]; // gradients
    const ggml_tensor * src0f = dst->src[1]; // src0 from forward pass

    const float * grad_d  = (const float *) grad->data;
    const float * src0f_d = (const float *) src0f->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(grad));

    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    const int64_t ne00 = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    rms_norm_back_f32_cuda(grad_d, src0f_d, dst_d, ne00, nrows, eps, stream);
}

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    l2_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

// rows clipped to an L2 norm of at most t after an optional per-row scale vector (Inkling 2): y = x*s,
//   f = clamp(t/(sqrt(sum(y*y))*scale + bias), lo, hi), dst = y*f. One warp per row.
// the arguments of a row set of l2_clip_f32
struct l2_clip_args {
    const float * x;
    const float * s;
    const float * tau;
    float *       dst;
    int ncols, nrows, ne1, ne2;
    int64_t sx1, sx2, sx3, ss1;
    int s_ne1;
    float scale, bias, t, lo, hi;
};

static __device__ __forceinline__ void l2_clip_row(const l2_clip_args & p, const int row, const int lane) {
    if (row >= p.nrows) {
        return;
    }
    const int i1 = row % p.ne1;
    const int i2 = (row/p.ne1) % p.ne2;
    const int i3 = row/(p.ne1*p.ne2);

    const float * xr = p.x + i1*p.sx1 + i2*p.sx2 + i3*p.sx3;
    const float * sr = p.s ? p.s + (p.s_ne1 == 1 ? 0 : i1)*p.ss1 : nullptr;

    float sum = 0.0f;
    for (int c = lane; c < p.ncols; c += WARP_SIZE) {
        const float v = sr ? xr[c]*sr[c] : xr[c];
        sum += v*v;
    }
    sum = warp_reduce_sum(sum);

    const float f  = fminf(fmaxf(p.t/(sqrtf(sum)*p.scale + p.bias), p.lo), p.hi);
    const float tf = p.tau ? p.tau[i2] : 1.0f;

    float * dr = p.dst + (int64_t) row*p.ncols;
    for (int c = lane; c < p.ncols; c += WARP_SIZE) {
        const float v = sr ? xr[c]*sr[c] : xr[c];
        dr[c] = p.tau ? __fmul_rn(__fmul_rn(v, f), tf) : v*f;
    }
}

// a warp per row; the blocks from nb_a on take the rows of b
static __global__ void l2_clip_f32(const l2_clip_args a, const l2_clip_args b, const int nb_a) {
    const int warp = threadIdx.x/WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if ((int) blockIdx.x < nb_a) {
        l2_clip_row(a, blockIdx.x*(blockDim.x/WARP_SIZE) + warp, lane);
    } else {
        l2_clip_row(b, (blockIdx.x - nb_a)*(blockDim.x/WARP_SIZE) + warp, lane);
    }
}

static l2_clip_args l2_clip_args_of(const ggml_cuda_l2_clip_set & c) {
    const ggml_tensor * x = c.x;
    const ggml_tensor * s = c.s;
    GGML_ASSERT(x->type == GGML_TYPE_F32 && c.dst->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && ggml_is_contiguous(c.dst));
    GGML_ASSERT(ggml_are_same_shape(x, c.dst));
    GGML_ASSERT(s == nullptr || (s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) && s->ne[0] == x->ne[0] &&
        (s->ne[1] == 1 || s->ne[1] == x->ne[1]) && s->ne[2] == 1 && s->ne[3] == 1));
    GGML_ASSERT(c.tau == nullptr || (c.tau->type == GGML_TYPE_F32 && ggml_is_contiguous(c.tau) && c.tau->ne[0] == 1 &&
        c.tau->ne[1] == 1 && c.tau->ne[2] == x->ne[2] && c.tau->ne[3] == 1));

    const int64_t ts = sizeof(float);
    l2_clip_args p;
    p.x     = (const float *) x->data;
    p.s     = s ? (const float *) s->data : nullptr;
    p.tau   = c.tau ? (const float *) c.tau->data : nullptr;
    p.dst   = (float *) c.dst->data;
    p.ncols = (int) x->ne[0];
    p.nrows = (int) ggml_nrows(x);
    p.ne1   = (int) x->ne[1];
    p.ne2   = (int) x->ne[2];
    p.sx1   = x->nb[1]/ts;
    p.sx2   = x->nb[2]/ts;
    p.sx3   = x->nb[3]/ts;
    p.ss1   = s ? s->nb[1]/ts : 0;
    p.s_ne1 = s ? (int) s->ne[1] : 1;
    p.scale = c.scale;
    p.bias  = c.bias;
    p.t     = c.t;
    p.lo    = c.lo;
    p.hi    = c.hi;
    return p;
}

void ggml_cuda_op_l2_clip_sets(ggml_backend_cuda_context & ctx, const ggml_cuda_l2_clip_set & a, const ggml_cuda_l2_clip_set & b) {
    const int rows_per_block = 4;
    const l2_clip_args pa = l2_clip_args_of(a);
    const l2_clip_args pb = b.x ? l2_clip_args_of(b) : pa;
    const int nb_a = (pa.nrows + rows_per_block - 1)/rows_per_block;
    const int nb_b = b.x ? (pb.nrows + rows_per_block - 1)/rows_per_block : 0;

    l2_clip_f32<<<nb_a + nb_b, rows_per_block*WARP_SIZE, 0, ctx.stream()>>>(pa, pb, nb_a);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * s, ggml_tensor * dst,
        float scale, float bias, float t, float lo, float hi) {
    ggml_cuda_l2_clip_set a;
    a.x     = x;
    a.s     = s;
    a.dst   = dst;
    a.scale = scale;
    a.bias  = bias;
    a.t     = t;
    a.lo    = lo;
    a.hi    = hi;
    ggml_cuda_op_l2_clip_sets(ctx, a, {});
}

// a depth mix (Inkling 2): the states of a token are the rows of x (normed already) and cur, normed here; for query q,
//   dst[q] = sum_s softmax_s(scale*<state_s, query_q>)*state_s. One block per query and token, in float4 steps.
template <int max_x>
static __global__ void __launch_bounds__(1024) depth_mix_f32(
        const float * __restrict__ x, const float * __restrict__ cur, const float * __restrict__ query, float * __restrict__ dst,
        const int nc4, const int n_x, const int64_t sx1, const int64_t sx2, const int64_t sc2, const int64_t sq1,
        const int64_t sd1, const int64_t sd2, const float eps, const float scale) {
    const int64_t iq = blockIdx.x;
    const int64_t it = blockIdx.y;

    const float4 * x4 = (const float4 *) (x     + it*sx2);
    const float4 * c4 = (const float4 *) (cur   + it*sc2);
    const float4 * q4 = (const float4 *) (query + iq*sq1);
    float4       * d4 = (float4       *) (dst   + iq*sd1 + it*sd2);
    const int64_t  s4 = sx1/4;

    // the dot of each row of x with the query, of cur with the query and of cur with itself
    float dot[max_x];
#pragma unroll
    for (int s = 0; s < max_x; ++s) {
        dot[s] = 0.0f;
    }
    float dc = 0.0f;
    float ss = 0.0f;

    for (int c = threadIdx.x; c < nc4; c += blockDim.x) {
        const float4 qv = q4[c];
        const float4 cv = c4[c];
        dc += cv.x*qv.x + cv.y*qv.y + cv.z*qv.z + cv.w*qv.w;
        ss += cv.x*cv.x + cv.y*cv.y + cv.z*cv.z + cv.w*cv.w;
#pragma unroll
        for (int s = 0; s < max_x; ++s) {
            if (s < n_x) {
                const float4 xv = x4[s*s4 + c];
                dot[s] += xv.x*qv.x + xv.y*qv.y + xv.z*qv.z + xv.w*qv.w;
            }
        }
    }

    __shared__ float red[32][max_x + 2];
    __shared__ float w[max_x + 1];

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
#pragma unroll
    for (int s = 0; s < max_x; ++s) {
        if (s < n_x) {
            dot[s] = warp_reduce_sum(dot[s]);
        }
    }
    dc = warp_reduce_sum(dc);
    ss = warp_reduce_sum(ss);
    if (lane == 0) {
#pragma unroll
        for (int s = 0; s < max_x; ++s) {
            if (s < n_x) {
                red[warp][s] = dot[s];
            }
        }
        red[warp][max_x]     = dc;
        red[warp][max_x + 1] = ss;
    }
    __syncthreads();
    if (threadIdx.x < max_x + 2 && (threadIdx.x < n_x || threadIdx.x >= max_x)) {
        float v = 0.0f;
        for (int k = 0; k < (int) blockDim.x/WARP_SIZE; ++k) {
            v += red[k][threadIdx.x];
        }
        red[0][threadIdx.x] = v;
    }
    __syncthreads();
    // the softmax over the states, the weight of cur times its norm factor
    if (threadIdx.x == 0) {
        const float rs = rsqrtf(red[0][max_x + 1]/(4*nc4) + eps);
        const float lc = red[0][max_x]*rs*scale;
        float m = lc;
        for (int s = 0; s < n_x; ++s) {
            m = fmaxf(m, red[0][s]*scale);
        }
        const float ec = expf(lc - m);
        float sum = 0.0f;
        for (int s = 0; s < n_x; ++s) {
            w[s] = expf(red[0][s]*scale - m);
            sum += w[s];
        }
        sum += ec;
        const float inv = 1.0f/sum;
        for (int s = 0; s < n_x; ++s) {
            w[s] *= inv;
        }
        w[max_x] = ec*inv*rs;
    }
    __syncthreads();

    const float wc = w[max_x];
    for (int c = threadIdx.x; c < nc4; c += blockDim.x) {
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int s = 0; s < max_x; ++s) {
            if (s < n_x) {
                const float  ws = w[s];
                const float4 xv = x4[s*s4 + c];
                o.x += ws*xv.x;
                o.y += ws*xv.y;
                o.z += ws*xv.z;
                o.w += ws*xv.w;
            }
        }
        const float4 cv = c4[c];
        o.x += wc*cv.x;
        o.y += wc*cv.y;
        o.z += wc*cv.z;
        o.w += wc*cv.w;
        d4[c] = o;
    }
}

static constexpr int DEPTH_MIX_MAX_X = 15;

static bool depth_mix_aligned(const ggml_tensor * t, int dims) {
    if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || ((uintptr_t) t->data) % 16 != 0) {
        return false;
    }
    for (int d = 1; d < dims; ++d) {
        if (t->nb[d] % 16 != 0) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_should_fuse_depth_mix(const ggml_tensor * x, const ggml_tensor * cur, const ggml_tensor * query, const ggml_tensor * dst) {
    const int64_t n  = x->ne[0];
    const int64_t nt = x->ne[2];
    return n % 4 == 0 && x->ne[1] >= 1 && x->ne[1] <= DEPTH_MIX_MAX_X && x->ne[3] == 1 &&
        cur->ne[0] == n && cur->ne[1] == 1 && cur->ne[2] == nt && cur->ne[3] == 1 &&
        query->ne[0] == n && query->ne[2] == 1 && query->ne[3] == 1 && query->ne[1] <= 65535 &&
        dst->ne[0] == n && dst->ne[1] == query->ne[1] && dst->ne[2] == nt && dst->ne[3] == 1 && nt <= 65535 &&
        depth_mix_aligned(x, 3) && depth_mix_aligned(cur, 3) && depth_mix_aligned(query, 2) && depth_mix_aligned(dst, 3);
}

void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * cur, const ggml_tensor * query,
        ggml_tensor * dst, float eps, float scale) {
    GGML_ASSERT(ggml_cuda_should_fuse_depth_mix(x, cur, query, dst));

    const int64_t ts  = sizeof(float);
    const int     nc4 = x->ne[0]/4;
    const int     nth = std::min(1024, (nc4 + WARP_SIZE - 1)/WARP_SIZE*WARP_SIZE);
    const dim3    grid(query->ne[1], x->ne[2], 1);

    depth_mix_f32<DEPTH_MIX_MAX_X><<<grid, nth, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data, nc4, x->ne[1],
        x->nb[1]/ts, x->nb[2]/ts, cur->nb[2]/ts, query->nb[1]/ts, dst->nb[1]/ts, dst->nb[2]/ts, eps, scale);
    CUDA_CHECK(cudaGetLastError());
}

static constexpr int ENGRAM_BLOCK = 1024;

// One block per stream and token, NC columns a thread. The steps round as the ops apart: the sums of the norms are those of
//   rms_norm_f32<1024>, the sum of the gate that of reduce_rows_f32 with 512 threads.
template <int NC>
static __global__ void __launch_bounds__(ENGRAM_BLOCK) engram_f32(const engram_params a) {
    constexpr int n      = NC*ENGRAM_BLOCK;
    constexpr int n_half = ENGRAM_BLOCK/2;
    constexpr int n_warp = ENGRAM_BLOCK/WARP_SIZE;
    static_assert(2*NC <= 8, "reduce_row_f32 sums up to 8 columns a thread in one pass");
    __shared__ float s_sum[3*n_warp];
    __shared__ float s_col[NC*n_half];

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int hc   = gridDim.x;
    const int s    = blockIdx.x;
    const int t    = blockIdx.y;

    const float * kv  = a.kv  + (int64_t) t*(hc + 1)*n;
    const float * x   = a.x   + ((int64_t) t*hc + s)*n;
    float       * dst = a.dst + ((int64_t) t*hc + s)*n;

    float xv[NC], key[NC], val[NC], w[NC], gamma[NC], off[NC];
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const int col = tid + i*ENGRAM_BLOCK;
        xv[i]    = x[col];
        key[i]   = __fadd_rn(kv[s*n  + col], a.kv_b[s*n  + col]);
        val[i]   = __fadd_rn(kv[hc*n + col], a.kv_b[hc*n + col]);
        w[i]     = a.gate_w[s*n + col];
        gamma[i] = a.gamma[col];
        off[i]   = a.hc_scale[s*n + col];
    }
    const float ok = warp_reduce_sum(lane < a.n_valid ? a.valid[t*a.n_valid + lane] : 0.0f) > 0.0f ? 1.0f : 0.0f;

    float sum[3] = { 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        sum[0] = __fmaf_rn(xv[i],  xv[i],  sum[0]);
        sum[1] = __fmaf_rn(key[i], key[i], sum[1]);
        sum[2] = __fmaf_rn(val[i], val[i], sum[2]);
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        sum[k] = warp_reduce_sum(sum[k]);
        if (lane == 0) {
            s_sum[k*n_warp + warp] = sum[k];
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        sum[k] = warp_reduce_sum(s_sum[k*n_warp + lane]); // a lane per warp
    }
    const float fx = rsqrtf(sum[0]/n + a.eps_x);
    const float fk = rsqrtf(sum[1]/n + a.eps_key);
    const float fv = rsqrtf(sum[2]/n + a.eps_value);

    // the products of the gate, those of the upper half of the threads through shared memory
    float p[NC];
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        p[i] = __fmul_rn(__fmul_rn(__fmul_rn(fk, key[i]), __fmul_rn(fx, xv[i])), w[i]);
        if (tid >= n_half) {
            s_col[i*n_half + tid - n_half] = p[i];
        }
    }
    __syncthreads();
    float dot = 0.0f;
    if (tid < n_half) {
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            dot = __fadd_rn(dot, p[i]);
            dot = __fadd_rn(dot, s_col[i*n_half + tid]);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            s_sum[warp] = dot;
        }
    }
    __syncthreads();
    dot = warp_reduce_sum(lane < n_warp/2 ? s_sum[lane] : 0.0f);
    const float gate = engram_gate(a, dot);

#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const float signal = __fmul_rn(__fmul_rn(fv, val[i]), gamma[i]);
        const float delta  = __fmul_rn(__fmul_rn(signal, __fadd_rn(gate, off[i])), ok);
        dst[tid + i*ENGRAM_BLOCK] = __fadd_rn(xv[i], delta);
    }
}

bool ggml_cuda_op_engram_supported(const ggml_cuda_engram_args & a, const ggml_tensor * dst) {
    const int64_t n  = a.x->ne[0];
    const int64_t hc = a.x->ne[1];
    const int64_t nt = a.x->ne[2];
    for (const ggml_tensor * t : { a.kv, a.kv_b, a.x, a.gate_w, a.gamma, a.hc_scale, a.valid, dst }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    return n % ENGRAM_BLOCK == 0 && n/ENGRAM_BLOCK >= 1 && n/ENGRAM_BLOCK <= 4 && a.x->ne[3] == 1 && nt <= UINT16_MAX && ggml_are_same_shape(a.x, dst) &&
        a.kv->ne[0] == n && a.kv->ne[1] == hc + 1 && a.kv->ne[2] == nt && a.kv->ne[3] == 1 &&
        a.kv_b->ne[0] == n && ggml_nelements(a.kv_b) == n*(hc + 1) && a.gate_w->ne[0] == n && ggml_nelements(a.gate_w) == n*hc &&
        a.gamma->ne[0] == n && ggml_nelements(a.gamma) == n && a.hc_scale->ne[0] == n && ggml_nelements(a.hc_scale) == n*hc &&
        a.valid->ne[0] <= WARP_SIZE && ggml_nelements(a.valid) == a.valid->ne[0]*nt;
}

void ggml_cuda_op_engram(ggml_backend_cuda_context & ctx, const ggml_cuda_engram_args & a, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_op_engram_supported(a, dst));
    const engram_params p = engram_params_of(a, dst);
    const dim3 grid(a.x->ne[1], a.x->ne[2], 1);
    switch (a.x->ne[0]/ENGRAM_BLOCK) {
        case 1: engram_f32<1><<<grid, ENGRAM_BLOCK, 0, ctx.stream()>>>(p); break;
        case 2: engram_f32<2><<<grid, ENGRAM_BLOCK, 0, ctx.stream()>>>(p); break;
        case 3: engram_f32<3><<<grid, ENGRAM_BLOCK, 0, ctx.stream()>>>(p); break;
        case 4: engram_f32<4><<<grid, ENGRAM_BLOCK, 0, ctx.stream()>>>(p); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}
