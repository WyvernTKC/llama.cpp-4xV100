#include "stream_mix.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"

#include <type_traits>

// Each value is computed as by the kernels of the ops it replaces (mul_mat_small_k, the ADDs, rms_norm_mul_q8_f32 with the
//   same block size), so the outputs are the same bits: the products of w are rounded before they are added. A block per
//   token reads its rows before it writes any, so an output may lie on an input of the same layout.
template <int block_size, int nc, int ns>
static __global__ void __launch_bounds__(block_size) stream_mix_f32(const ggml_cuda_stream_mix_args a, const int ncols) {
    const int     tid = threadIdx.x;
    const int64_t c0  = (int64_t) blockIdx.x*ncols + tid;

    float w[ns];
#pragma unroll
    for (int m = 0; m < ns; ++m) {
        w[m] = a.w[m];
    }

    float x[nc][ns];
#pragma unroll
    for (int i = 0; i < nc; ++i) {
        const int64_t c  = c0 + i*block_size;
        const bool    in = tid + i*block_size < ncols;
        float u = in ? a.u[c] : 0.0f;
        if (a.u2 != nullptr) {
            u += in ? a.u2[c] : 0.0f;
        }
#pragma unroll
        for (int m = 0; m < ns; ++m) {
            x[i][m] = (in ? a.mixed[c*ns + m] : 0.0f) + __fmul_rn(w[m], u);
        }
    }

    float rv[GGML_CUDA_STREAM_MIX_MAX_READS][nc];
    float nv[GGML_CUDA_STREAM_MIX_MAX_READS][nc];
#pragma unroll
    for (int j = 0; j < GGML_CUDA_STREAM_MIX_MAX_READS; ++j) {
        if (j < a.n_reads) {
#pragma unroll
            for (int i = 0; i < nc; ++i) {
                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k < ns; ++k) {
                    acc += a.r[j][k] * x[i][k];
                }
                rv[j][i] = acc;
                nv[j][i] = tid + i*block_size < ncols ? a.norm[j][tid + i*block_size] : 0.0f;
            }
        }
    }
    // the inputs of the whole row are read
    __syncthreads();

    if (a.x != nullptr) {
#pragma unroll
        for (int i = 0; i < nc; ++i) {
            if (tid + i*block_size < ncols) {
#pragma unroll
                for (int m = 0; m < ns; ++m) {
                    a.x[(c0 + i*block_size)*ns + m] = x[i][m];
                }
            }
        }
    }
    if (a.next != nullptr) {
#pragma unroll
        for (int m = 0; m < ns; ++m) {
            float mv[ns];
#pragma unroll
            for (int k = 0; k < ns; ++k) {
                mv[k] = a.mix_f16 ? ggml_cuda_cast<float>(((const half *) a.mix)[m*a.mix_stride + k]) :
                    ((const float *) a.mix)[m*a.mix_stride + k];
            }
#pragma unroll
            for (int i = 0; i < nc; ++i) {
                if (tid + i*block_size < ncols) {
                    float acc = 0.0f;
#pragma unroll
                    for (int k = 0; k < ns; ++k) {
                        acc += mv[k] * x[i][k];
                    }
                    a.next[(c0 + i*block_size)*ns + m] = acc;
                }
            }
        }
    }

    __shared__ float s_sum[GGML_CUDA_STREAM_MIX_MAX_READS][32];
#pragma unroll
    for (int j = 0; j < GGML_CUDA_STREAM_MIX_MAX_READS; ++j) {
        if (j < a.n_reads) {
            float tmp = 0.0f;
#pragma unroll
            for (int i = 0; i < nc; ++i) {
                if (tid + i*block_size < ncols) {
                    tmp += rv[j][i] * rv[j][i];
                }
            }
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum[j]);
            const float mean  = tmp / ncols;
            const float scale = rsqrtf(mean + a.eps[j]);
#pragma unroll
            for (int i = 0; i < nc; ++i) {
                if (tid + i*block_size >= ncols) {
                    continue;
                }
                const int64_t c = c0 + i*block_size;
                const float   v = scale * rv[j][i] * nv[j][i];
                a.read[j][c] = v;
                if (a.q8[j] != nullptr) {
                    quantize_q8_1_lane(v, a.q8[j] + c/QK8_1, tid % QK8_1);
                }
            }
        }
    }
}

bool ggml_cuda_stream_mix_supported(int64_t n, int64_t n_streams, int64_t n_tokens) {
    return n % QK8_1 == 0 && n >= 1024 && n <= 4*1024 && n_streams >= 2 && n_streams <= GGML_CUDA_STREAM_MIX_MAX_STREAMS &&
        n_tokens*n*n_streams <= INT_MAX;
}

template <int nc, int ns>
static void stream_mix_launch(const ggml_cuda_stream_mix_args & args, const int n_streams, const int64_t n_tokens, cudaStream_t stream) {
    if constexpr (nc > 4 || ns > GGML_CUDA_STREAM_MIX_MAX_STREAMS) {
        GGML_ABORT("fatal error");
    } else {
        if (args.n > nc*1024) {
            stream_mix_launch<nc + 1, ns>(args, n_streams, n_tokens, stream);
        } else if (n_streams > ns) {
            stream_mix_launch<nc, ns + 1>(args, n_streams, n_tokens, stream);
        } else {
            stream_mix_f32<1024, nc, ns><<<(uint32_t) n_tokens, 1024, 0, stream>>>(args, args.n);
        }
    }
}

void ggml_cuda_op_stream_mix(ggml_backend_cuda_context & ctx, const ggml_cuda_stream_mix_args & args, int n_streams, int64_t n_tokens) {
    GGML_ASSERT(ggml_cuda_stream_mix_supported(args.n, n_streams, n_tokens) && args.n_reads >= 1 && args.n_reads <= GGML_CUDA_STREAM_MIX_MAX_READS);
    stream_mix_launch<1, 2>(args, n_streams, n_tokens, ctx.stream());
    CUDA_CHECK(cudaGetLastError());
}
