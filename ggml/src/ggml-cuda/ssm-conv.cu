#include "common-context.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

// bounds_check covers a row count that the block size does not divide, which a tensor split can produce
template <bool apply_silu, size_t split_d_inner, size_t d_conv, bool bounds_check>
static __global__ void ssm_conv_f32(const float * src0_ptr, const float * src1_ptr,
                                    const float * bias_ptr,
                                    const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                    float * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                    const int64_t nr, const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();

    if (bounds_check && (int64_t) bidy * split_d_inner + tid >= nr) {
        return;
    }

#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t, bool bounds_check>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                               const int src1_nb1, float * __restrict__ dst, const int dst_nb0,
                                               const int dst_nb1, const int dst_nb2, const int64_t nr,
                                               const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    // rows this block owns; a partial block still has to reach the __syncthreads() below
    const int n_rows = bounds_check ? (int) min((int64_t) split_d_inner, nr - (int64_t) bidy * split_d_inner)
                                    : (int) split_d_inner;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < n_rows) {
            smem[row * n_cols + col] = x_block[row * stride_x + col];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if ((size_t) idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    if (bounds_check && tid >= n_rows) {
        return;
    }

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                              const int src0_nb2, const int src1_nb1, float * dst, const int dst_nb0, const int dst_nb1,
                              const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;

    // a tensor split hands each device a slice of the rows, which the block size need not divide
    auto launch_kernel_bc = [&](auto NC, auto BC) {
        constexpr int  kNC = decltype(NC)::value;
        constexpr bool kBC = decltype(BC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, threads, kNC, kBC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, nr, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t, kBC><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, nr, n_t);
        }
    };

    auto launch_kernel = [&](auto NC) {
        if (nr % threads == 0) {
            launch_kernel_bc(NC, std::false_type{});
        } else {
            launch_kernel_bc(NC, std::true_type{});
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

// One thread per channel: the d_conv - 1 state columns from the cache row and the n_t new tokens make the window,
//   which goes to the rollback slots and is convolved as in ssm_conv_f32, so the output is that of the four ops apart.
//   The thread reads all of its inputs before it writes, so dst may sit exactly on x.
template <int d_conv, int n_t>
static __global__ void ssm_conv_state_f32(const float * states, const int32_t * ids, const int64_t row_stride,
                                          const float * x, const int64_t x_stride_t, const int64_t x_stride_c,
                                          const float * w, const int64_t w_stride, const float * bias,
                                          float * dst, const int64_t dst_stride_t,
                                          const ggml_cuda_ssm_conv_state_slots slots, const int nr) {
    ggml_cuda_pdl_lc();
    const int c = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (c >= nr) {
        return;
    }

    float win[d_conv - 1 + n_t];
    const float * s = states + ids[0]*row_stride + (int64_t) c*(d_conv - 1);
#pragma unroll
    for (int k = 0; k < d_conv - 1; ++k) {
        win[k] = s[k];
    }
#pragma unroll
    for (int t = 0; t < n_t; ++t) {
        win[d_conv - 1 + t] = x[t*x_stride_t + c*x_stride_c];
    }

    float wv[d_conv];
#pragma unroll
    for (int j = 0; j < d_conv; ++j) {
        wv[j] = w[c*w_stride + j];
    }
    const float b = bias != nullptr ? bias[c] : 0.0f;

#pragma unroll
    for (int i = 0; i <= n_t; ++i) {
        float * slot = slots.dst[i];
        if (slot != nullptr) {
#pragma unroll
            for (int k = 0; k < d_conv - 1; ++k) {
                slot[(int64_t) c*(d_conv - 1) + k] = win[i + k];
            }
        }
    }

#pragma unroll
    for (int t = 0; t < n_t; ++t) {
        dst[t*dst_stride_t + c] = ggml_cuda_ssm_conv_silu<d_conv>(win + t, wv, b);
    }
}

// The same chain for the LFM2 short conv (kernel width 3): the new tokens are a*b, which the thread multiplies itself,
//   and the output is gate*conv, with the conv summed as ssm_conv_f32 does, instead of the silu.
template <int n_t>
static __global__ void ssm_short_conv_state_f32(const float * states, const int32_t * ids, const int64_t row_stride,
                                                const float * a, const float * b, const int64_t ab_stride_t,
                                                const float * w, const int64_t w_stride,
                                                const float * gate, const int64_t gate_stride_t,
                                                float * dst, const int64_t dst_stride_t,
                                                const ggml_cuda_ssm_conv_state_slots slots, const int nr) {
    constexpr int d_conv = 3;
    ggml_cuda_pdl_lc();
    const int c = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (c >= nr) {
        return;
    }

    float win[d_conv - 1 + n_t];
    const float * s = states + ids[0]*row_stride + (int64_t) c*(d_conv - 1);
#pragma unroll
    for (int k = 0; k < d_conv - 1; ++k) {
        win[k] = s[k];
    }
    float g[n_t];
#pragma unroll
    for (int t = 0; t < n_t; ++t) {
        win[d_conv - 1 + t] = a[t*ab_stride_t + c] * b[t*ab_stride_t + c];
        g[t] = gate[t*gate_stride_t + c];
    }

    float wv[d_conv];
#pragma unroll
    for (int j = 0; j < d_conv; ++j) {
        wv[j] = w[c*w_stride + j];
    }
    const float bias = 0.0f;

#pragma unroll
    for (int i = 0; i <= n_t; ++i) {
        float * slot = slots.dst[i];
        if (slot != nullptr) {
#pragma unroll
            for (int k = 0; k < d_conv - 1; ++k) {
                slot[(int64_t) c*(d_conv - 1) + k] = win[i + k];
            }
        }
    }

#pragma unroll
    for (int t = 0; t < n_t; ++t) {
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < d_conv; ++j) {
            sumf += win[t + j] * wv[j];
        }
        sumf += bias;
        dst[t*dst_stride_t + c] = g[t] * sumf;
    }
}

// The same chain for the Inkling 2 short conv: no silu, the output is (conv + x)*res_scale, x the new token itself, and
//   with r the residual stream added to it, r + (conv + x)*res_scale, rounded as the separate ADD rounds it. With dyn the
//   conv adds the taps of its head, conv + win[t + d_conv - 1 - lag]*dyn[lag, c/cph, t] for each lag in turn (a dynamic
//   conv of an Inkling 2 full-attention layer), rounded as the MULs and ADDs apart.
// epi: a norm of each head (ggml_cuda_ssm_conv_epi), a block being one head of GGML_CUDA_SSM_CONV_EPI_ROW channels, r null:
//   the sums of squares of each token over the block, then epi.out[t*nr + c] instead of dst
template <int d_conv, int n_t, bool epi>
static __global__ void ssm_conv_state_res_f32(const float * states, const int32_t * ids, const int64_t row_stride,
                                              const float * x, const int64_t x_stride_t, const int64_t x_stride_c,
                                              const float * w, const int64_t w_stride, const float res_scale,
                                              const float * r, const int64_t r_stride_t,
                                              const ggml_cuda_ssm_conv_dyn dyn,
                                              float * dst, const int64_t dst_stride_t,
                                              const ggml_cuda_ssm_conv_state_slots slots, const int nr,
                                              const ggml_cuda_ssm_conv_epi ep) {
    ggml_cuda_pdl_lc();
    const int c = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (c >= nr) {
        return;
    }

    float win[d_conv - 1 + n_t];
    const float * s = states + ids[0]*row_stride + (int64_t) c*(d_conv - 1);
#pragma unroll
    for (int k = 0; k < d_conv - 1; ++k) {
        win[k] = s[k];
    }
#pragma unroll
    for (int t = 0; t < n_t; ++t) {
        win[d_conv - 1 + t] = x[t*x_stride_t + c*x_stride_c];
    }

    float wv[d_conv];
#pragma unroll
    for (int j = 0; j < d_conv; ++j) {
        wv[j] = w[c*w_stride + j];
    }

#pragma unroll
    for (int i = 0; i <= n_t; ++i) {
        float * slot = slots.dst[i];
        if (slot != nullptr) {
#pragma unroll
            for (int k = 0; k < d_conv - 1; ++k) {
                slot[(int64_t) c*(d_conv - 1) + k] = win[i + k];
            }
        }
    }

#pragma unroll
    for (int t = 0; t < n_t; ++t) {
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < d_conv; ++j) {
            sumf += win[t + j] * wv[j];
        }
        if (dyn.taps != nullptr) {
            const float * tp = dyn.taps + (c/dyn.cph)*dyn.s_head + t*dyn.s_token;
#pragma unroll
            for (int lag = 0; lag < d_conv; ++lag) {
                sumf = __fadd_rn(sumf, __fmul_rn(win[t + d_conv - 1 - lag], tp[lag]));
            }
        }
        const float v = __fmul_rn(win[d_conv - 1 + t] + sumf, res_scale);
        if constexpr (epi) {
            win[t] = v; // the window columns of token t are no longer read
        } else {
            dst[t*dst_stride_t + c] = r != nullptr ? __fadd_rn(r[t*r_stride_t + c], v) : v;
        }
    }

    if constexpr (epi) {
        static_assert(GGML_CUDA_SSM_CONV_EPI_ROW % WARP_SIZE == 0, "a head in whole warps");
        constexpr int nwarps = GGML_CUDA_SSM_CONV_EPI_ROW/WARP_SIZE;
        __shared__ float red[nwarps][n_t];
        const int lane = threadIdx.x % WARP_SIZE;
        const int warp = threadIdx.x / WARP_SIZE;
#pragma unroll
        for (int t = 0; t < n_t; ++t) {
            const float ss = warp_reduce_sum(win[t]*win[t]);
            if (lane == 0) {
                red[warp][t] = ss;
            }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < n_t; ++t) {
            float ss = 0.0f;
#pragma unroll
            for (int k = 0; k < nwarps; ++k) {
                ss += red[k][t];
            }
            const float f = ep.mode == GGML_CUDA_SSM_CONV_EPI_L2_CLIP ?
                fminf(fmaxf(ep.t/(sqrtf(ss)*ep.scale + ep.bias), ep.lo), ep.hi) :
                rsqrtf(ss/GGML_CUDA_SSM_CONV_EPI_ROW + ep.eps);
            const float o = win[t]*f;
            if (ep.cache != nullptr) {
                const int64_t row = ep.idx_i64 ? ((const int64_t *) ep.idx)[t] : (int64_t) ((const int32_t *) ep.idx)[t];
                if (ep.cache_f16) {
                    ((half *) ep.cache)[row*ep.cache_row + c] = __float2half(o);
                } else {
                    ((float *) ep.cache)[row*ep.cache_row + c] = o;
                }
            } else {
                ep.out[(int64_t) t*nr + c] = o;
            }
        }
    }
}

void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_tensor * states, const ggml_tensor * ids,
                                 const ggml_tensor * x, const ggml_tensor * ssm_conv, ggml_tensor * silu,
                                 const ggml_cuda_ssm_conv_state_slots & slots, const ggml_tensor * gate,
                                 const ggml_tensor * x_a, const ggml_tensor * x_b, bool residual, float res_scale,
                                 const ggml_tensor * res_r, const ggml_cuda_ssm_conv_dyn dyn, const ggml_cuda_ssm_conv_epi epi) {
    const ggml_tensor * w = ssm_conv->src[1];

    const int nr  = (int) w->ne[1];
    const int n_t = (int) silu->ne[1];
    GGML_ASSERT(n_t >= 1 && n_t <= GGML_CUDA_SSM_CONV_STATE_MAX_TOKENS);

    const int threads = 128;
    static_assert(threads == GGML_CUDA_SSM_CONV_EPI_ROW, "a block is a head of the epilogue");
    GGML_ASSERT(epi.mode == GGML_CUDA_SSM_CONV_EPI_NONE || (residual && res_r == nullptr && nr % threads == 0));
    const ggml_cuda_kernel_launch_params launch_params((nr + threads - 1) / threads, threads, 0, ctx.stream());

    const size_t ts = sizeof(float);
    auto launch = [&](auto NT) {
        if (gate != nullptr) {
            ggml_cuda_kernel_launch(ssm_short_conv_state_f32<decltype(NT)::value>, launch_params,
                (const float *) states->data, (const int32_t *) ids->data, (int64_t) (states->nb[1]/ts),
                (const float *) x_a->data, (const float *) x_b->data, (int64_t) (x_a->nb[1]/ts),
                (const float *) w->data, (int64_t) (w->nb[1]/ts), (const float *) gate->data, (int64_t) (gate->nb[1]/ts),
                (float *) silu->data, (int64_t) (silu->nb[1]/ts), slots, nr);
            return;
        }
        if (residual) {
            const auto launch_res = [&](auto kernel) {
                ggml_cuda_kernel_launch(kernel, launch_params,
                    (const float *) states->data, (const int32_t *) ids->data, (int64_t) (states->nb[1]/ts),
                    (const float *) x->data, (int64_t) (x->nb[0]/ts), (int64_t) (x->nb[1]/ts),
                    (const float *) w->data, (int64_t) (w->nb[1]/ts), res_scale,
                    res_r ? (const float *) res_r->data : (const float *) nullptr, res_r ? (int64_t) (res_r->nb[1]/ts) : (int64_t) 0,
                    dyn, (float *) silu->data, (int64_t) (silu->nb[1]/ts), slots, nr, epi);
            };
            if (epi.mode != GGML_CUDA_SSM_CONV_EPI_NONE) {
                launch_res(ssm_conv_state_res_f32<4, decltype(NT)::value, true>);
            } else {
                launch_res(ssm_conv_state_res_f32<4, decltype(NT)::value, false>);
            }
            return;
        }
        ggml_cuda_kernel_launch(ssm_conv_state_f32<4, decltype(NT)::value>, launch_params,
            (const float *) states->data, (const int32_t *) ids->data, (int64_t) (states->nb[1]/ts),
            (const float *) x->data, (int64_t) (x->nb[0]/ts), (int64_t) (x->nb[1]/ts),
            (const float *) w->data, (int64_t) (w->nb[1]/ts), (const float *) nullptr,
            (float *) silu->data, (int64_t) (silu->nb[1]/ts), slots, nr);
    };
    if (gate != nullptr) {
        // channels contiguous in a, b and the gate, with the same token stride in a and b
        GGML_ASSERT(w->ne[0] == 3 && x_a != nullptr && x_b != nullptr);
        GGML_ASSERT(x_a->nb[0] == ts && x_b->nb[0] == ts && gate->nb[0] == ts && x_a->nb[1] == x_b->nb[1]);
    } else {
        GGML_ASSERT(w->ne[0] == 4 && x_a == nullptr);
    }
    switch (n_t) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: GGML_ABORT("fatal error");
    }
}

// The same for a longer batch, convolved as ssm_conv_long_token_f32 does: a thread takes one channel of split_n_t tokens
//   and loads its window of the concat, the columns before the first token from the cache row and the tokens of x after
//   them; the threads of the first tokens also store the windows of the rollback slots. A window reaches into the tokens
//   of the block before, which with dst on x may already be overwritten: the first d_conv - 1 columns of every block
//   then come from ssm_conv_state_halo_f32, run before, which also stores the slot windows, after it has read the start
//   state (a slot is usually the cache row the state comes from), and a thread writes only tokens it has read.
template <int d_conv, int split_n_t>
static __global__ void ssm_conv_state_halo_f32(const float * states, const int32_t * ids, const int64_t row_stride,
                                               const float * x, const int64_t x_stride_t, const int64_t x_stride_c,
                                               float * halo, const ggml_cuda_ssm_conv_state_long_slots slots,
                                               const int nr, const int n_blocks_t) {
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nr) {
        return;
    }
    const float * s = states + ids[0]*row_stride + (int64_t) c*(d_conv - 1);

    // the first columns of block b: the start state for the first, the last tokens of the block before for the others
    for (int b = blockIdx.y; b < n_blocks_t; b += gridDim.y) {
#pragma unroll
        for (int k = 0; k < d_conv - 1; ++k) {
            const int t = b*split_n_t - (d_conv - 1) + k;
            halo[((int64_t) b*(d_conv - 1) + k)*nr + c] = b == 0 ? s[k] : x[(int64_t) t*x_stride_t + (int64_t) c*x_stride_c];
        }
    }

    if (blockIdx.y == 0) {
        // constant indices keep the slot table among the kernel parameters instead of a copy in local memory
#pragma unroll
        for (int k = 0; k < GGML_CUDA_SSM_CONV_STATE_MAX_TOKENS + 1; ++k) {
            if (k >= slots.n) {
                break;
            }
#pragma unroll
            for (int kk = 0; kk < d_conv - 1; ++kk) {
                const int p = slots.start[k] + kk;
                slots.dst[k][(int64_t) c*(d_conv - 1) + kk] =
                    p < d_conv - 1 ? s[p] : x[(int64_t) (p - (d_conv - 1))*x_stride_t + (int64_t) c*x_stride_c];
            }
        }
    }
}

// res: the Inkling 2 residual epilogue instead of the silu, (conv + x)*res_scale and r added if not nullptr, rounded as
//   the separate ops (see ssm_conv_state_res_f32)
template <int d_conv, int split_n_t, bool res>
static __global__ void ssm_conv_state_long_f32(const float * states, const int32_t * ids, const int64_t row_stride,
                                               const float * x, const int64_t x_stride_t, const int64_t x_stride_c,
                                               const float * w, const int64_t w_stride, const float * bias,
                                               float * dst, const int64_t dst_stride_t, const float * halo,
                                               const ggml_cuda_ssm_conv_state_long_slots slots, const int nr, const int n_t,
                                               const float res_scale, const float * r, const int64_t r_stride_t) {
    ggml_cuda_pdl_lc();
    const int c  = blockIdx.x*blockDim.x + threadIdx.x;
    const int t0 = blockIdx.y*split_n_t;

    ggml_cuda_pdl_sync();
    if (c >= nr) {
        return;
    }

    const float * s = states + ids[0]*row_stride + (int64_t) c*(d_conv - 1);

    // column j of the window is column t0 + j of the concat
    constexpr int n_cols = d_conv - 1 + split_n_t;
    float win[n_cols];
#pragma unroll
    for (int j = 0; j < n_cols; ++j) {
        const int p = t0 + j;
        if (halo != nullptr && j < d_conv - 1) {
            win[j] = halo[((int64_t) blockIdx.y*(d_conv - 1) + j)*nr + c];
        } else {
            win[j] = p < d_conv - 1 ? s[p] : p - (d_conv - 1) < n_t ? x[(int64_t) (p - (d_conv - 1))*x_stride_t + (int64_t) c*x_stride_c] : 0.0f;
        }
    }

    if (blockIdx.y == 0) {
        // constant indices keep the slot table among the kernel parameters instead of a copy in local memory
#pragma unroll
        for (int k = 0; k < GGML_CUDA_SSM_CONV_STATE_MAX_TOKENS + 1; ++k) {
            if (k >= slots.n) {
                break;
            }
#pragma unroll
            for (int kk = 0; kk < d_conv - 1; ++kk) {
                const int p = slots.start[k] + kk;
                slots.dst[k][(int64_t) c*(d_conv - 1) + kk] =
                    p < d_conv - 1 ? s[p] : x[(int64_t) (p - (d_conv - 1))*x_stride_t + (int64_t) c*x_stride_c];
            }
        }
    }

    float wv[d_conv];
#pragma unroll
    for (int j = 0; j < d_conv; ++j) {
        wv[j] = w[c*w_stride + j];
    }
    const float b = bias != nullptr ? bias[c] : 0.0f;

#pragma unroll
    for (int i = 0; i < split_n_t; ++i) {
        if (t0 + i >= n_t) {
            break;
        }
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < d_conv; ++j) {
            sumf += win[i + j] * wv[j];
        }
        if constexpr (res) {
            const float v = __fmul_rn(win[i + d_conv - 1] + sumf, res_scale);
            dst[(int64_t) (t0 + i)*dst_stride_t + c] = r != nullptr ? __fadd_rn(r[(int64_t) (t0 + i)*r_stride_t + c], v) : v;
        } else {
            sumf += b;
            dst[(int64_t) (t0 + i)*dst_stride_t + c] = ggml_cuda_op_silu_single(sumf);
        }
    }
}

void ggml_cuda_op_ssm_conv_state_long(ggml_backend_cuda_context & ctx, const ggml_tensor * states, const ggml_tensor * ids,
                                      const ggml_tensor * x, const ggml_tensor * ssm_conv, ggml_tensor * silu,
                                      const ggml_cuda_ssm_conv_state_long_slots & slots, bool residual, float res_scale,
                                      const ggml_tensor * res_r) {
    const ggml_tensor * w = ssm_conv->src[1];

    const int nr  = (int) w->ne[1];
    const int n_t = (int) silu->ne[1];
    GGML_ASSERT(w->ne[0] == 4 && silu->ne[2] == 1);

    constexpr int threads   = 128;
    constexpr int split_n_t = 32;
    const int     n_blocks_t = (n_t + split_n_t - 1) / split_n_t;
    const size_t  ts         = sizeof(float);

    // silu on x: the columns each block reads from the block before, and the slot windows, go first
    ggml_cuda_pool_alloc<float> halo(ctx.pool());
    ggml_cuda_ssm_conv_state_long_slots slots_long = slots;
    if (silu->data == x->data) {
        halo.alloc((size_t) n_blocks_t*3*nr);
        const dim3 blocks_halo((nr + threads - 1) / threads, std::min(n_blocks_t, 16), 1);
        ssm_conv_state_halo_f32<4, split_n_t><<<blocks_halo, threads, 0, ctx.stream()>>>(
            (const float *) states->data, (const int32_t *) ids->data, (int64_t) (states->nb[1]/ts),
            (const float *) x->data, (int64_t) (x->nb[0]/ts), (int64_t) (x->nb[1]/ts), halo.get(), slots, nr, n_blocks_t);
        slots_long.n = 0;
    }

    const ggml_cuda_kernel_launch_params launch_params(dim3((nr + threads - 1) / threads, n_blocks_t, 1), threads, 0, ctx.stream());
    const float * r_d = res_r ? (const float *) res_r->data : nullptr;
    const int64_t r_s = res_r ? (int64_t) (res_r->nb[1]/ts) : 0;
    ggml_cuda_kernel_launch(residual ? ssm_conv_state_long_f32<4, split_n_t, true> : ssm_conv_state_long_f32<4, split_n_t, false>,
        launch_params,
        (const float *) states->data, (const int32_t *) ids->data, (int64_t) (states->nb[1]/ts),
        (const float *) x->data, (int64_t) (x->nb[0]/ts), (int64_t) (x->nb[1]/ts),
        (const float *) w->data, (int64_t) (w->nb[1]/ts), (const float *) nullptr,
        (float *) silu->data, (int64_t) (silu->nb[1]/ts), (const float *) halo.ptr, slots_long, nr, n_t, res_scale, r_d, r_s);
}

// The replay chain, more than one block of tokens: the first d_conv - 1 columns of the concat of every block (the
//   window for the first, the last tokens of the block before for the others, which with silu on x may already be
//   overwritten when the block reads them) and then the n_dst history columns, before the convolution. A thread
//   reads the window of its channel before it writes the history columns of that channel.
template <int d_conv, int split_n_t>
static __global__ void ssm_conv_replay_halo_f32(const ggml_cuda_ssm_conv_replay_args a, const float * x, const int64_t x_stride_t,
                                                float * halo, const int nr, const int n_t, const int n_blocks_t) {
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nr) {
        return;
    }
    const float * hist = a.states + (int64_t) a.ids[0]*a.row_stride + c;
    const auto col = [&](const int p) {
        return p < d_conv - 1 ? hist[(int64_t) a.win_cols[p]*a.col_stride] : x[(int64_t) (p - (d_conv - 1))*x_stride_t + c];
    };

    for (int b = blockIdx.y; b < n_blocks_t; b += gridDim.y) {
#pragma unroll
        for (int k = 0; k < d_conv - 1; ++k) {
            halo[((int64_t) b*(d_conv - 1) + k)*nr + c] = col(b*split_n_t + k);
        }
    }

    if (blockIdx.y == 0) {
        const int p0 = d_conv - 1 + n_t - a.n_dst;
        for (int j = 0; j < a.n_dst; ++j) {
            const float v = col(p0 + j);
            a.dst_hist[(int64_t) j*a.hist_stride + c] = v;
        }
    }
}

// one channel of split_n_t tokens a thread, convolved as ssm_conv_f32 / ssm_conv_long_token_f32 and the SILU: all of its
//   columns are read before it writes. With one block of tokens (n_t <= split_n_t, halo nullptr) it reads the window
//   and also stores the history columns (tail), else ssm_conv_replay_halo_f32 did and left the first columns in halo.
template <int d_conv, int split_n_t>
static __global__ void ssm_conv_replay_f32(const ggml_cuda_ssm_conv_replay_args a, const float * x, const int64_t x_stride_t,
                                           const float * w, const int64_t w_stride, float * dst, const int64_t dst_stride_t,
                                           const float * halo, const int nr, const int n_t, const bool tail) {
    ggml_cuda_pdl_lc();
    const int c  = blockIdx.x*blockDim.x + threadIdx.x;
    const int t0 = blockIdx.y*split_n_t;

    ggml_cuda_pdl_sync();
    if (c >= nr) {
        return;
    }

    const float * hist = a.states + (int64_t) a.ids[0]*a.row_stride + c;

    // column j of the window is column t0 + j of the concat
    constexpr int n_cols = d_conv - 1 + split_n_t;
    float win[n_cols];
#pragma unroll
    for (int j = 0; j < n_cols; ++j) {
        const int p = t0 + j;
        if (halo != nullptr && j < d_conv - 1) {
            win[j] = halo[((int64_t) blockIdx.y*(d_conv - 1) + j)*nr + c];
        } else {
            win[j] = p < d_conv - 1 ? hist[(int64_t) a.win_cols[p]*a.col_stride] :
                     p - (d_conv - 1) < n_t ? x[(int64_t) (p - (d_conv - 1))*x_stride_t + c] : 0.0f;
        }
    }

    if (tail) {
        // one block: columns d_conv - 1 + n_t - n_dst .. d_conv - 2 + n_t of the concat, all in win
        const int p0 = d_conv - 1 + n_t - a.n_dst;
#pragma unroll
        for (int j = 0; j < n_cols; ++j) {
            if (j >= p0 && j < d_conv - 1 + n_t) {
                a.dst_hist[(int64_t) (j - p0)*a.hist_stride + c] = win[j];
            }
        }
    }

    float wv[d_conv];
#pragma unroll
    for (int j = 0; j < d_conv; ++j) {
        wv[j] = w[c*w_stride + j];
    }

#pragma unroll
    for (int i = 0; i < split_n_t; ++i) {
        if (t0 + i >= n_t) {
            break;
        }
        dst[(int64_t) (t0 + i)*dst_stride_t + c] = ggml_cuda_ssm_conv_silu<d_conv>(win + i, wv, 0.0f);
    }
}

void ggml_cuda_op_ssm_conv_replay(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_replay_args & a,
                                  const ggml_tensor * x, const ggml_tensor * ssm_conv, ggml_tensor * silu) {
    const ggml_tensor * w = ssm_conv->src[1];

    // the SILU may be of a reshape of the convolution: contiguous, channel c of token t at t*nr + c
    const int nr  = (int) w->ne[1];
    const int n_t = (int) ssm_conv->ne[1];
    GGML_ASSERT(w->ne[0] == 4 && ssm_conv->ne[2] == 1 && x->nb[0] == sizeof(float) && ggml_is_contiguous(silu) &&
                ggml_nelements(silu) == (int64_t) nr*n_t);
    GGML_ASSERT(a.n_dst >= 1 && a.n_dst <= 3 + n_t);

    constexpr int threads = 128;
    const size_t  ts      = sizeof(float);
    const int64_t x_st    = (int64_t) (x->nb[1]/ts);
    const int64_t dst_st  = nr;

    if (n_t <= GGML_CUDA_SSM_CONV_STATE_MAX_TOKENS) {
        constexpr int split_n_t = GGML_CUDA_SSM_CONV_STATE_MAX_TOKENS;
        const ggml_cuda_kernel_launch_params launch_params(dim3((nr + threads - 1) / threads, 1, 1), threads, 0, ctx.stream());
        ggml_cuda_kernel_launch(ssm_conv_replay_f32<4, split_n_t>, launch_params, a, (const float *) x->data, x_st,
            (const float *) w->data, (int64_t) (w->nb[1]/ts), (float *) silu->data, dst_st, (const float *) nullptr, nr, n_t, true);
        return;
    }

    constexpr int split_n_t  = 32;
    const int     n_blocks_t = (n_t + split_n_t - 1) / split_n_t;

    // the first columns of every block go first: the window, before the history columns overwrite it, and with silu on
    //   x the tokens before each block
    ggml_cuda_pool_alloc<float> halo(ctx.pool(), (size_t) n_blocks_t*3*nr);
    const dim3 blocks_halo((nr + threads - 1) / threads, std::min(n_blocks_t, 16), 1);
    ssm_conv_replay_halo_f32<4, split_n_t><<<blocks_halo, threads, 0, ctx.stream()>>>(
        a, (const float *) x->data, x_st, halo.get(), nr, n_t, n_blocks_t);

    const ggml_cuda_kernel_launch_params launch_params(dim3((nr + threads - 1) / threads, n_blocks_t, 1), threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(ssm_conv_replay_f32<4, split_n_t>, launch_params, a, (const float *) x->data, x_st,
        (const float *) w->data, (int64_t) (w->nb[1]/ts), (float *) silu->data, dst_st, (const float *) halo.get(), nr, n_t, false);
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    }
}
