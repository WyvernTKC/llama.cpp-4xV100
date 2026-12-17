#include "common-context.cuh"
#include "common-launch.cuh"
#include "unary.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"

#include <type_traits>


static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    float comb[DSV4_HC*DSV4_HC];
    dsv4_hc_comb_one(mixes + it*sm1, sm0, scale[2*ss0], base, sb0, eps, n_iter, comb);

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// the fast division by d of the indices of nr elements, or none (z == 0) when they do not fit 31 bits: a 64-bit division
//   is a long software routine
static uint3 dsv4_hc_fastdiv(const int64_t nr, const int64_t d) {
    return nr <= INT_MAX ? init_fastdiv_values((uint64_t) d) : make_uint3(0, 0, 0);
}

// q8_copy: one token, also the q8_1 copy of the output (padded to k_padded) for the MMVQ matmul that reads it
template <bool gated, bool q8_copy>
static __global__ void dsv4_hc_pre_f32(
        const float * x,
        const float * weights,
        float * dst,
        int64_t n_embd,
        const uint3 n_embd_fd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        block_q8_1 * q8,
        int64_t k_padded) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        if constexpr (q8_copy) {
            // whole warps, nr being a multiple of 32
            if (ir < k_padded) {
                quantize_q8_1_lane(0.0f, q8 + ir/QK8_1, ir % QK8_1);
            }
        }
        return;
    }

    ggml_cuda_pdl_sync();

    int64_t i0;
    int64_t it;
    if (n_embd_fd.z != 0) {
        const uint2 qr = fast_div_modulo((uint32_t) ir, n_embd_fd);
        it = qr.x;
        i0 = qr.y;
    } else {
        i0 = ir % n_embd;
        it = ir / n_embd;
    }

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        } else {
            wv = weights[ih*sw0 + it*sw1];
        }
        sum += xv * wv;
    }

    const float v = scale * sum;
    dst[i0*sd0 + it*sd1] = v;
    if constexpr (q8_copy) {
        quantize_q8_1_lane(v, q8 + ir/QK8_1, ir % QK8_1);
    }
}

// DSV4_HC_PRE (not gated) with its weights computed in place from the mixes: MUL, ADD, SIGMOID, SCALE rounded as
//   mul_add_sigmoid_scale_f32 does, then the sum as dsv4_hc_pre_f32 forms it. hc <= 4.
template <bool q8_copy>
static __global__ void dsv4_hc_pre_coef_f32(
        const float * x, const float * mixes, const float * m, const float * a, float * dst, const int64_t n_embd,
        const uint3 n_embd_fd, const int hc, const int64_t n_tokens, const int64_t sx0, const int64_t sx1, const int64_t sx2,
        const int64_t smix1, const int ne_m, const int ne_a, const float ws, const float wb, const int64_t sd0,
        const int64_t sd1, const float scale, block_q8_1 * q8, const int64_t k_padded) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        if constexpr (q8_copy) {
            // whole warps, nr being a multiple of 32
            if (ir < k_padded) {
                quantize_q8_1_lane(0.0f, q8 + ir/QK8_1, ir % QK8_1);
            }
        }
        return;
    }

    ggml_cuda_pdl_sync();

    int64_t i0;
    int64_t it;
    if (n_embd_fd.z != 0) {
        const uint2 qr = fast_div_modulo((uint32_t) ir, n_embd_fd);
        it = qr.x;
        i0 = qr.y;
    } else {
        i0 = ir % n_embd;
        it = ir / n_embd;
    }

    float sum = 0.0f;
    for (int ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        const float sv = ggml_cuda_op_sigmoid_single(__fadd_rn(__fmul_rn(mixes[it*smix1 + ih], m[ih % ne_m]), a[ih % ne_a]));
        const float wv = ws * sv + wb;
        sum += xv * wv;
    }

    const float v = scale * sum;
    dst[i0*sd0 + it*sd1] = v;
    if constexpr (q8_copy) {
        quantize_q8_1_lane(v, q8 + ir/QK8_1, ir % QK8_1);
    }
}

template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd,
        const uint3 n_embd_fd,
        int64_t hc,
        const uint3 hc_fd,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float ps_in, float pb_in, float ps_out, float pb_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    int64_t i0;
    int64_t idst;
    int64_t it;
    if (n_embd_fd.z != 0) {
        const uint2 qr0 = fast_div_modulo((uint32_t) ir, n_embd_fd);
        const uint2 qr1 = fast_div_modulo(qr0.x, hc_fd);
        i0   = qr0.y;
        idst = qr1.y;
        it   = qr1.x;
    } else {
        i0   = ir % n_embd;
        idst = (ir / n_embd) % hc;
        it   = ir / (n_embd * hc);
    }

    const float p = dsv4_hc_post_weight<gated>(post[idst*sp0 + it*sp1], ps_in, pb_in, ps_out, pb_out);
    float sum;
    if constexpr (has_comb) {
        sum = x[i0*sx0 + it*sx1] * p;
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
        }
    } else {
        sum = dsv4_hc_post_identity(x[i0*sx0 + it*sx1], p, residual[i0*sr0 + idst*sr1 + it*sr2]);
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;

    // one token: the q8_1 copy of the output for the MMVQ matmul that reads it
    int64_t      ne_padded = 0;
    block_q8_1 * q8        = nullptr;
    if (n_tokens == 1 && n_embd % QK8_1 == 0 && nbd0 == sizeof(float)) {
        q8 = (block_q8_1 *) ctx.q8_1_emit_alloc(dst, ne_padded);
    }

    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((std::max(nr, ne_padded) + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = q8 ? (gated ? dsv4_hc_pre_f32<true, true> : dsv4_hc_pre_f32<false, true>) :
                       (gated ? dsv4_hc_pre_f32<true, false> : dsv4_hc_pre_f32<false, false>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
            n_embd, dsv4_hc_fastdiv(std::max(nr, ne_padded), n_embd), hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
            nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float),
            scale, q8, ne_padded);
}

void ggml_cuda_op_dsv4_hc_pre_coef(ggml_backend_cuda_context & ctx, const ggml_tensor * mul_w, const ggml_tensor * add_w,
                                   const ggml_tensor * scale_w, ggml_tensor * dst) {
    const ggml_tensor * x     = dst->src[0];
    const ggml_tensor * mixes = mul_w->src[0];
    const ggml_tensor * m     = mul_w->src[1];
    const ggml_tensor * a     = add_w->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32 && mixes->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(x->ne[1] <= 4 && mixes->ne[0] == x->ne[1] && mixes->nb[0] == sizeof(float));

    float ws = 1.0f;
    float wb = 0.0f;
    memcpy(&ws, (const float *) scale_w->op_params + 0, sizeof(float));
    memcpy(&wb, (const float *) scale_w->op_params + 1, sizeof(float));
    const float scale = ggml_get_op_params_f32(dst, 0);

    const int64_t n_embd   = x->ne[0];
    const int     hc       = (int) x->ne[1];
    const int64_t n_tokens = x->ne[2];
    const int64_t nr       = n_embd * n_tokens;

    // one token: the q8_1 copy of the output for the MMVQ matmul that reads it
    int64_t      ne_padded = 0;
    block_q8_1 * q8        = nullptr;
    if (n_tokens == 1 && n_embd % QK8_1 == 0 && dst->nb[0] == sizeof(float)) {
        q8 = (block_q8_1 *) ctx.q8_1_emit_alloc(dst, ne_padded);
    }

    const int block_size = 256;
    const dim3 grid_dims((std::max(nr, ne_padded) + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(q8 ? dsv4_hc_pre_coef_f32<true> : dsv4_hc_pre_coef_f32<false>, launch_params,
        (const float *) x->data, (const float *) mixes->data, (const float *) m->data, (const float *) a->data,
        (float *) dst->data, n_embd, dsv4_hc_fastdiv(std::max(nr, ne_padded), n_embd), hc, n_tokens,
        (int64_t) (x->nb[0]/sizeof(float)), (int64_t) (x->nb[1]/sizeof(float)), (int64_t) (x->nb[2]/sizeof(float)),
        (int64_t) (mixes->nb[1]/sizeof(float)), (int) m->ne[0], (int) a->ne[0], ws, wb,
        (int64_t) (dst->nb[0]/sizeof(float)), (int64_t) (dst->nb[1]/sizeof(float)), scale, q8, ne_padded);
}

static void ggml_cuda_op_dsv4_hc_post_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * scale_in, const ggml_tensor * scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const bool          gated    = scale_in != nullptr;
    const ggml_tensor * post     = gated ? scale_in->src[0] : dst->src[2];
    const ggml_tensor * comb     = dst->src[3];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    float ps_in = 1.0f, pb_in = 0.0f, ps_out = 1.0f, pb_out = 0.0f;
    if (gated) {
        memcpy(&ps_in,  (const float *) scale_in->op_params  + 0, sizeof(float));
        memcpy(&pb_in,  (const float *) scale_in->op_params  + 1, sizeof(float));
        memcpy(&ps_out, (const float *) scale_out->op_params + 0, sizeof(float));
        memcpy(&pb_out, (const float *) scale_out->op_params + 1, sizeof(float));
    }

    auto kernel = comb ? (gated ? dsv4_hc_post_f32<true, true>  : dsv4_hc_post_f32<true, false>) :
                         (gated ? dsv4_hc_post_f32<false, true> : dsv4_hc_post_f32<false, false>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, dsv4_hc_fastdiv(nr, n_embd), hc, dsv4_hc_fastdiv(nr, hc), n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            ps_in, pb_in, ps_out, pb_out);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_dsv4_hc_post_impl(ctx, dst, nullptr, nullptr);
}

void ggml_cuda_op_dsv4_hc_post_gated(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * scale_in, const ggml_tensor * scale_out) {
    ggml_cuda_op_dsv4_hc_post_impl(ctx, dst, scale_in, scale_out);
}

// qwen4exp, 1 to hc tokens: SCALE -> SILU of the low-rank mix, its up projection (q8_0) and the gated DSV4_HC_PRE that
//   reads it in one launch. A block owns 32 columns of all hc streams: their rows go to shared memory with coalesced
//   loads, a lane sums one row for each token, and warp t writes token t's 32 mixed values and their q8_1 block. The SILU
//   input is quantized as scale_unary_kernel does it, the mix is formed as in dsv4_hc_pre_f32; a row sums its blocks in
//   order, which is not the order of mul_mat_vec_q, so the result is not bitwise that of the three launches. A token's
//   result does not depend on the other tokens: the verify step of a draft computes what one-token decode does.
//   Past one token a second set of hc warps sums every other token's rows (a block is alone on its SM).
template <int hc, int k_blocks, int ntok>
__launch_bounds__(WARP_SIZE*hc*(ntok > 1 ? 2 : 1), 1)
static __global__ void dsv4_hc_up_pre_q8_0(
        const float * lo, const char * w_up, const float * x, float * dst, block_q8_1 * q8, const float lo_scale,
        const float lo_bias, const int n_embd, const int64_t sx1, const float scale, const int slo1, const int sx2,
        const int sd1, const int q8_row_blocks) {
    static_assert(k_blocks % 2 == 0, "a row must be whole ints");
    static_assert(ntok >= 1 && ntok <= hc, "a warp writes each token");
    constexpr int nsplit = ntok > 1 ? 2 : 1;
    constexpr int nwarps = hc*nsplit;
    constexpr int row_ints   = k_blocks*sizeof(block_q8_0)/sizeof(int);
    constexpr int chunk_int4 = WARP_SIZE*row_ints/4; // the 32 rows of one stream
    static_assert((WARP_SIZE*row_ints) % 4 == 0, "32 rows must be whole int4");

    __shared__ int4       rows_s4[hc*chunk_int4];
    __shared__ block_q8_1 y_s[ntok][k_blocks];
    __shared__ float      g_s[ntok][hc][WARP_SIZE];

    ggml_cuda_pdl_lc();
    const int lane = threadIdx.x;
    const int w    = threadIdx.y;
    const int s    = w % hc; // the stream of this warp's rows
    const int h    = w / hc; // and its tokens, those t with t % nsplit == h
    const int j0   = blockIdx.x*WARP_SIZE;

    if (j0 >= n_embd) {
        // the padding blocks of the q8_1 copy
        if (q8 && w < ntok) {
            quantize_q8_1_lane(0.0f, q8 + w*q8_row_blocks + blockIdx.x, lane);
        }
        return;
    }

    // the weights are not written by an earlier kernel, so they load before the dependency wait; all of a thread's loads go
    //   out before the first store (a loop of 4 loads and 4 stores waited ~6 round trips), and land while y is quantized
    constexpr int n_int4     = hc*chunk_int4;
    constexpr int per_thread = (n_int4 + nwarps*WARP_SIZE - 1) / (nwarps*WARP_SIZE);
    int4 wv[per_thread];
#pragma unroll
    for (int k = 0; k < per_thread; ++k) {
        const int i = (w + k*nwarps)*WARP_SIZE + lane;
        if (i < n_int4) {
            const int is = i / chunk_int4;
            wv[k] = ((const int4 *) (w_up + ((int64_t) is*n_embd + j0)*row_ints*sizeof(int)))[i % chunk_int4];
        }
    }

    ggml_cuda_pdl_sync();
    // the mixed values of token w, read by the epilogue
    float xv[hc];
    if (w < ntok) {
#pragma unroll
        for (int ih = 0; ih < hc; ++ih) {
            xv[ih] = x[w*sx2 + j0 + lane + ih*sx1];
        }
    }
    constexpr int tb_per_warp = (ntok*k_blocks + nwarps - 1) / nwarps;
    float lov[tb_per_warp];
#pragma unroll
    for (int k = 0; k < tb_per_warp; ++k) {
        const int tb = w + k*nwarps;
        if (tb < ntok*k_blocks) {
            lov[k] = lo[(tb / k_blocks)*slo1 + (tb % k_blocks)*QK8_1 + lane];
        }
    }
#pragma unroll
    for (int k = 0; k < tb_per_warp; ++k) {
        const int tb = w + k*nwarps;
        if (tb < ntok*k_blocks) {
            const float v = ggml_cuda_op_silu_single(lo_scale*lov[k] + lo_bias);
            quantize_q8_1_lane(v, y_s[tb / k_blocks] + tb % k_blocks, lane);
        }
    }
#pragma unroll
    for (int k = 0; k < per_thread; ++k) {
        const int i = (w + k*nwarps)*WARP_SIZE + lane;
        if (i < n_int4) {
            rows_s4[i] = wv[k];
        }
    }
    __syncthreads();

    // a row starts on a word; a block of 34 bytes starts on one when its index is even
    const int * row = (const int *) rows_s4 + (s*WARP_SIZE + lane)*row_ints;
    // rows of an even number of words (k = 256: 68) put lanes 32/nconf apart on one bank. Lane group g then starts its
    //   row 2g blocks later (17g words, a bank of its own) and wraps around; that keeps the parity of each block. Rows of
    //   an odd number of words (k = 320: 85) sum their blocks in order
    constexpr int nconf = (row_ints & -row_ints) < WARP_SIZE ? (row_ints & -row_ints) : WARP_SIZE;
    static_assert(nconf == 1 || 2*(nconf - 1) < k_blocks, "a lane group needs blocks of its own to start on");
    const int rot = nconf > 1 ? 2*(lane / (WARP_SIZE/nconf)) : 0;
    float acc[ntok];
#pragma unroll
    for (int t = 0; t < ntok; ++t) {
        acc[t] = 0.0f;
    }
#pragma unroll
    for (int b0 = 0; b0 < k_blocks; ++b0) {
        const int b  = nconf > 1 ? (b0 + rot) % k_blocks : b0;
        const int w0 = b*(int) sizeof(block_q8_0)/(int) sizeof(int);
        int   q[QI8_0];
        float d;
        if (b0 % 2 == 0) { // the parity of b
            d = __half2float(__ushort_as_half((unsigned short) (row[w0] & 0xFFFF)));
#pragma unroll
            for (int i = 0; i < QI8_0; ++i) {
                q[i] = __funnelshift_r(row[w0 + i], row[w0 + i + 1], 16);
            }
        } else {
            d = __half2float(__ushort_as_half((unsigned short) ((unsigned int) row[w0] >> 16)));
#pragma unroll
            for (int i = 0; i < QI8_0; ++i) {
                q[i] = row[w0 + 1 + i];
            }
        }
#pragma unroll
        for (int t = 0; t < ntok; ++t) {
            if (t % nsplit != h) {
                continue;
            }
            const int * u = (const int *) y_s[t][b].qs;
            int sumi = 0;
#pragma unroll
            for (int i = 0; i < QI8_0; ++i) {
                sumi = ggml_cuda_dp4a(q[i], u[i], sumi);
            }
            acc[t] += d*__low2float(y_s[t][b].ds) * (float) sumi;
        }
    }
#pragma unroll
    for (int t = 0; t < ntok; ++t) {
        if (t % nsplit == h) {
            g_s[t][s][lane] = acc[t];
        }
    }
    __syncthreads();

    if (w < ntok) {
        const int t = w;
        const int j = j0 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int ih = 0; ih < hc; ++ih) {
            const float gw = 1.0f / (1.0f + expf(-g_s[t][ih][lane]));
            sum += xv[ih] * gw;
        }
        const float v = scale * sum;
        dst[t*sd1 + j] = v;
        if (q8) {
            quantize_q8_1_lane(v, q8 + t*q8_row_blocks + blockIdx.x, lane);
        }
    }
}

// one step of a transposed warp sum of 2n values: a lane keeps n of them, those its partner at xor off does not keep, and
//   adds the partner's copy of them
template <int n, int off>
static __device__ __forceinline__ void dsv4_hc_reduce_half(float * v, const int lane) {
    const bool hi = lane & off;
#pragma unroll
    for (int i = 0; i < n; ++i) {
        const float send = hi ? v[i]     : v[i + n];
        const float keep = hi ? v[i + n] : v[i];
        v[i] = keep + __shfl_xor_sync(0xFFFFFFFF, send, off, WARP_SIZE);
    }
}

// qwen4exp, 1 to hc tokens: as dsv4_hc_up_pre_q8_0 for an F16 or BF16 up projection of k = 256 (a row is 512 bytes, one
//   int4 for each lane). The rows go to registers, not shared memory: warp w sums 16 rows (32 columns of the hc streams
//   over 8 warps), each lane the same 8 columns of each row, against the F32 SILU output (not rounded, as the unfused
//   matmul reads it); a transposed shuffle tree sums the 16 rows in 16 shuffles. Not bitwise that of the three launches
//   (summation order); a token's result does not depend on the other tokens.
// nparts > 0 (the second launch of dsv4_hc_boundary): lo holds nparts partial sums of each row of the down + inject
//   projection, slo1 apart, those of token t from t*nparts*slo1, summed here in order; block 0 also stores the lo_rows
//   sums of each token to lo_out (the projection's output, lo_rows a token, which later nodes read).
template <typename T, int hc, int k, int ntok, int nparts = 0>
__launch_bounds__(WARP_SIZE*hc*WARP_SIZE/16, 1)
static __global__ void dsv4_hc_up_pre_f16(
        const float * lo, const char * w_up, const float * x, float * dst, block_q8_1 * q8, const float lo_scale,
        const float lo_bias, const int n_embd, const int64_t sx1, const float scale, const int slo1, const int sx2,
        const int sd1, const int q8_row_blocks, const int64_t nbw1, float * lo_out, const int lo_rows) {
    static_assert(ntok >= 1 && ntok <= hc, "a warp writes each token");
    constexpr int rpw = 16;                            // rows of a warp
    constexpr int ne  = (int) (sizeof(int4)/sizeof(T)); // weights of a lane in a row
    static_assert(k*(int) sizeof(T) == WARP_SIZE*(int) sizeof(int4), "a lane loads one int4 of each row");
    static_assert((hc*WARP_SIZE) % rpw == 0 && hc*WARP_SIZE/rpw >= ntok, "a block has a warp for each token");

    __shared__ float g_s[ntok][hc][WARP_SIZE];

    ggml_cuda_pdl_lc();
    const int lane = threadIdx.x;
    const int w    = threadIdx.y;
    const int j0   = blockIdx.x*WARP_SIZE;

    if (j0 >= n_embd) {
        // the padding blocks of the q8_1 copy
        if (q8 && w < ntok) {
            quantize_q8_1_lane(0.0f, q8 + w*q8_row_blocks + blockIdx.x, lane);
        }
        return;
    }

    // the weights are not written by an earlier kernel: all 16 loads go out before the dependency wait
    const int s  = w*rpw / WARP_SIZE; // the stream of this warp's rows
    const int c0 = w*rpw % WARP_SIZE; // and the column of its first row in the block
    const char * wp = w_up + ((int64_t) s*n_embd + j0 + c0)*nbw1 + lane*(int) sizeof(int4);
    int4 wv[rpw];
#pragma unroll
    for (int r = 0; r < rpw; ++r) {
        wv[r] = *(const int4 *) (wp + r*nbw1);
    }

    ggml_cuda_pdl_sync();
    // the mixed values of token w, read by the epilogue
    float xv[hc];
    if (w < ntok) {
#pragma unroll
        for (int ih = 0; ih < hc; ++ih) {
            xv[ih] = x[w*sx2 + j0 + lane + ih*sx1];
        }
    }
    float y[ntok][ne];
    if constexpr (nparts > 0 && ntok > 1) {
        // the sums of the partials go through shared memory, each loaded and summed once a block instead of by every
        //   warp; block 0 also stores them, and those of the rows past k, to lo_out. Same sums as at one token.
        constexpr int nthreads = hc*WARP_SIZE*WARP_SIZE/16;
        static_assert((ntok*k) % nthreads == 0, "whole rounds");
        __shared__ float y_s[ntok][k];
        const int tid = w*WARP_SIZE + lane;
#pragma unroll
        for (int i0 = 0; i0 < ntok*k; i0 += nthreads) {
            const int t = (i0 + tid) / k;
            const int r = (i0 + tid) % k;
            const float * lt = lo + t*nparts*slo1;
            float v = 0.0f;
#pragma unroll
            for (int p = 0; p < nparts; ++p) {
                v += lt[p*slo1 + r];
            }
            y_s[t][r] = ggml_cuda_op_silu_single(lo_scale*v + lo_bias);
            if (blockIdx.x == 0) {
                lo_out[t*lo_rows + r] = v;
            }
        }
        for (int i = tid; blockIdx.x == 0 && i < ntok*(lo_rows - k); i += nthreads) {
            const int t = i / (lo_rows - k);
            const int r = k + i % (lo_rows - k);
            const float * lt = lo + t*nparts*slo1;
            float v = 0.0f;
#pragma unroll
            for (int p = 0; p < nparts; ++p) {
                v += lt[p*slo1 + r];
            }
            lo_out[t*lo_rows + r] = v;
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < ntok; ++t) {
#pragma unroll
            for (int e = 0; e < ne; ++e) {
                y[t][e] = y_s[t][lane*ne + e];
            }
        }
    } else if constexpr (nparts > 0) {
#pragma unroll
        for (int t = 0; t < ntok; ++t) {
            const float * lt = lo + t*nparts*slo1;
#pragma unroll
            for (int e = 0; e < ne; ++e) {
                float v = 0.0f;
#pragma unroll
                for (int p = 0; p < nparts; ++p) {
                    v += lt[p*slo1 + lane*ne + e];
                }
                y[t][e] = ggml_cuda_op_silu_single(lo_scale*v + lo_bias);
            }
        }
        if (blockIdx.x == 0) {
#pragma unroll
            for (int t = 0; t < ntok; ++t) {
                const float * lt = lo + t*nparts*slo1;
                for (int r = w*WARP_SIZE + lane; r < lo_rows; r += blockDim.x*blockDim.y) {
                    float v = 0.0f;
#pragma unroll
                    for (int p = 0; p < nparts; ++p) {
                        v += lt[p*slo1 + r];
                    }
                    lo_out[t*lo_rows + r] = v;
                }
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < ntok; ++t) {
#pragma unroll
            for (int e = 0; e < ne; ++e) {
                y[t][e] = ggml_cuda_op_silu_single(lo_scale*lo[t*slo1 + lane*ne + e] + lo_bias);
            }
        }
    }

    float acc[ntok][rpw];
#pragma unroll
    for (int r = 0; r < rpw; ++r) {
        const T * wr = (const T *) &wv[r];
        float wf[ne];
#pragma unroll
        for (int e = 0; e < ne; ++e) {
            wf[e] = ggml_cuda_cast<float>(wr[e]);
        }
#pragma unroll
        for (int t = 0; t < ntok; ++t) {
            float a = 0.0f;
#pragma unroll
            for (int e = 0; e < ne; ++e) {
                a = fmaf(wf[e], y[t][e], a);
            }
            acc[t][r] = a;
        }
    }
    // lanes 2i and 2i+1 get the sum of row i
#pragma unroll
    for (int t = 0; t < ntok; ++t) {
        dsv4_hc_reduce_half<8, 16>(acc[t], lane);
        dsv4_hc_reduce_half<4,  8>(acc[t], lane);
        dsv4_hc_reduce_half<2,  4>(acc[t], lane);
        dsv4_hc_reduce_half<1,  2>(acc[t], lane);
        acc[t][0] += __shfl_xor_sync(0xFFFFFFFF, acc[t][0], 1, WARP_SIZE);
        if ((lane & 1) == 0) {
            g_s[t][s][c0 + lane/2] = acc[t][0];
        }
    }
    __syncthreads();

    if (w < ntok) {
        const int t = w;
        const int j = j0 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int ih = 0; ih < hc; ++ih) {
            const float gw = 1.0f / (1.0f + expf(-g_s[t][ih][lane]));
            sum += xv[ih] * gw;
        }
        const float v = scale * sum;
        dst[t*sd1 + j] = v;
        if (q8) {
            quantize_q8_1_lane(v, q8 + t*q8_row_blocks + blockIdx.x, lane);
        }
    }
}

static constexpr int DSV4_HC_UP_PRE_HC       = 4;
static constexpr int DSV4_HC_UP_PRE_K_BLOCKS = 10;  // q8_0 (Qwen3.8-Flash), and 8 (k = 256, Qwen4)
static constexpr int DSV4_HC_UP_PRE_K_F16    = 256; // F16 or BF16 (Qwen4)

bool ggml_cuda_should_fuse_dsv4_hc_up_pre(const ggml_tensor * scale, const ggml_tensor * silu, const ggml_tensor * mm,
        const ggml_tensor * pre) {
    if (scale->op != GGML_OP_SCALE || silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
            mm->op != GGML_OP_MUL_MAT || pre->op != GGML_OP_DSV4_HC_PRE || silu->src[0] != scale || mm->src[1] != silu ||
            ggml_get_op_params_i32(pre, 1) == 0) {
        return false;
    }
    const ggml_tensor * lo = scale->src[0];
    const ggml_tensor * w  = mm->src[0];
    const ggml_tensor * x  = pre->src[0];
    const ggml_tensor * g  = pre->src[1];
    const int64_t n_embd = x->ne[0];

    // q8_0: the rows of 32 columns of a stream load to shared memory as whole int4; F16 and BF16: each row loads as
    //   int4. GGML_CUDA_NO_HC_UP_PRE_F16 keeps the three launches for F16 and BF16 (A/B in one build)
    static const bool no_f16 = getenv("GGML_CUDA_NO_HC_UP_PRE_F16") != nullptr;
    bool w_ok = false;
    if (w->type == GGML_TYPE_Q8_0) {
        w_ok = (w->ne[0] == DSV4_HC_UP_PRE_K_BLOCKS*QK8_0 || w->ne[0] == 8*QK8_0) &&
            (n_embd*w->nb[1]) % 16 == 0 && (WARP_SIZE*w->nb[1]) % 16 == 0;
    } else if (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) {
        w_ok = !no_f16 && w->ne[0] == DSV4_HC_UP_PRE_K_F16 && w->nb[1] % 16 == 0;
    }

    // the gate is the matmul output read as n_embd x hc
    return w_ok && (g == mm || (g->view_src == mm && g->view_offs == 0)) && ggml_is_contiguous(g) && ggml_is_contiguous(mm) &&
        lo->type == GGML_TYPE_F32 && scale->type == GGML_TYPE_F32 && silu->type == GGML_TYPE_F32 &&
        mm->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && pre->type == GGML_TYPE_F32 && ggml_is_contiguous(w) &&
        x->ne[1] == DSV4_HC_UP_PRE_HC && x->ne[2] == mm->ne[1] && x->ne[3] == 1 && w->ne[1] == n_embd*DSV4_HC_UP_PRE_HC &&
        mm->ne[1] >= 1 && mm->ne[1] <= DSV4_HC_UP_PRE_HC && mm->ne[2] == 1 && mm->ne[3] == 1 &&
        ggml_is_contiguous(lo) && ggml_nelements(lo) == w->ne[0]*mm->ne[1] && pre->ne[1] == mm->ne[1] &&
        x->nb[0] == sizeof(float) && pre->nb[0] == sizeof(float) && n_embd % WARP_SIZE == 0 && n_embd <= INT_MAX &&
        (uintptr_t) w->data % 16 == 0 &&
        !ggml_cuda_tensors_overlap(pre, lo) && !ggml_cuda_tensors_overlap(pre, x) && !ggml_cuda_tensors_overlap(pre, w);
}

void ggml_cuda_op_dsv4_hc_up_pre(ggml_backend_cuda_context & ctx, const ggml_tensor * scale, const ggml_tensor * mm,
        ggml_tensor * pre) {
    const ggml_tensor * lo = scale->src[0];
    const ggml_tensor * w  = mm->src[0];
    const ggml_tensor * x  = pre->src[0];
    const int n_embd = (int) x->ne[0];

    float lo_scale;
    float lo_bias;
    memcpy(&lo_scale, (const float *) scale->op_params + 0, sizeof(float));
    memcpy(&lo_bias,  (const float *) scale->op_params + 1, sizeof(float));

    const int ntok = (int) mm->ne[1];

    int64_t      ne_padded = 0;
    block_q8_1 * q8        = (block_q8_1 *) ctx.q8_1_emit_alloc(pre, ne_padded, ntok);

    const dim3 grid_dims(std::max<int64_t>(n_embd, ne_padded)/WARP_SIZE, 1, 1);

    if (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) {
        const dim3 block_dims(WARP_SIZE, DSV4_HC_UP_PRE_HC*WARP_SIZE/16, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());
        const auto launch = [&](auto kernel) {
            ggml_cuda_kernel_launch(kernel, launch_params,
                    (const float *) lo->data, (const char *) w->data, (const float *) x->data, (float *) pre->data, q8,
                    lo_scale, lo_bias, n_embd, (int64_t) (x->nb[1] / sizeof(float)), ggml_get_op_params_f32(pre, 0),
                    (int) w->ne[0], (int) (x->nb[2] / sizeof(float)), (int) (pre->nb[1] / sizeof(float)), (int) (ne_padded / QK8_1),
                    (int64_t) w->nb[1], (float *) nullptr, 0);
        };
        constexpr int hc = DSV4_HC_UP_PRE_HC;
        constexpr int k  = DSV4_HC_UP_PRE_K_F16;
        if (w->type == GGML_TYPE_F16) {
            switch (ntok) {
                case 1: launch(dsv4_hc_up_pre_f16<half, hc, k, 1>); break;
                case 2: launch(dsv4_hc_up_pre_f16<half, hc, k, 2>); break;
                case 3: launch(dsv4_hc_up_pre_f16<half, hc, k, 3>); break;
                case 4: launch(dsv4_hc_up_pre_f16<half, hc, k, 4>); break;
                default: GGML_ABORT("dsv4_hc_up_pre: %d tokens", ntok);
            }
        } else {
            switch (ntok) {
                case 1: launch(dsv4_hc_up_pre_f16<nv_bfloat16, hc, k, 1>); break;
                case 2: launch(dsv4_hc_up_pre_f16<nv_bfloat16, hc, k, 2>); break;
                case 3: launch(dsv4_hc_up_pre_f16<nv_bfloat16, hc, k, 3>); break;
                case 4: launch(dsv4_hc_up_pre_f16<nv_bfloat16, hc, k, 4>); break;
                default: GGML_ABORT("dsv4_hc_up_pre: %d tokens", ntok);
            }
        }
        return;
    }

    const dim3 block_dims(WARP_SIZE, DSV4_HC_UP_PRE_HC*(ntok > 1 ? 2 : 1), 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());
    const auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, launch_params,
                (const float *) lo->data, (const char *) w->data, (const float *) x->data, (float *) pre->data, q8,
                lo_scale, lo_bias, n_embd, (int64_t) (x->nb[1] / sizeof(float)), ggml_get_op_params_f32(pre, 0),
                (int) w->ne[0], (int) (x->nb[2] / sizeof(float)), (int) (pre->nb[1] / sizeof(float)), (int) (ne_padded / QK8_1));
    };
    if (w->ne[0] == 8*QK8_0) {
        switch (ntok) {
            case 1: launch(dsv4_hc_up_pre_q8_0<DSV4_HC_UP_PRE_HC, 8, 1>); break;
            case 2: launch(dsv4_hc_up_pre_q8_0<DSV4_HC_UP_PRE_HC, 8, 2>); break;
            case 3: launch(dsv4_hc_up_pre_q8_0<DSV4_HC_UP_PRE_HC, 8, 3>); break;
            case 4: launch(dsv4_hc_up_pre_q8_0<DSV4_HC_UP_PRE_HC, 8, 4>); break;
            default: GGML_ABORT("dsv4_hc_up_pre: %d tokens", ntok);
        }
        return;
    }
    switch (ntok) {
        case 1: launch(dsv4_hc_up_pre_q8_0<DSV4_HC_UP_PRE_HC, DSV4_HC_UP_PRE_K_BLOCKS, 1>); break;
        case 2: launch(dsv4_hc_up_pre_q8_0<DSV4_HC_UP_PRE_HC, DSV4_HC_UP_PRE_K_BLOCKS, 2>); break;
        case 3: launch(dsv4_hc_up_pre_q8_0<DSV4_HC_UP_PRE_HC, DSV4_HC_UP_PRE_K_BLOCKS, 3>); break;
        case 4: launch(dsv4_hc_up_pre_q8_0<DSV4_HC_UP_PRE_HC, DSV4_HC_UP_PRE_K_BLOCKS, 4>); break;
        default: GGML_ABORT("dsv4_hc_up_pre: %d tokens", ntok);
    }
}

// a transposed warp sum of rows values (4, 8 or 16): lane l with l % (WARP_SIZE/rows) == 0 gets the sum of row
//   l/(WARP_SIZE/rows)
template <int rows>
static __device__ __forceinline__ float dsv4_hc_down_warp_rows(float * v, const int lane) {
    static_assert(rows == 4 || rows == 8 || rows == 16, "4, 8 or 16 rows");
    if constexpr (rows == 16) {
        dsv4_hc_reduce_half<8, 16>(v, lane);
        dsv4_hc_reduce_half<4,  8>(v, lane);
        dsv4_hc_reduce_half<2,  4>(v, lane);
        dsv4_hc_reduce_half<1,  2>(v, lane);
    } else if constexpr (rows == 8) {
        dsv4_hc_reduce_half<4, 16>(v, lane);
        dsv4_hc_reduce_half<2,  8>(v, lane);
        dsv4_hc_reduce_half<1,  4>(v, lane);
    } else {
        dsv4_hc_reduce_half<2, 16>(v, lane);
        dsv4_hc_reduce_half<1,  8>(v, lane);
    }
    float sum = v[0];
#pragma unroll
    for (int off = 16/rows; off >= 1; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, off, WARP_SIZE);
    }
    return sum;
}

// qwen4exp, 1 to 4 tokens, the first of the two launches of the boundary between two blocks (dsv4_hc_boundary): the
//   identity-comb combine (DSV4_HC_POST gated, y_s = x * 2*sigmoid(raw_s/hc) + r_s), the grouped norm of the next mix
//   (RMS_NORM -> MUL of each stream) and its F16 down + inject projection split by stream. Block (row block, stream): it
//   loads the weights of its rows for its stream's columns first, forms that stream's combine and norm of each token (8
//   contiguous columns a thread) and writes the dot of its rows with them to part[(token*hc + stream)*pstride + row]; the
//   second launch sums the streams. The weights load once for all the tokens. The blocks of row block 0 store the combine
//   to y and the norm to xn, a scratch buffer: nothing but the two launches reads the norm. No block stores over an input
//   of another, so the blocks never wait for each other. The combine is bitwise that of the ops apart; the norm and the
//   matmul sum in another order (F32 accumulation), the same for each token as at one token.
template <int block_size, int rows, int ntok>
__launch_bounds__(block_size, ntok > 1 ? 1 : 2) // more than one token: one block an SM, fewer and wider blocks
static __global__ void dsv4_hc_post_norm_down_f16(
        const float * x, const float * residual, const float * raw, const float * gamma, const char * w, float * y,
        float * xn, float * part, const int nrows, const int pstride, const int64_t sr1, const int64_t sg1,
        const int64_t nbw1, const float ps_in, const float pb_in, const float ps_out, const float pb_out, const float eps,
        const int64_t sx1, const int64_t sr2, const int sraw1) {
    constexpr int ne     = (int) (sizeof(int4)/sizeof(half)); // columns of a thread: one int4 of each weight row
    constexpr int n_embd = block_size*ne;
    constexpr int nwarps = block_size/WARP_SIZE;
    constexpr int lpr    = WARP_SIZE/rows; // lanes per row after dsv4_hc_down_warp_rows
    constexpr int hc     = DSV4_HC;

    __shared__ float ss_s[ntok][nwarps];
    __shared__ float acc_s[ntok][nwarps][rows];

    ggml_cuda_pdl_lc();
    const int rb   = blockIdx.x;
    const int s    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int row0 = rb*rows;
    const int c0   = tid*ne;

    // the weights are not written by an earlier kernel: their loads go out before the dependency wait
    const char * wp = w + (int64_t) row0*nbw1 + ((int64_t) s*n_embd + c0)*(int64_t) sizeof(half);
    int4 wv[rows];
#pragma unroll
    for (int r = 0; r < rows; ++r) {
        wv[r] = row0 + r < nrows ? *(const int4 *) (wp + r*nbw1) : make_int4(0, 0, 0, 0);
    }
    float gv[ne];
    *(float4 *) &gv[0] = *(const float4 *) (gamma + s*sg1 + c0);
    *(float4 *) &gv[4] = *(const float4 *) (gamma + s*sg1 + c0 + 4);

    ggml_cuda_pdl_sync();
    float yv[ntok][ne];
#pragma unroll
    for (int t = 0; t < ntok; ++t) {
        const float p = dsv4_hc_post_weight<true>(raw[t*sraw1 + s], ps_in, pb_in, ps_out, pb_out);
        float xv[ne];
        *(float4 *) &xv[0]    = *(const float4 *) (x + t*sx1 + c0);
        *(float4 *) &xv[4]    = *(const float4 *) (x + t*sx1 + c0 + 4);
        *(float4 *) &yv[t][0] = *(const float4 *) (residual + s*sr1 + t*sr2 + c0);
        *(float4 *) &yv[t][4] = *(const float4 *) (residual + s*sr1 + t*sr2 + c0 + 4);
        float ss = 0.0f;
#pragma unroll
        for (int e = 0; e < ne; ++e) {
            yv[t][e] = dsv4_hc_post_identity(xv[e], p, yv[t][e]);
            ss += yv[t][e]*yv[t][e];
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) {
            ss_s[t][warp] = ss;
        }
    }
    __syncthreads();

#pragma unroll
    for (int t = 0; t < ntok; ++t) {
        float sum_sq = 0.0f;
#pragma unroll
        for (int i = 0; i < nwarps; ++i) {
            sum_sq += ss_s[t][i];
        }
        const float scale = rsqrtf(sum_sq/n_embd + eps);
        float nv[ne];
#pragma unroll
        for (int e = 0; e < ne; ++e) {
            nv[e] = scale*yv[t][e]*gv[e];
        }
        if (rb == 0) {
            float * yr = y  + ((int64_t) t*hc + s)*n_embd + c0;
            float * nr = xn + ((int64_t) t*hc + s)*n_embd + c0;
            *(float4 *) (yr + 0) = *(const float4 *) &yv[t][0];
            *(float4 *) (yr + 4) = *(const float4 *) &yv[t][4];
            *(float4 *) (nr + 0) = *(const float4 *) &nv[0];
            *(float4 *) (nr + 4) = *(const float4 *) &nv[4];
        }

        float acc[rows];
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            const half2 * wh = (const half2 *) &wv[r];
            float a = 0.0f;
#pragma unroll
            for (int k = 0; k < ne/2; ++k) {
                const float2 wf = __half22float2(wh[k]);
                a = fmaf(wf.x, nv[2*k + 0], a);
                a = fmaf(wf.y, nv[2*k + 1], a);
            }
            acc[r] = a;
        }
        const float v = dsv4_hc_down_warp_rows<rows>(acc, lane);
        if (lane % lpr == 0) {
            acc_s[t][warp][lane/lpr] = v;
        }
    }
    __syncthreads();
    if (tid < rows && row0 + tid < nrows) {
#pragma unroll
        for (int t = 0; t < ntok; ++t) {
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < nwarps; ++i) {
                sum += acc_s[t][i][tid];
            }
            part[(t*hc + s)*pstride + row0 + tid] = sum;
        }
    }
}

// rows of the down + inject projection per block of the first launch (in-model, 2048 x 4 columns: 9.70 us at 4, 9.21 us at
//   8, 9.36 us at 16)
static constexpr int DSV4_HC_BOUNDARY_ROWS = 8;

bool ggml_cuda_should_fuse_dsv4_hc_boundary(const ggml_tensor * post, const ggml_tensor * rms_norm, const ggml_tensor * mul,
        const ggml_tensor * mm, const ggml_tensor * raw, const ggml_tensor * lo_cont, const ggml_tensor * scale_lo,
        const ggml_tensor * silu, const ggml_tensor * mm_up, const ggml_tensor * pre) {
    // GGML_CUDA_HC_BOUNDARY=0 keeps three launches, =1 fuses only one token
    static const int mode = [] { const char * e = getenv("GGML_CUDA_HC_BOUNDARY"); return e != nullptr ? atoi(e) : 2; }();
    if (mode == 0 || mm->op != GGML_OP_MUL_MAT || post->op != GGML_OP_DSV4_HC_POST || rms_norm->op != GGML_OP_RMS_NORM ||
            mul->op != GGML_OP_MUL || rms_norm->src[0] != post || post->src[3] != nullptr ||
            !ggml_cuda_should_fuse_dsv4_hc_up_pre(scale_lo, silu, mm_up, pre)) {
        return false;
    }
    const ggml_tensor * x    = post->src[0];
    const ggml_tensor * r    = post->src[1];
    const ggml_tensor * g    = mul->src[0] == rms_norm ? mul->src[1] : (mul->src[1] == rms_norm ? mul->src[0] : nullptr);
    const ggml_tensor * w    = mm->src[0];
    const ggml_tensor * b    = mm->src[1];
    const ggml_tensor * lo   = scale_lo->src[0];
    const ggml_tensor * w_up = mm_up->src[0];
    const ggml_tensor * xp   = pre->src[0];
    if (g == nullptr || g == rms_norm) {
        return false;
    }
    const int64_t n_embd = post->ne[0];
    const int64_t hc     = post->ne[1];
    const int64_t ntok   = post->ne[2];
    const auto al16 = [](const ggml_tensor * t) { return (uintptr_t) t->data % 16 == 0; };
    for (const ggml_tensor * t : { x, r, raw, g, post, rms_norm, mul, b, mm }) {
        if (t->type != GGML_TYPE_F32) {
            return false;
        }
    }
    // 1 to 4 tokens; n_embd = 8 columns per thread of a block of 128, 256 or 512 (see the launch)
    if (!(hc == DSV4_HC && hc == DSV4_HC_UP_PRE_HC && ntok >= 1 && ntok <= DSV4_HC_UP_PRE_HC && (ntok == 1 || mode != 1) &&
            post->ne[3] == 1 && (n_embd == 1024 || n_embd == 2048 || n_embd == 4096))) {
        return false;
    }
    if (!(x->nb[0] == sizeof(float) && x->ne[0] == n_embd && x->ne[1] == ntok && al16(x) && (ntok == 1 || x->nb[1] % 16 == 0) &&
            r->nb[0] == sizeof(float) && r->nb[1] % 16 == 0 && (ntok == 1 || r->nb[2] % 16 == 0) && al16(r) &&
            ggml_nelements(raw) == hc*ntok && (ntok == 1 ? ggml_is_contiguous(raw) :
                raw->nb[0] == sizeof(float) && raw->ne[0] == hc && raw->ne[1] == ntok && raw->nb[1] % sizeof(float) == 0))) {
        return false;
    }
    if (!(ggml_is_contiguous(g) && al16(g) && g->ne[0] == n_embd && (ggml_nelements(g) == n_embd || ggml_nelements(g) == n_embd*hc))) {
        return false;
    }
    if (!(ggml_is_contiguous(post) && al16(post) && ggml_is_contiguous(mul) && ggml_are_same_shape(mul, post))) {
        return false;
    }
    // the F16 down + inject projection of the whole norm output of each token
    if (!(w->type == GGML_TYPE_F16 && ggml_is_contiguous(w) && al16(w) && w->nb[1] % 16 == 0 && w->ne[0] == n_embd*hc &&
            w->ne[2] == 1 && w->ne[3] == 1 && (b == mul || b->view_src == mul) && b->view_offs == 0 &&
            ggml_is_contiguous(b) && b->ne[0] == n_embd*hc && b->ne[1] == ntok && ggml_nrows(b) == ntok &&
            ggml_is_contiguous(mm) && mm->ne[0] == w->ne[1] && mm->ne[1] == ntok && ggml_nrows(mm) == ntok)) {
        return false;
    }
    // the second launch: its F16 or BF16 up projection of the first rows of the down + inject output of each token (more
    //   than one token: through the CONT of their strided view, which nothing else reads), gating the norm output (read
    //   whole, as n_embd x hc x ntok)
    const ggml_tensor * lo_view = lo;
    if (lo_cont != nullptr) {
        if (!(lo == lo_cont && lo_cont->op == GGML_OP_CONT && lo_cont->type == GGML_TYPE_F32 &&
                lo_cont->src[0] != nullptr && ggml_are_same_shape(lo_cont, lo_cont->src[0]))) {
            return false;
        }
        lo_view = lo_cont->src[0];
    }
    if (!((w_up->type == GGML_TYPE_F16 || w_up->type == GGML_TYPE_BF16) && mm_up->ne[1] == ntok &&
            lo_view->view_src == mm && lo_view->view_offs == 0 && lo_view->ne[0] <= mm->ne[0] && lo_view->ne[1] == ntok &&
            lo_view->nb[0] == mm->nb[0] && (ntok == 1 || lo_view->nb[1] == mm->nb[1]) &&
            (xp == mul || xp->view_src == mul) && xp->view_offs == 0 && ggml_is_contiguous(xp) &&
            xp->ne[0] == n_embd && xp->ne[1] == hc && xp->ne[2] == ntok)) {
        return false;
    }
    // the first launch stores y while other blocks read x, the residual and raw; the second stores the down + inject
    //   output and the gated mix after it
    for (const ggml_tensor * in : { x, r, raw, g, w }) {
        if (ggml_cuda_tensors_overlap(post, in)) {
            return false;
        }
    }
    return !ggml_cuda_tensors_overlap(post, mm) && !ggml_cuda_tensors_overlap(post, pre) &&
        !ggml_cuda_tensors_overlap(mm, pre) && !ggml_cuda_tensors_overlap(mm, w_up) && !ggml_cuda_tensors_overlap(pre, w_up);
}

void ggml_cuda_op_dsv4_hc_boundary(ggml_backend_cuda_context & ctx, ggml_tensor * post, const ggml_tensor * scale_in,
        const ggml_tensor * scale_out, const ggml_tensor * rms_norm, const ggml_tensor * mul, ggml_tensor * mm,
        const ggml_tensor * scale_lo, const ggml_tensor * mm_up, ggml_tensor * pre) {
    const ggml_tensor * x    = post->src[0];
    const ggml_tensor * r    = post->src[1];
    const ggml_tensor * raw  = scale_in->src[0];
    const ggml_tensor * g    = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    const ggml_tensor * w    = mm->src[0];
    const ggml_tensor * w_up = mm_up->src[0];

    float eps;
    float ps_in, pb_in, ps_out, pb_out, lo_scale, lo_bias;
    memcpy(&eps,      rms_norm->op_params, sizeof(float));
    memcpy(&ps_in,    (const float *) scale_in->op_params  + 0, sizeof(float));
    memcpy(&pb_in,    (const float *) scale_in->op_params  + 1, sizeof(float));
    memcpy(&ps_out,   (const float *) scale_out->op_params + 0, sizeof(float));
    memcpy(&pb_out,   (const float *) scale_out->op_params + 1, sizeof(float));
    memcpy(&lo_scale, (const float *) scale_lo->op_params  + 0, sizeof(float));
    memcpy(&lo_bias,  (const float *) scale_lo->op_params  + 1, sizeof(float));

    constexpr int hc = DSV4_HC;
    const int     n_embd  = (int) post->ne[0];
    const int     ntok    = (int) post->ne[2];
    const int     nrows   = (int) w->ne[1];
    // more than one token: twice the rows a block, so that half as many blocks form the combine and norm of the tokens
    const int     rows    = ntok > 1 && n_embd <= 2048 ? 2*DSV4_HC_BOUNDARY_ROWS : DSV4_HC_BOUNDARY_ROWS;
    const int     nrb     = (nrows + rows - 1)/rows;
    const int     pstride = nrb*rows; // a multiple of 4: the norm after the partials stays 16-byte aligned
    const int64_t sg1     = ggml_nelements(g) == n_embd ? 0 : n_embd;

    // the partial sums of the streams of each token, then the norm output
    ggml_cuda_pool_alloc<float> buf(ctx.pool(), (size_t) ntok*hc*pstride + (size_t) ntok*hc*n_embd);
    float * part = buf.get();
    float * xn   = buf.get() + (size_t) ntok*hc*pstride;

    {
        const dim3 grid_dims(nrb, hc, 1);
        const dim3 block_dims(n_embd/8, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());
        const auto launch = [&](auto kernel) {
            ggml_cuda_kernel_launch(kernel, launch_params,
                    (const float *) x->data, (const float *) r->data, (const float *) raw->data, (const float *) g->data,
                    (const char *) w->data, (float *) post->data, xn, part, nrows, pstride, (int64_t) (r->nb[1]/sizeof(float)),
                    sg1, (int64_t) w->nb[1], ps_in, pb_in, ps_out, pb_out, eps, (int64_t) (x->nb[1]/sizeof(float)),
                    (int64_t) (r->nb[2]/sizeof(float)), (int) (raw->nb[1]/sizeof(float)));
        };
        const auto launch_ntok = [&](auto bs) {
            constexpr int block_size = decltype(bs)::value;
            constexpr int r1 = DSV4_HC_BOUNDARY_ROWS;
            constexpr int rn = block_size <= 256 ? 2*DSV4_HC_BOUNDARY_ROWS : DSV4_HC_BOUNDARY_ROWS;
            switch (ntok) {
                case 1: launch(dsv4_hc_post_norm_down_f16<block_size, r1, 1>); break;
                case 2: launch(dsv4_hc_post_norm_down_f16<block_size, rn, 2>); break;
                case 3: launch(dsv4_hc_post_norm_down_f16<block_size, rn, 3>); break;
                case 4: launch(dsv4_hc_post_norm_down_f16<block_size, rn, 4>); break;
                default: GGML_ABORT("dsv4_hc_boundary: %d tokens", ntok);
            }
        };
        switch (n_embd) {
            case 1024: launch_ntok(std::integral_constant<int, 128>()); break;
            case 2048: launch_ntok(std::integral_constant<int, 256>()); break;
            case 4096: launch_ntok(std::integral_constant<int, 512>()); break;
            default: GGML_ABORT("dsv4_hc_boundary: n_embd %d", n_embd);
        }
    }

    // the second launch: the F16 or BF16 up_pre of the tokens (ggml_cuda_op_dsv4_hc_up_pre) on the partial sums
    int64_t      ne_padded = 0;
    block_q8_1 * q8        = (block_q8_1 *) ctx.q8_1_emit_alloc(pre, ne_padded, ntok);
    const dim3 grid_dims(std::max<int64_t>(n_embd, ne_padded)/WARP_SIZE, 1, 1);
    const dim3 block_dims(WARP_SIZE, DSV4_HC_UP_PRE_HC*WARP_SIZE/16, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());
    const auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, launch_params,
                (const float *) part, (const char *) w_up->data, (const float *) xn, (float *) pre->data, q8,
                lo_scale, lo_bias, n_embd, (int64_t) n_embd, ggml_get_op_params_f32(pre, 0), pstride, n_embd*hc,
                (int) (pre->nb[1] / sizeof(float)), (int) (ne_padded / QK8_1), (int64_t) w_up->nb[1], (float *) mm->data, nrows);
    };
    const auto launch_ntok = [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        constexpr int k = DSV4_HC_UP_PRE_K_F16;
        switch (ntok) {
            case 1: launch(dsv4_hc_up_pre_f16<T, hc, k, 1, hc>); break;
            case 2: launch(dsv4_hc_up_pre_f16<T, hc, k, 2, hc>); break;
            case 3: launch(dsv4_hc_up_pre_f16<T, hc, k, 3, hc>); break;
            case 4: launch(dsv4_hc_up_pre_f16<T, hc, k, 4, hc>); break;
            default: GGML_ABORT("dsv4_hc_boundary: %d tokens", ntok);
        }
    };
    if (w_up->type == GGML_TYPE_F16) {
        launch_ntok((half *) nullptr);
    } else {
        launch_ntok((nv_bfloat16 *) nullptr);
    }
}
