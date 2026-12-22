#include "gated_delta_net_io.cuh"
#include "common-reduce.cuh"
#include "unary.cuh"

// Each value is computed as by the kernels of the ops it replaces (rms_norm_f32 with a scale, pad_f32, add_softplus_mul_f32,
//   the sigmoid), so the outputs are the same bits. A block of d threads makes one head of one step of one token.
static __global__ void __launch_bounds__(256) gdn_inputs_f32(const ggml_cuda_gdn_inputs_args a, const int ncols) {
    const int     tid  = threadIdx.x;
    const int     step = blockIdx.x / a.n_head;
    const int     head = blockIdx.x % a.n_head;
    const int64_t t    = blockIdx.y;
    const bool    last = step == a.n_step - 1;

    const float qx = last ? a.q[t*a.x_token + head*a.d + tid] : 0.0f;
    const float kx = a.k[t*a.x_token + step*a.k_step + head*a.d + tid];
    const float vx = tid < a.d_v ? a.v[t*a.x_token + step*a.v_step + head*a.d_v + tid] : 0.0f;

    __shared__ float2 s_sum[32];
    const float2 sum = block_reduce<block_reduce_method::SUM>(make_float2(qx*qx, kx*kx), s_sum);

    const int64_t row     = (t*a.n_step + step)*a.n_head + head;
    const float   q_mean  = sum.x / ncols;
    const float   k_mean  = sum.y / ncols;
    const float   q_scale = rsqrtf(q_mean + a.q_eps);
    const float   k_scale = rsqrtf(k_mean + a.k_eps);
    a.q_out[row*a.d + tid] = last ? a.q_scale * (q_scale * qx) : 0.0f;
    a.k_out[row*a.d + tid] = a.k_scale * (k_scale * kx);
    a.v_out[row*a.d + tid] = vx;

    if (tid == 0) {
        a.beta_out[row] = ggml_cuda_op_sigmoid_single(a.b[t*a.b_token + step*a.b_step + head]);
        float g = 0.0f;
        if (step == 0) {
            g = ggml_cuda_op_softplus_single(a.alpha[t*a.alpha_token + head] + a.dt[head]) * a.a[head];
            if (a.g_clamp) {
                g = fminf(fmaxf(g, a.g_min), a.g_max);
            }
        }
        a.g_out[row] = g;
    }
}

void ggml_cuda_op_gdn_inputs(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_inputs_args & args, int64_t n_tokens) {
    GGML_ASSERT(args.d % WARP_SIZE == 0 && args.d <= 256 && n_tokens <= UINT16_MAX);
    const dim3 grid(args.n_head*args.n_step, (uint32_t) n_tokens, 1);
    gdn_inputs_f32<<<grid, args.d, 0, ctx.stream()>>>(args, args.d);
    CUDA_CHECK(cudaGetLastError());
}

// as unary_gated_op_kernel, rms_norm_f32, the MUL and quantize_q8_1 apart. A block of n threads per head
static __global__ void __launch_bounds__(256) gdn_output_f32(const ggml_cuda_gdn_output_args a, const int ncols) {
    const int     tid  = threadIdx.x;
    const int     head = blockIdx.x;
    const int64_t t    = blockIdx.y;
    const int64_t i    = (t*a.n_head + head)*a.n + tid;

    const float z = ggml_cuda_op_silu_single(a.z[i]);
    const float x = a.x[t*a.x_token + head*a.x_head + tid] * z;
    const float w = a.w[head*a.n + tid];

    __shared__ float s_sum[32];
    const float sum   = block_reduce<block_reduce_method::SUM>(x*x, s_sum);
    const float mean  = sum / ncols;
    const float scale = rsqrtf(mean + a.eps);
    const float v     = (scale * x) * w;
    a.dst[i] = v;
    if (a.q8_dst != nullptr) {
        block_q8_1 * q8 = a.q8_dst + t*(a.q8_row/QK8_1);
        const int    c  = head*a.n + tid;
        quantize_q8_1_lane(v, q8 + c/QK8_1, c % QK8_1);
        if (head == a.n_head - 1) {
            for (int p = c + a.n; p < a.q8_row; p += a.n) {
                quantize_q8_1_lane(0.0f, q8 + p/QK8_1, p % QK8_1);
            }
        }
    }
}

void ggml_cuda_op_gdn_output(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_output_args & args, int64_t n_tokens) {
    GGML_ASSERT(args.n % WARP_SIZE == 0 && args.n <= 256 && n_tokens <= UINT16_MAX);
    const dim3 grid(args.n_head, (uint32_t) n_tokens, 1);
    gdn_output_f32<<<grid, args.n, 0, ctx.stream()>>>(args, args.n);
    CUDA_CHECK(cudaGetLastError());
}
