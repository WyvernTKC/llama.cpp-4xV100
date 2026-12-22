#pragma once

#include "common-context.cuh"

// The inputs of a gated delta net that updates its state r times per token (NemoChonk), all made from the output of one
//   convolution and two products. Strides in elements. Per token t, step s and head c:
//   q[t][s][c] = l2 norm of a row of d values in the last step, else 0
//   k[t][s][c] = l2 norm of a row of d values
//   v[t][s][c] = d_v values, then zeros up to d
//   g[t][s][c] = softplus(alpha + dt) * a in the first step, else 0
//   beta[t][s][c] = sigmoid(b)
struct ggml_cuda_gdn_inputs_args {
    const float * q;
    const float * k;
    const float * v;
    const float * alpha;
    const float * dt;
    const float * a;
    const float * b;
    float * q_out;
    float * k_out;
    float * v_out;
    float * g_out;
    float * beta_out;
    int64_t x_token;     // between the tokens of q, k and v
    int64_t k_step;
    int64_t v_step;
    int64_t alpha_token;
    int64_t b_step;
    int64_t b_token;
    float q_eps;
    float q_scale;
    float k_eps;
    float k_scale;
    float g_min;
    float g_max;
    bool  g_clamp;
    int   d;
    int   d_v;
    int   n_head;
    int   n_step;
};

void ggml_cuda_op_gdn_inputs(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_inputs_args & args, int64_t n_tokens);

// dst = rms_norm(x * silu(z)) * w over the rows of n values of a head: x has its heads x_head and its tokens x_token
//   elements apart, z, w and dst are n*n_head values per token. q8_dst, if not null, gets the q8_1 copy of dst, its rows
//   filled with zeros up to q8_row values
struct ggml_cuda_gdn_output_args {
    const float * x;
    const float * z;
    const float * w;
    float *       dst;
    block_q8_1 *  q8_dst;
    int64_t x_head;
    int64_t x_token;
    int64_t q8_row;
    float   eps;
    int     n;
    int     n_head;
};

void ggml_cuda_op_gdn_output(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_output_args & args, int64_t n_tokens);
