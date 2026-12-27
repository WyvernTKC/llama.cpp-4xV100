#pragma once

#include "common-context.cuh"
#include "dsv4-hc.cuh"

// the DSV4_HC_POST of one token in a launch that goes on with its streams (rms_norm_mul_mat_f32, hc_post_pre_sums_f32)
struct rms_norm_mm_hc_post {
    const float * x;        // [n_embd]      the output of the block
    const float * residual; // [n_embd, hc]  the streams before it
    const float * post;     // [hc]
    const float * comb;     // [hc, hc]
    float       * dst;      // [n_embd, hc]
    int64_t sx0, sr0, sr1, sp0, sc0, sc1, sd0, sd1;
    int     n_embd;
    int     hc;

    // fold (hc == DSV4_HC): post and comb from the mixes instead
    bool          fold;
    const float * f_x;      // the slice of the mixes the post weights come from [hc]
    const float * f_m;      // its MUL weight, f_ne_m values
    const float * f_a;      // its ADD weight, f_ne_a values
    int           f_ne_m;
    int           f_ne_a;
    float         f_ps;     // the SCALE
    float         f_pb;
    const float * f_mixes;  // the mixes of the DSV4_HC_COMB, at stride f_sm0
    int64_t       f_sm0;
    const float * f_cscale; // its scale, the comb's at 2*f_ss0
    int64_t       f_ss0;
    const float * f_cbase;  // its base, at stride f_sb0
    int64_t       f_sb0;
    float         f_eps;
    int           f_iter;

    // no comb (each stream keeps its own residual): fold is only the post weights, with a second SCALE after the first
    float         f_ps2;
    float         f_pb2;
    // and x is the RMS_NORM -> MUL by xw of the row x points at, or as it is (nullptr)
    const float * xw;
    float         x_eps;

    // that row is not read but polled from the LL lines of an all-reduce fold, and written to ar_t unless nullptr
    ggml_cuda_ar_fold_args ar;
    float *                ar_t;
};

// DSV4_HC_PRE (its weights MUL -> ADD -> SIGMOID -> SCALE of a slice of the mixes) -> RMS_NORM -> MUL of one token
struct rms_norm_mm_hc_pre {
    const float * m;         // the MUL weight of the mixes, ne_m values
    const float * a;         // the ADD weight, ne_a values
    int           ne_m;
    int           ne_a;
    int           off;       // the mixes row of the first stream weight
    float         ws;        // the SCALE
    float         wb;
    float         scale;     // of the DSV4_HC_PRE
    float       * pre;       // its dst, or nullptr when only the norm reads it
    float         eps;       // of the RMS_NORM
    const float * nw;        // the MUL weight [n_embd]
    float       * dst;       // the MUL dst [n_embd]
    block_q8_1  * q8;        // its q8_1 copy, or nullptr
    int           ne_padded; // the q8_1 row length
    int           nc;        // columns per thread of rms_norm_mul_q8_f32<1024>, the template's pre_nc
};

// an engram (ggml_cuda_engram_args): kv [n, hc + 1] and its bias, the streams x and dst [n, hc], a value of valid per column of the lookup
struct engram_params {
    const float * kv;
    const float * kv_b;
    const float * x;
    const float * gate_w;
    const float * gamma;
    const float * hc_scale;
    const float * valid;
    float *       dst;
    int   n_valid;
    float eps_x;
    float eps_key;
    float eps_value;
    float dot_scale;
    float dot_bias;
    float clamp_min;
    float clamp_max;
    float sign_scale;
    float sign_bias;
};

// its gate from the dot product of the normed stream and key
static __device__ __forceinline__ float engram_gate(const engram_params & a, float dot) {
    dot = a.dot_scale*dot + a.dot_bias;
    const float mag  = sqrtf(fminf(fmaxf(fabsf(dot), a.clamp_min), a.clamp_max));
    const float sign = a.sign_scale*(-dot > 0.0f ? 1.0f : 0.0f) + a.sign_bias;
    return ggml_cuda_op_sigmoid_single(__fmul_rn(mag, sign));
}

// hc_post_pre_sums_f32 for the launch if it can take it, false if not. mixes: the dst of the matvec with w, eps: of the norm
//   before it. engram: of the streams of the combine before that norm, or nullptr; dry: only the answer.
bool ggml_cuda_hc_post_pre_sums(ggml_backend_cuda_context & ctx, const ggml_tensor * w, float * mixes, float eps,
    const rms_norm_mm_hc_post & hp, const rms_norm_mm_hc_pre & hq, bool ar, const engram_params * engram = nullptr, bool dry = false);
