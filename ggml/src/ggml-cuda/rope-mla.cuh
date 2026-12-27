#pragma once

// The angles of the rope kernels (rope.cu), and the rows of MLA rotated in the launches of other ops with them

#include "common-context.cuh"

struct rope_corr_dims {
    float v[2];
};

struct mrope_sections {
    int v[4];
};

static __device__ float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
template<bool forward>
static __device__ void rope_yarn(
        const float theta_extrap, const float freq_scale, const rope_corr_dims corr_dims, const int64_t i0, const float ext_factor,
        float mscale, float & cos_theta, float & sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_theta = cosf(theta) * mscale;
    sin_theta = sinf(theta) * mscale;
    if (!forward) {
        sin_theta *= -1.0f;
    }
}

// the angle of rotated channel pair iw/2 of token i2, from the position of the section the pair belongs to
static __device__ __forceinline__ float rope_multi_theta_base(
        const int32_t * pos, const int i2, const int ne02, const int iw, const float theta_scale,
        const mrope_sections sections, const bool is_imrope) {
    const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w = sections.v[1] + sections.v[0];
    const int sector = (iw / 2) % sect_dims;

    float theta_base = 0.0;
    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections.v[1]) {         // h
            theta_base = pos[i2 + ne02 * 1] * powf(theta_scale, iw / 2.0f);
        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {  // w
            theta_base = pos[i2 + ne02 * 2] * powf(theta_scale, iw / 2.0f);
        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {  // t
            theta_base = pos[i2] * powf(theta_scale, iw / 2.0f);
        } else {
            theta_base = pos[i2 + ne02 * 3] * powf(theta_scale, iw / 2.0f);
        }
    } else {
        if (sector < sections.v[0]) {
            theta_base = pos[i2] * powf(theta_scale, iw / 2.0f);
        } else if (sector >= sections.v[0] && sector < sec_w) {
            theta_base = pos[i2 + ne02 * 1] * powf(theta_scale, iw / 2.0f);
        } else if (sector >= sec_w && sector < sec_w + sections.v[2]) {
            theta_base = pos[i2 + ne02 * 2] * powf(theta_scale, iw / 2.0f);
        } else if (sector >= sec_w + sections.v[2]) {
            theta_base = pos[i2 + ne02 * 3] * powf(theta_scale, iw / 2.0f);
        }
    }
    return theta_base;
}

// the rope parameters of a ROPE node of whole rows, as the rope kernels take them, for the launches that rotate the rows of
//   MLA (deepseek2-style latent attention, build_attn with v_mla) and of the pooled indexer keys
struct mla_rope_params {
    const int32_t * pos;
    const float *   freq_factors;
    float           freq_scale, ext_factor, attn_factor, theta_scale;
    rope_corr_dims  corr_dims;
    bool            is_neox;     // the pairs of the result are two halves
    bool            pairs_src;   // those of the source are interleaved all the same
    int             n_dims;
    // multi-section only
    bool            is_mrope, is_imrope;
    int             n_tokens;
    mrope_sections  sections;
};

static mla_rope_params mla_rope_params_of(const ggml_tensor * rope) {
    mla_rope_params p = {};
    const int   n_dims     = ((const int32_t *) rope->op_params)[1];
    const int   mode       = ((const int32_t *) rope->op_params)[2];
    const int   n_ctx_orig = ((const int32_t *) rope->op_params)[4];
    float freq_base = 0.0f, beta_fast = 0.0f, beta_slow = 0.0f;
    memcpy(&freq_base,     (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&p.freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&p.ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&p.attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,     (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,     (const int32_t *) rope->op_params + 10, sizeof(float));
    memcpy(&p.sections.v,  (const int32_t *) rope->op_params + 11, sizeof(int)*4);
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(rope), p.corr_dims.v);
    p.pos          = (const int32_t *) rope->src[1]->data;
    p.freq_factors = rope->src[2] != nullptr ? (const float *) rope->src[2]->data : nullptr;
    p.theta_scale  = powf(freq_base, -2.0f/n_dims);
    p.is_mrope     = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    p.is_imrope    = mode == GGML_ROPE_TYPE_IMROPE;
    p.is_neox      = (mode & GGML_ROPE_TYPE_NEOX) != 0 || p.is_mrope;
    p.n_dims       = n_dims;
    p.n_tokens     = (int) rope->ne[2];
    return p;
}

// the angle of the pair i0/2 of token t, as rope_norm, rope_neox and rope_multi compute it
template <bool mrope>
static __device__ __forceinline__ void mla_rope_angle(const int i0, const int t, const mla_rope_params & r, float & cos_theta, float & sin_theta) {
    float theta_base;
    if constexpr (mrope) {
        theta_base = rope_multi_theta_base(r.pos, t, r.n_tokens, i0, r.theta_scale, r.sections, r.is_imrope);
    } else {
        theta_base = r.pos[t]*powf(r.theta_scale, i0/2.0f);
    }
    const float freq_factor = r.freq_factors != nullptr ? r.freq_factors[i0/2] : 1.0f;
    rope_yarn<true>(theta_base/freq_factor, r.freq_scale, r.corr_dims, i0, r.ext_factor, r.attn_factor, cos_theta, sin_theta);
}

// the columns of the pair i0/2 in the result, (i0, i0 + 1) of a plain rope, (i0/2, i0/2 + n_dims/2) of neox and the
//   multi-section ones, and in the source
static __device__ __forceinline__ void mla_rope_columns(const int i0, const mla_rope_params & r, int & ix0, int & ix1, int & is0, int & is1) {
    ix0 = r.is_neox ? i0/2 : i0;
    ix1 = r.is_neox ? i0/2 + r.n_dims/2 : i0 + 1;
    is0 = r.pairs_src ? i0     : ix0;
    is1 = r.pairs_src ? i0 + 1 : ix1;
}

static __device__ __forceinline__ void mla_rope_rotate(const float x0, const float x1, const float cos_theta, const float sin_theta, float & y0, float & y1) {
    y0 = __fmaf_rn(cos_theta, x0, -__fmul_rn(sin_theta, x1));
    y1 = __fmaf_rn(sin_theta, x0,  __fmul_rn(cos_theta, x1));
}

// that pair of row x, rotated
template <bool mrope>
static __device__ __forceinline__ void mla_rope_pair(
        const float * x, const int i0, const int t, const mla_rope_params & r, int & ix0, int & ix1, float & y0, float & y1) {
    int is0, is1;
    mla_rope_columns(i0, r, ix0, ix1, is0, is1);
    float cos_theta, sin_theta;
    mla_rope_angle<mrope>(i0, t, r, cos_theta, sin_theta);
    mla_rope_rotate(x[is0], x[is1], cos_theta, sin_theta, y0, y1);
}
