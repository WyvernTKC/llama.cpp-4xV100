#include "models.h"

#include <cmath>

// ACE-Music V1 Flash: the DiT (three towers of Qwen3.5 layers) and the spectral audio decoder
// reference: src/cpp/src/dit.h and audio-decoder.h of ACE-Music-V1-Flash, which follow acemusic/backend/pytorch

// gated full attention: q_w yields D query values then D gate values per head, x [hidden, S] -> [hidden, S]
// query receives the normed and rotated queries [D * heads, S] for the refiner
ggml_tensor * mtmd_graph_ace_music_gen::build_attn_layer(const mtmd_ace_music::layer & l, ggml_tensor * x, ggml_tensor * pos,
                                                         ggml_tensor * mask, ggml_tensor ** query) {
    const int64_t S      = x->ne[1];
    const int64_t D      = d_head;
    const int64_t n_head = l.q_w->ne[1] / (2 * D);
    const int64_t n_kv   = l.k_w->ne[1] / D;

    ggml_tensor * both = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, l.q_w, x), 2 * D, n_head, S);
    ggml_tensor * q    = ggml_cont(ctx0, ggml_view_3d(ctx0, both, D, n_head, S, both->nb[1], both->nb[2], 0));
    ggml_tensor * gate = ggml_cont(ctx0, ggml_view_3d(ctx0, both, D, n_head, S, both->nb[1], both->nb[2], D * both->nb[0]));
    ggml_tensor * k    = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, l.k_w, x), D, n_kv, S);
    ggml_tensor * v    = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, l.v_w, x), D, n_kv, S);
    q = ggml_mul(ctx0, ggml_rms_norm(ctx0, q, norm_eps), l.q_norm);
    k = ggml_mul(ctx0, ggml_rms_norm(ctx0, k, norm_eps), l.k_norm);

    q = ggml_rope_ext(ctx0, q, pos, nullptr, n_rot, GGML_ROPE_TYPE_NEOX, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k = ggml_rope_ext(ctx0, k, pos, nullptr, n_rot, GGML_ROPE_TYPE_NEOX, 0, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    if (query) {
        *query = q;
    }

    q = ggml_permute(ctx0, q, 0, 2, 1, 3); // [D, S, heads]
    k = ggml_cast(ctx0, ggml_permute(ctx0, k, 0, 2, 1, 3), GGML_TYPE_F16);
    v = ggml_cast(ctx0, ggml_permute(ctx0, v, 0, 2, 1, 3), GGML_TYPE_F16);
    ggml_tensor * attn = ggml_flash_attn_ext(ctx0, q, k, v, mask, 1.0f / sqrtf((float) D), 0.0f, 0.0f);
    ggml_prec_set_acc(attn, GGML_PREC_F32);
    attn = ggml_reshape_2d(ctx0, attn, D * n_head, S);
    attn = ggml_mul(ctx0, attn, ggml_sigmoid(ctx0, ggml_reshape_2d(ctx0, gate, D * n_head, S)));
    return ggml_mul_mat(ctx0, l.o_w, attn);
}

// gated delta net, causal in the order of x: [hidden, S] -> [hidden, S]
// query receives the post-SiLU queries [D * heads, S] (before the L2 norm) for the refiner
ggml_tensor * mtmd_graph_ace_music_gen::build_gdn_layer(const mtmd_ace_music::layer & l, ggml_tensor * x, ggml_tensor * s0,
                                                        ggml_tensor ** query) {
    const int64_t S   = x->ne[1];
    const int64_t D   = d_delta;
    const int64_t H   = l.ssm_dt->ne[0];
    const int64_t key = D * H;

    // causal depthwise conv over the sequence: the sum over the taps of the shifted rows times the tap's weights
    ggml_tensor * qkv      = ggml_mul_mat(ctx0, l.ssm_qkv, x); // [2 * key + value, S]
    const int64_t channels = qkv->ne[0];
    ggml_tensor * padded   = ggml_pad_ext(ctx0, qkv, 0, 0, n_taps - 1, 0, 0, 0, 0, 0);
    ggml_tensor * mixed    = nullptr;
    for (int tap = 0; tap < n_taps; tap++) {
        ggml_tensor * shifted = ggml_view_2d(ctx0, padded, channels, S, padded->nb[1], tap * padded->nb[1]);
        ggml_tensor * w       = ggml_view_1d(ctx0, l.ssm_conv, channels, tap * l.ssm_conv->nb[1]);
        shifted = ggml_mul(ctx0, shifted, w);
        mixed   = mixed ? ggml_add(ctx0, mixed, shifted) : shifted;
    }
    mixed = ggml_silu(ctx0, mixed);

    const size_t es  = ggml_element_size(mixed);
    const size_t row = mixed->nb[1];
    ggml_tensor * q = ggml_view_4d(ctx0, mixed, D, H, S, 1, D * es, row, row * S, 0);
    ggml_tensor * k = ggml_view_4d(ctx0, mixed, D, H, S, 1, D * es, row, row * S, key * es);
    ggml_tensor * v = ggml_view_4d(ctx0, mixed, D, H, S, 1, D * es, row, row * S, 2 * key * es);
    if (query) {
        *query = ggml_view_2d(ctx0, mixed, key, S, row, 0);
    }

    // unit length per head: x / sqrt(sum(x^2) + eps), the op divides the query by sqrt(D) itself
    q = ggml_scale(ctx0, ggml_rms_norm(ctx0, q, norm_eps / D), 1.0f / sqrtf((float) D));
    k = ggml_scale(ctx0, ggml_rms_norm(ctx0, k, norm_eps / D), 1.0f / sqrtf((float) D));

    ggml_tensor * g    = ggml_softplus(ctx0, ggml_add(ctx0, ggml_mul_mat(ctx0, l.ssm_a, x), l.ssm_dt));
    g                  = ggml_reshape_4d(ctx0, ggml_mul(ctx0, g, l.ssm_decay), 1, H, S, 1);
    ggml_tensor * beta = ggml_reshape_4d(ctx0, ggml_sigmoid(ctx0, ggml_mul_mat(ctx0, l.ssm_b, x)), 1, H, S, 1);

    ggml_tensor * scan = ggml_gated_delta_net_ext(ctx0, q, k, v, g, beta, s0, nullptr, nullptr, nullptr, nullptr, false);
    ggml_tensor * out  = ggml_reshape_3d(ctx0, ggml_view_1d(ctx0, scan, D * H * S, 0), D, H, S);

    // RMS norm per head, then the SiLU gate of a separate projection
    out = ggml_mul(ctx0, ggml_rms_norm(ctx0, out, norm_eps), l.ssm_norm);
    ggml_tensor * z = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, l.ssm_z, x), D, H, S);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, z));
    return ggml_mul_mat(ctx0, l.ssm_out, ggml_reshape_2d(ctx0, out, D * H, S));
}

// a stack of layers and its final norm; rev (the row order reversed) makes every second GDN layer scan backwards
// in the backbone the audio rows (from prefix on) also read 16 learned values per head in the refiner layers
ggml_tensor * mtmd_graph_ace_music_gen::build_tower(const mtmd_ace_music::tower & t, ggml_tensor * x, ggml_tensor * pos,
                                                    ggml_tensor * mask, ggml_tensor * rev, ggml_tensor * s0, int64_t prefix) {
    const int64_t S = x->ne[1];
    for (size_t il = 0; il < t.layers.size(); il++) {
        const auto & l = t.layers[il];
        ggml_tensor * normed = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, norm_eps), l.ln_1);
        ggml_tensor * query  = nullptr;
        ggml_tensor ** capture = l.ref_k ? &query : nullptr;
        ggml_tensor * update;
        if (l.q_w) {
            update = build_attn_layer(l, normed, pos, mask, capture);
        } else if (rev && il % 2) {
            update = ggml_get_rows(ctx0, build_gdn_layer(l, ggml_get_rows(ctx0, normed, rev), s0, capture), rev);
            if (query) {
                query = ggml_get_rows(ctx0, ggml_cont(ctx0, query), rev);
            }
        } else {
            update = build_gdn_layer(l, normed, s0, capture);
        }
        if (query) {
            // refiner: attention of the audio rows to the fixed rows, scaled and added to the update of those rows
            const int64_t dim    = l.ref_k->ne[0];
            const int64_t heads  = l.ref_k->ne[2];
            const int64_t n_aud  = S - prefix;
            if (!ggml_is_contiguous(query)) {
                query = ggml_cont(ctx0, query);
            }
            query = ggml_reshape_3d(ctx0, query, dim, heads, S);
            ggml_tensor * q = ggml_view_3d(ctx0, query, dim, heads, n_aud, query->nb[1], query->nb[2], prefix * query->nb[2]);
            q = ggml_permute(ctx0, q, 0, 2, 1, 3); // [dim, audio, heads]
            ggml_tensor * delta = ggml_flash_attn_ext(ctx0, q, l.ref_k, l.ref_v, nullptr, 1.0f / sqrtf((float) dim), 0.0f, 0.0f);
            ggml_prec_set_acc(delta, GGML_PREC_F32);
            if (!l.q_w) {
                // the heads of a gated delta net layer are split over the devices of a multi-device backend, but the
                //   refiner adds them to the residual as they are: gather them first, as one row with the heads
                //   outermost (one collective, not one per audio row)
                delta = ggml_cont(ctx0, ggml_permute(ctx0, delta, 0, 2, 1, 3)); // [dim, audio, heads]
                delta = ggml_cont(ctx0, ggml_reshape_1d(ctx0, delta, ggml_nelements(delta)));
                delta->flags |= GGML_TENSOR_FLAG_MIRRORED;
                delta = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, delta, dim, n_aud, heads), 0, 2, 1, 3));
            }
            delta  = ggml_mul(ctx0, ggml_reshape_2d(ctx0, delta, dim * heads, n_aud), l.ref_scale);
            update = ggml_add(ctx0, update, ggml_pad_ext(ctx0, delta, 0, 0, (int) prefix, 0, 0, 0, 0, 0));
        }
        x = ggml_add(ctx0, x, update);
        cb(x, "ace_attn_out", (int) il);

        normed = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, norm_eps), l.ln_2);
        ggml_tensor * inner = ggml_swiglu_split(ctx0, ggml_mul_mat(ctx0, l.ffn_gate, normed), ggml_mul_mat(ctx0, l.ffn_up, normed));
        x = ggml_add(ctx0, x, ggml_mul_mat(ctx0, l.ffn_down, inner));
        cb(x, "ace_layer_out", (int) il);
    }
    return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, norm_eps), t.norm);
}

// zero initial state of every GDN scan
static ggml_tensor * ace_inp_s0(ggml_context * ctx0, int64_t H) {
    ggml_tensor * s0 = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, mtmd_graph_ace_music_gen::d_delta, mtmd_graph_ace_music_gen::d_delta, H, 1);
    ggml_set_name(s0, "inp_s0");
    ggml_set_input(s0);
    return s0;
}

static ggml_tensor * ace_inp(ggml_context * ctx0, ggml_type type, int64_t ne0, int64_t ne1, const char * name) {
    ggml_tensor * t = ne1 > 0 ? ggml_new_tensor_2d(ctx0, type, ne0, ne1) : ggml_new_tensor_1d(ctx0, type, ne0);
    ggml_set_name(t, name);
    ggml_set_input(t);
    return t;
}

// causal text tower: token ids -> encoder rows -> projection to the backbone width, [2048, n_rows]
ggml_cgraph * mtmd_graph_ace_music_gen::build_text() {
    const auto & m = model.ace;
    const auto & t = tower == 0 ? m.cap : m.lyr;

    ggml_tensor * ids  = ace_inp(ctx0, GGML_TYPE_I32, n_rows, 0, "inp_ids");
    ggml_tensor * pos  = ace_inp(ctx0, GGML_TYPE_I32, n_rows, 0, "inp_pos");
    ggml_tensor * mask = ace_inp(ctx0, GGML_TYPE_F16, n_rows, n_rows, "inp_causal");
    ggml_tensor * s0   = ace_inp_s0(ctx0, t.layers[0].ssm_dt ? t.layers[0].ssm_dt->ne[0] : 16);

    ggml_tensor * x = ggml_get_rows(ctx0, t.embd, ids);
    x = build_tower(t, x, pos, mask, nullptr, s0, 0);
    x = tower == 0 ? ggml_add(ctx0, ggml_mul_mat(ctx0, m.cap_proj_w, x), m.cap_proj_b)
                   : ggml_add(ctx0, ggml_mul_mat(ctx0, m.lyr_proj_w, x), m.lyr_proj_b);
    ggml_set_name(x, "out_feats");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    return gf;
}

// one velocity pass: sequence [caption, lyrics, vocal reference, time, audio frames] -> velocity of the audio rows
ggml_cgraph * mtmd_graph_ace_music_gen::build_backbone() {
    const auto &  m     = model.ace;
    const int64_t n_aud = n_rows;
    const int64_t total = n_cond + 2 + n_aud;

    ggml_tensor * value = ace_inp(ctx0, GGML_TYPE_F32, n_latent, n_aud, "inp_feats");
    ggml_tensor * cond  = ace_inp(ctx0, GGML_TYPE_F32, m.dit.n_embd(), n_cond, "inp_cond");
    ggml_tensor * src   = ace_inp(ctx0, GGML_TYPE_I32, n_aud, 0, "inp_src");   // silence row of each frame
    ggml_tensor * fmask = ace_inp(ctx0, GGML_TYPE_I32, n_aud, 0, "inp_fmask"); // 1 for a frame with a music token
    ggml_tensor * marks = ace_inp(ctx0, GGML_TYPE_I32, n_aud, 0, "inp_marks"); // time mark of every fifth frame
    ggml_tensor * codes = ace_inp(ctx0, GGML_TYPE_I32, n_aud, 0, "inp_codes");
    ggml_tensor * wave  = ace_inp(ctx0, GGML_TYPE_F32, n_time, 1, "inp_t");
    ggml_tensor * pos   = ace_inp(ctx0, GGML_TYPE_I32, total, 0, "inp_pos");
    ggml_tensor * rev   = ace_inp(ctx0, GGML_TYPE_I32, total, 0, "inp_rev");
    ggml_tensor * s0    = ace_inp_s0(ctx0, 16);

    // audio rows: one projection of [noisy latent | source latent, mask, time mark], plus the frame's music token
    ggml_tensor * target = ggml_add(ctx0, ggml_mul_mat(ctx0, m.target_proj_w, value), m.target_proj_b);
    ggml_tensor * fixed  = ggml_add(ctx0, ggml_mul_mat(ctx0, m.src_proj_w, ggml_get_rows(ctx0, m.silence, src)), m.src_proj_b);
    fixed = ggml_concat(ctx0, fixed, ggml_get_rows(ctx0, m.mask_embd, fmask), 0);
    fixed = ggml_concat(ctx0, fixed, ggml_get_rows(ctx0, m.time_embd, marks), 0);
    ggml_tensor * frames = ggml_add(ctx0, ggml_mul_mat(ctx0, m.proj_in_target, target), ggml_mul_mat(ctx0, m.proj_in_static, fixed));
    frames = ggml_add(ctx0, frames, m.proj_in_b);
    frames = ggml_add(ctx0, frames, ggml_mul_mat(ctx0, m.music_proj, ggml_get_rows(ctx0, m.music_embd, codes)));

    // the ODE time as one row: sinusoid -> linear -> SiLU -> linear
    ggml_tensor * time = ggml_silu(ctx0, ggml_add(ctx0, ggml_mul_mat(ctx0, m.t_embd0_w, wave), m.t_embd0_b));
    time = ggml_add(ctx0, ggml_mul_mat(ctx0, m.t_embd2_w, time), m.t_embd2_b);

    ggml_tensor * seq = ggml_concat(ctx0, cond, ggml_reshape_2d(ctx0, m.null_vocal, m.dit.n_embd(), 1), 1);
    seq = ggml_concat(ctx0, seq, time, 1);
    seq = ggml_concat(ctx0, seq, frames, 1);

    ggml_tensor * h = build_tower(m.dit, seq, pos, nullptr, rev, s0, total - n_aud);
    h = ggml_view_2d(ctx0, h, h->ne[0], n_aud, h->nb[1], (total - n_aud) * h->nb[1]);
    h = ggml_add(ctx0, ggml_mul_mat(ctx0, m.proj_out_w, h), m.proj_out_b);
    h = ggml_add(ctx0, ggml_mul_mat(ctx0, m.flow_head_w, h), m.flow_head_b);
    ggml_set_name(h, "out_feats");
    ggml_set_output(h);
    ggml_build_forward_expand(gf, h);
    return gf;
}

// snake(x) = x + inv_beta * sin(x * alpha)^2, the factors along the first axis
static ggml_tensor * ace_snake(ggml_context * ctx0, ggml_tensor * x, ggml_tensor * alpha, ggml_tensor * inv_beta) {
    ggml_tensor * w = ggml_sin(ctx0, ggml_mul(ctx0, x, alpha));
    return ggml_add(ctx0, x, ggml_mul(ctx0, ggml_sqr(ctx0, w), inv_beta));
}

// x [frequency, time, channels, chunks], kernel [kf, kt, in, out], stride 1
static ggml_tensor * ace_conv(ggml_context * ctx0, ggml_tensor * kernel, ggml_tensor * x, int pad) {
    return ggml_conv_2d_direct(ctx0, kernel, x, 1, 1, pad, pad, 1, 1);
}

static ggml_tensor * ace_bias(ggml_context * ctx0, ggml_tensor * x, ggml_tensor * b) {
    return ggml_add(ctx0, x, ggml_reshape_3d(ctx0, b, 1, 1, b->ne[0]));
}

// one upsampling block of x [frequency, time, channels, chunks]; the transposed conv is a plain one with one output
// channel per phase, interleaved after it
ggml_tensor * mtmd_graph_ace_music_gen::build_dec_block(const mtmd_ace_music::dec_block & b, ggml_tensor * x) {
    const int64_t n_freq = x->ne[0] * b.stride_f;
    const int64_t n_time = x->ne[1] * b.stride_t;
    const int64_t n_seq  = x->ne[3];
    const bool    up     = b.stride_f > 1 || b.stride_t > 1;

    // shortcut: the 1x1 projection, then nearest upsampling (the two commute)
    ggml_tensor * shortcut = ace_conv(ctx0, b.shortcut_w, x, 0);
    if (up) {
        shortcut = ggml_interpolate(ctx0, shortcut, n_freq, n_time, shortcut->ne[2], n_seq, GGML_SCALE_MODE_NEAREST);
    }
    ggml_tensor * h = ace_snake(ctx0, x, b.alpha, b.inv_beta);
    h = ace_bias(ctx0, ace_conv(ctx0, b.conv1_w, h, 1), b.conv1_b);
    h = ace_snake(ctx0, h, b.alpha, b.inv_beta);
    h = ace_conv(ctx0, b.up_w, h, 1);

    // depth to space: channel slot_f + stride_f * (slot_t + stride_t * c) goes to (f * stride_f + slot_f, t * stride_t + slot_t, c);
    //   the channels and the chunks are one axis while the slots are moved
    const int64_t n_out = h->ne[2] / (b.stride_f * b.stride_t);
    if (b.stride_f > 1) {
        h = ggml_reshape_4d(ctx0, h, h->ne[0], h->ne[1], b.stride_f, h->ne[2] / b.stride_f * n_seq);
        h = ggml_cont(ctx0, ggml_permute(ctx0, h, 1, 2, 0, 3)); // [slot, frequency, time, rest]
        h = ggml_reshape_4d(ctx0, h, h->ne[0] * h->ne[1], h->ne[2], h->ne[3] / n_seq, n_seq);
    }
    if (b.stride_t > 1) {
        h = ggml_reshape_4d(ctx0, h, h->ne[0], h->ne[1], b.stride_t, h->ne[2] / b.stride_t * n_seq);
        h = ggml_cont(ctx0, ggml_permute(ctx0, h, 0, 2, 1, 3)); // [frequency, slot, time, rest]
        h = ggml_reshape_4d(ctx0, h, h->ne[0], h->ne[1] * h->ne[2], n_out, n_seq);
    }
    // on a strided axis the kernel has 2 taps and the output one extra position: output u is at u + stride / 2
    if (up) {
        const size_t offset = (b.stride_f > 1 ? b.stride_f / 2 : 0) * h->nb[0] + (b.stride_t > 1 ? b.stride_t / 2 : 0) * h->nb[1];
        h = ggml_view_4d(ctx0, h, n_freq, n_time, h->ne[2], n_seq, h->nb[1], h->nb[2], h->nb[3], offset);
    }
    return ace_bias(ctx0, ggml_add(ctx0, h, shortcut), b.bias);
}

// latent frames [128, n_rows] -> [fft_size / 2 bins, 4 * n_rows STFT frames, 4]: left real, left imaginary, right real, right imaginary;
// more than dec_chunk rows are chunks of dec_chunk rows, decoded side by side ([..., 4, chunks], split over the devices of a
// multi-device backend)
ggml_cgraph * mtmd_graph_ace_music_gen::build_decoder() {
    const auto & m = model.ace;
    const int64_t n_seq = n_rows > dec_chunk ? n_rows / dec_chunk : 1;
    const int64_t n_frm = n_rows / n_seq;
    GGML_ASSERT(n_frm * n_seq == n_rows);
    ggml_tensor * inp = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_latent, n_frm, n_seq);
    ggml_set_name(inp, "inp_latent");
    ggml_set_input(inp);

    ggml_tensor * shortcut = ggml_add(ctx0, ggml_mul_mat(ctx0, m.dec_shortcut_w, inp), m.dec_shortcut_b);
    ggml_tensor * z = ace_snake(ctx0, inp, m.dec_act_alpha, m.dec_act_inv_beta);
    z = ggml_add(ctx0, ggml_mul_mat(ctx0, m.dec_conv1_w, z), m.dec_conv1_b);
    z = ace_snake(ctx0, z, m.dec_act2_alpha, m.dec_act2_inv_beta);
    z = ggml_add(ctx0, ggml_mul_mat(ctx0, m.dec_conv2_w, z), m.dec_conv2_b);
    z = ggml_add(ctx0, z, shortcut);

    // bottleneck channel c * 8 + f is frequency bin f of 2-D channel c
    const int64_t n_bins = m.dec[0].alpha->ne[0];
    z = ggml_reshape_4d(ctx0, z, n_bins, z->ne[0] / n_bins, n_frm, n_seq);
    z = ggml_cont(ctx0, ggml_permute(ctx0, z, 0, 2, 1, 3)); // [frequency, time, channels, chunks]
    z = build_dec_block(m.dec[0], z);

    // the first half of the channels is the left stream, the second the right one
    const int64_t half = z->ne[2] / 2;
    ggml_tensor * out = nullptr;
    for (int side = 0; side < n_channels; side++) {
        ggml_tensor * y = ggml_cont(ctx0, ggml_view_4d(ctx0, z, z->ne[0], z->ne[1], half, n_seq, z->nb[1], z->nb[2], z->nb[3],
                                                       side * half * z->nb[2]));
        for (size_t i = 1; i < m.dec.size(); i++) {
            y = build_dec_block(m.dec[i], y);
        }
        y   = ace_bias(ctx0, ace_conv(ctx0, m.dec_out_w, y, 3), m.dec_out_b);
        out = out ? ggml_concat(ctx0, out, y, 2) : y;
    }
    ggml_set_name(out, "out_feats");
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
    return gf;
}

ggml_cgraph * mtmd_graph_ace_music_gen::build() {
    switch (gen_process) {
        case MTMD_SUBCTX_GEN_PROCESS_FLOW_COND: return build_text();
        case MTMD_SUBCTX_GEN_PROCESS_FLOW_STEP: return build_backbone();
        case MTMD_SUBCTX_GEN_PROCESS_GEN_WAV:   return build_decoder();
        default: GGML_ABORT("ace_music: unsupported gen process");
    }
}
