#include "models.h"

// MiniCPM-o 5.5 speech: a Llama over the audio codes, the CosyVoice2 flow encoder with a DiT estimator, a causal HiFT vocoder
// ref: MiniCPMTTS (modeling_minicpmo.py), stepaudio2 (token2wav.py, cosyvoice2/flow, causal_vocoder)

using graph_t = mtmd_graph_minicpmo_gen;

// rows of the voice and the history of one flow encoder layer, for each frame per token
static constexpr int n_enc_rows  = graph_t::n_voice_max + graph_t::n_hist_max;

// frames that the convs keep: the look-ahead convs and the upsample of the encoder, each conv of the estimator
static constexpr int n_pre_tail  = 2;
static constexpr int n_up_tail   = 4;
static constexpr int n_dit_tail  = 2;

std::vector<c2w_state_slot> list_minicpmo_gen_state_slots(const mtmd_hparams & hparams, const mtmd_model & model) {
    const int64_t n_embd_lm = model.mcpo.code_embd->ne[0];
    const int64_t n_dit     = (int64_t) model.mcpo.blocks.size() * graph_t::n_steps;
    const int64_t n_rows    = (int64_t) (model.cbx.enc.size() + 2 * model.cbx.up_enc.size()) * n_enc_rows;
    // the conv tails are there twice: after the voice, and of the running turn
    return {
        { "lm_kv",    n_embd_lm,   (int64_t) 2 * hparams.n_layer * graph_t::n_lm_ctx, true, GGML_TYPE_F16 },
        { "enc_k",    graph_t::n_flow_embd, n_rows,                                            true },
        { "enc_v",    graph_t::n_flow_embd, n_rows,                                            true },
        { "pre_tail", graph_t::n_flow_embd, 2 * n_pre_tail,                                    true },
        { "up_tail",  graph_t::n_flow_embd, 2 * n_up_tail,                                     true },
        // for each step and block: k and v of the two CFG halves
        { "dit_kv",   graph_t::n_flow_embd, n_dit * 4 * graph_t::n_dit_rows,                   true, GGML_TYPE_F16 },
        // for each step and block: two convs of the two CFG halves
        { "dit_tail", graph_t::n_flow_embd, 2 * n_dit * 4 * n_dit_tail,                        true },
    };
}

ggml_tensor * mtmd_graph_minicpmo_gen::slot(const char * name) const {
    const auto slots = list_minicpmo_gen_state_slots(hparams, model);
    for (size_t i = 0; i < slots.size(); i++) {
        if (slots[i].name == name) {
            if (gen_state) {
                return gen_state->slots[i];
            }
            // buffer reserve: a stand-in, one per graph
            const std::string stand_in = std::string("reserve_") + name;
            ggml_tensor * t = ggml_get_tensor(ctx0, stand_in.c_str());
            if (t == nullptr) {
                t = ggml_new_tensor_2d(ctx0, slots[i].type, slots[i].ne0, slots[i].ne1);
                ggml_set_name(t, stand_in.c_str());
                ggml_set_input(t);
            }
            return t;
        }
    }
    GGML_ABORT("unknown state slot %s", name);
}

ggml_tensor * mtmd_graph_minicpmo_gen::input(const char * name, ggml_type type, int64_t ne0, int64_t ne1) const {
    ggml_tensor * t = ggml_new_tensor_2d(ctx0, type, ne0, ne1);
    ggml_set_name(t, name);
    ggml_set_input(t);
    return t;
}

ggml_cgraph * mtmd_graph_minicpmo_gen::output(const char * name, ggml_tensor * t) const {
    ggml_set_name(t, name);
    ggml_set_output(t);
    ggml_build_forward_expand(gf, t);
    return gf;
}

ggml_cgraph * mtmd_graph_minicpmo_gen::build() {
    switch (io.stage) {
        case STAGE_S3TOK: return build_s3tok(img.nx());
        case STAGE_LM:    return build_lm();
        case STAGE_FLOW:  return build_flow();
        case STAGE_F0:    return build_f0_causal();
        case STAGE_VOC:   return build_vocoder_causal();
        default:          GGML_ABORT("unknown minicpmo speech stage %d", io.stage);
    }
}

//
// speech LM
//

ggml_cgraph * mtmd_graph_minicpmo_gen::build_lm() {
    const auto & g = model.mcpo;
    const int n      = std::max(io.n_text, 1);
    const int n_embd = (int) g.code_embd->ne[0];
    const int n_head = hparams.n_head;
    const int d_head = n_embd / n_head;
    GGML_ASSERT(io.n_kv <= n_lm_ctx && io.n_hidden <= io.n_text);

    ggml_tensor * tokens = input("inp_tokens", GGML_TYPE_I32, n);
    ggml_tensor * x = ggml_get_rows(ctx0, io.n_text > 0 ? g.token_embd : g.code_embd, tokens);
    if (io.n_hidden > 0) {
        ggml_tensor * h = input("inp_hidden", GGML_TYPE_F32, g.proj_1_w->ne[0], io.n_hidden);
        h = ggml_relu(ctx0, cbx_linear(g.proj_1_w, g.proj_1_b, h));
        h = ggml_l2_norm(ctx0, cbx_linear(g.proj_2_w, g.proj_2_b, h), 1e-12f);
        if (io.n_hidden < n) {
            h = ggml_pad(ctx0, h, 0, n - io.n_hidden, 0, 0);
        }
        x = ggml_add(ctx0, x, h);
    }

    ggml_tensor * pos  = input("inp_pos", GGML_TYPE_I32, n); // also the rows of the cache to write
    ggml_tensor * mask = input("inp_mask", flash_attn_type == MTMD_FLASH_ATTN_TYPE_ENABLED ? GGML_TYPE_F16 : GGML_TYPE_F32, io.n_kv, n);
    ggml_tensor * kv   = slot("lm_kv");

    auto cached = [&](ggml_tensor * cur, int idx) {
        ggml_tensor * rows = ggml_view_2d(ctx0, kv, n_embd, io.n_kv, kv->nb[1], (size_t) idx * n_lm_ctx * kv->nb[1]);
        return ggml_reshape_3d(ctx0, ggml_set_rows(ctx0, rows, cur, pos), d_head, n_head, io.n_kv);
    };

    for (int il = 0; il < hparams.n_layer; il++) {
        const auto & l = g.layers[il];
        ggml_tensor * cur = build_norm(x, l.ln_1_w, nullptr, NORM_TYPE_RMS, hparams.eps, il);
        // one matmul for q, k and v, one rope for q and k
        ggml_tensor * qkv = build_mm(l.qkv_w, cur);
        ggml_tensor * qk  = ggml_view_3d(ctx0, qkv, d_head, 2 * n_head, n, d_head * qkv->nb[0], qkv->nb[1], 0);
        qk = ggml_rope_ext(ctx0, qk, pos, nullptr, d_head, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor * q = ggml_view_3d(ctx0, qk, d_head, n_head, n, qk->nb[1], qk->nb[2], 0);
        ggml_tensor * k = ggml_view_2d(ctx0, qk, n_embd, n, qk->nb[2], n_head * qk->nb[1]);
        ggml_tensor * v = ggml_view_2d(ctx0, qkv, n_embd, n, qkv->nb[1], (size_t) 2 * n_embd * qkv->nb[0]);
        k = cached(k, 2 * il);
        v = cached(v, 2 * il + 1);
        cur = build_attn(l.o_w, nullptr, q, k, v, mask, 1.0f / sqrtf((float) d_head), il);
        // only the last row is sampled from
        if (il == hparams.n_layer - 1 && n > 1) {
            cur = ggml_view_2d(ctx0, cur, n_embd, 1, cur->nb[1], (size_t) (n - 1) * cur->nb[1]);
            x   = ggml_view_2d(ctx0, x,   n_embd, 1, x->nb[1],   (size_t) (n - 1) * x->nb[1]);
        }
        x = ggml_add(ctx0, x, cur);

        cur = build_norm(x, l.ln_2_w, nullptr, NORM_TYPE_RMS, hparams.eps, il);
        cur = build_ffn(cur, l.ff_up_w, nullptr, l.ff_gate_w, nullptr, l.ff_down_w, nullptr, FFN_SILU, il);
        x = ggml_add(ctx0, x, cur);
    }
    x = build_norm(x, g.output_norm_w, nullptr, NORM_TYPE_RMS, hparams.eps, -1);
    return output("out_logits", build_mm(g.output_w, x));
}

//
// flow matching
//

ggml_tensor * mtmd_graph_minicpmo_gen::cat_hist(ggml_tensor * cache, int row, int rate, ggml_tensor * cur) const {
    const int64_t T = cur->ne[1];
    auto rows = [&](int64_t first, int64_t n) {
        return ggml_view_2d(ctx0, cache, cache->ne[0], n, cache->nb[1], (size_t) first * cache->nb[1]);
    };
    if (io.n_voice == 0) {
        GGML_ASSERT(T <= (int64_t) n_voice_max * rate);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, cur, rows(row, T)));
        return cur;
    }
    const int64_t n_hist   = (int64_t) io.n_hist * rate;
    const int64_t hist_row = row + (int64_t) n_voice_max * rate;

    ggml_tensor * all = rows(row, (int64_t) io.n_voice * rate);
    if (n_hist > 0) {
        all = ggml_concat(ctx0, all, rows(hist_row, n_hist), 1);
    }
    all = ggml_concat(ctx0, all, cur, 1);

    // the last rows are the history of the next call, copied from the concat, so the source is not the cache
    const int64_t n_keep = std::min<int64_t>((int64_t) n_hist_max * rate, n_hist + T);
    ggml_tensor * keep = ggml_view_2d(ctx0, all, all->ne[0], n_keep, all->nb[1], (size_t) (all->ne[1] - n_keep) * all->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, keep, rows(hist_row, n_keep)));
    return all;
}

// conformer layer of the flow encoder with a key/value cache, pre-norm, x [512, T], pos [512, n_kv + T - 1]
//   row n of pos is the encoding of the distance n_kv - 1 - n
ggml_tensor * mtmd_graph_minicpmo_gen::rel_layer(const mtmd_chatterbox::enc_layer & l, ggml_tensor * x, ggml_tensor * pos, int row, int rate) const {
    const float eps    = 1e-12f;
    const int64_t T    = x->ne[1];
    const int64_t d    = n_flow_embd / n_flow_head;
    // [512, n] -> [64, n, 8]
    auto heads = [&](ggml_tensor * t) {
        t = ggml_reshape_3d(ctx0, t, d, n_flow_head, t->ne[1]);
        return ggml_cont(ctx0, ggml_permute(ctx0, t, 0, 2, 1, 3));
    };

    ggml_tensor * cur = build_norm(x, l.norm_mha_w, l.norm_mha_b, NORM_TYPE_NORMAL, eps, -1);
    ggml_tensor * q = cbx_linear(l.attn_q_w, l.attn_q_b, cur);
    ggml_tensor * k = cat_hist(slot("enc_k"), row, rate, cbx_linear(l.attn_k_w, l.attn_k_b, cur));
    ggml_tensor * v = cat_hist(slot("enc_v"), row, rate, cbx_linear(l.attn_v_w, l.attn_v_b, cur));
    const int64_t n_kv = k->ne[1];

    ggml_tensor * qu = heads(ggml_add(ctx0, q, ggml_reshape_1d(ctx0, l.attn_pos_bias_u, n_flow_embd)));
    ggml_tensor * qv = heads(ggml_add(ctx0, q, ggml_reshape_1d(ctx0, l.attn_pos_bias_v, n_flow_embd)));
    ggml_tensor * pe = heads(cbx_linear(l.attn_pos_w, nullptr, pos));

    ggml_tensor * scores = ggml_mul_mat(ctx0, heads(k), qu); // [n_kv, T, 8]
    ggml_tensor * bd     = ggml_mul_mat(ctx0, pe, qv);       // [n_kv + T - 1, T, 8]
    // query i reads the rows from T - 1 - i on: each row of the view starts one value earlier
    bd = ggml_view_3d(ctx0, bd, n_kv, T, n_flow_head, bd->nb[1] - bd->nb[0], bd->nb[2], (size_t) (T - 1) * bd->nb[0]);
    scores = ggml_add(ctx0, scores, ggml_cont(ctx0, bd));
    scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f / sqrtf((float) d), 0.0f);

    v = ggml_reshape_3d(ctx0, v, d, n_flow_head, n_kv);
    v = ggml_cont(ctx0, ggml_permute(ctx0, v, 1, 2, 0, 3));     // [n_kv, 64, 8]
    cur = ggml_mul_mat(ctx0, v, scores);                        // [64, T, 8]
    cur = ggml_cont_2d(ctx0, ggml_permute(ctx0, cur, 0, 2, 1, 3), n_flow_embd, T);
    x = ggml_add(ctx0, x, cbx_linear(l.attn_out_w, l.attn_out_b, cur));

    cur = build_norm(x, l.norm_ff_w, l.norm_ff_b, NORM_TYPE_NORMAL, eps, -1);
    cur = ggml_silu(ctx0, cbx_linear(l.ffn_1_w, l.ffn_1_b, cur));
    return ggml_add(ctx0, x, cbx_linear(l.ffn_2_w, l.ffn_2_b, cur));
}

// x [C, T] or [C, T, 2] with the last n_tail frames of the call before in front, and the update of these frames
//   row: first row of the tails in the slot, a set of tails after the voice and one of the running turn
ggml_tensor * mtmd_graph_minicpmo_gen::cat_tail(ggml_tensor * tails, int64_t row, int n_tail, ggml_tensor * x) const {
    const int64_t n_set  = tails->ne[1] / 2;
    const int64_t n_half = x->ne[2];
    auto rows = [&](int set) {
        return ggml_view_3d(ctx0, tails, x->ne[0], n_tail, n_half, tails->nb[1], n_tail * tails->nb[1], (size_t) (set * n_set + row) * tails->nb[1]);
    };
    ggml_tensor * all = io.n_voice == 0
        ? ggml_pad_ext(ctx0, x, 0, 0, n_tail, 0, 0, 0, 0, 0)
        : ggml_concat(ctx0, rows(io.n_hist == 0 ? 0 : 1), x, 1);
    ggml_tensor * keep = ggml_view_3d(ctx0, all, all->ne[0], n_tail, n_half, all->nb[1], all->nb[2], (size_t) (all->ne[1] - n_tail) * all->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, keep, rows(io.n_voice == 0 ? 0 : 1)));
    return all;
}

// speech tokens -> mu [80, 2 * n_out]
ggml_tensor * mtmd_graph_minicpmo_gen::build_mu(int n_out) {
    const auto & c = model.cbx;
    const float eps       = 1e-5f;
    const float emb_scale = sqrtf((float) n_flow_embd);
    const int   n_past    = io.n_voice + io.n_hist;

    ggml_tensor * x = ggml_get_rows(ctx0, c.input_embedding_w, input("inp_tokens", GGML_TYPE_I32, io.n_tok));
    x = cbx_linear(c.embed_linear_w, c.embed_linear_b, x);
    x = ggml_scale(ctx0, build_norm(x, c.embed_norm_w, c.embed_norm_b, NORM_TYPE_NORMAL, eps, -1), emb_scale);

    // look-ahead: the first conv reads n_ahead frames after its own
    {
        ggml_tensor * res = ggml_view_2d(ctx0, x, x->ne[0], n_out, x->nb[1], 0);
        ggml_tensor * cur = io.last ? ggml_pad(ctx0, x, 0, n_ahead, 0, 0) : x;
        cur = ggml_leaky_relu(ctx0, cbx_conv1d(c.pre_conv1_w, c.pre_conv1_b, cur, 1, 0, 0), 0.01f, false);
        cur = cat_tail(slot("pre_tail"), 0, n_pre_tail, cur);
        x = ggml_add(ctx0, res, cbx_conv1d(c.pre_conv2_w, c.pre_conv2_b, cur, 1, 0, 0));
    }

    int row = 0;
    ggml_tensor * pos = input("inp_pe_tok", GGML_TYPE_F32, n_flow_embd, n_past + 2 * n_out - 1);
    for (const auto & l : c.enc) {
        x = rel_layer(l, x, pos, row, 1);
        row += n_enc_rows;
    }

    // two frames per token
    x = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, x, n_flow_embd, 1, n_out), n_flow_embd, 2, n_out, 1);
    x = ggml_reshape_2d(ctx0, x, n_flow_embd, 2 * n_out);
    x = cbx_conv1d(c.up_conv_w, c.up_conv_b, cat_tail(slot("up_tail"), 0, n_up_tail, x), 1, 0, 0);
    x = cbx_linear(c.up_embed_linear_w, c.up_embed_linear_b, x);
    x = ggml_scale(ctx0, build_norm(x, c.up_embed_norm_w, c.up_embed_norm_b, NORM_TYPE_NORMAL, eps, -1), emb_scale);

    pos = input("inp_pe_mel", GGML_TYPE_F32, n_flow_embd, 2 * n_past + 4 * n_out - 1);
    for (const auto & l : c.up_enc) {
        x = rel_layer(l, x, pos, row, 2);
        row += 2 * n_enc_rows;
    }
    x = build_norm(x, c.after_norm_w, c.after_norm_b, NORM_TYPE_NORMAL, eps, -1);
    return cbx_linear(c.encoder_proj_w, c.encoder_proj_b, x);
}

// layer norm, times ada[scale] plus ada[shift] (indexes of rows of n_flow_embd)
ggml_tensor * mtmd_graph_minicpmo_gen::modulate(ggml_tensor * x, ggml_tensor * ada, int shift, int scale) const {
    ggml_tensor * add = ggml_view_1d(ctx0, ada, n_flow_embd, (size_t) shift * n_flow_embd * ada->nb[0]);
    ggml_tensor * mul = ggml_view_1d(ctx0, ada, n_flow_embd, (size_t) scale * n_flow_embd * ada->nb[0]);
    // the views go first: a backend can only fuse nodes that follow each other
    ggml_build_forward_expand(gf, add);
    ggml_build_forward_expand(gf, mul);
    return ggml_add(ctx0, ggml_mul(ctx0, ggml_norm(ctx0, x, 1e-6f), mul), add);
}

// x [512, 2 * T] with the two CFG halves one after the other, ada [4608] with 1 added to the scales, idx = step * blocks + block
ggml_tensor * mtmd_graph_minicpmo_gen::dit_block(const mtmd_minicpmo_gen::dit_block & b, ggml_tensor * x, ggml_tensor * ada, ggml_tensor * rows,
                                                 ggml_tensor * mask, int idx) const {
    const int64_t T = x->ne[1] / 2;
    const int64_t d = n_flow_embd / n_flow_head;

    // 0..2: attention, 3..5: mlp, 6..8: conv, each shift, scale, gate
    auto add_gated = [&](ggml_tensor * cur, int i) {
        ggml_tensor * gate = ggml_view_1d(ctx0, ada, n_flow_embd, (size_t) i * n_flow_embd * ada->nb[0]);
        return ggml_add(ctx0, x, ggml_mul(ctx0, cur, gate));
    };

    // attention over the voice, the history and this call; it has no positions, so the rows are a ring
    {
        ggml_tensor * kv = slot("dit_kv");
        auto cached = [&](ggml_tensor * cur, int i) {
            ggml_tensor * dst = ggml_view_3d(ctx0, kv, n_flow_embd, n_dit_rows, 2, kv->nb[1], n_dit_rows * kv->nb[1],
                                             (size_t) (2 * idx + i) * 2 * n_dit_rows * kv->nb[1]);
            return ggml_reshape_4d(ctx0, ggml_set_rows(ctx0, dst, cur, rows), d, n_flow_head, n_dit_rows, 2);
        };
        ggml_tensor * qkv = cbx_linear(b.qkv_w, b.qkv_b, modulate(x, ada, 0, 1));
        auto heads = [&](int i) {
            return ggml_view_4d(ctx0, qkv, d, n_flow_head, T, 2, d * qkv->nb[0], qkv->nb[1], T * qkv->nb[1], (size_t) i * n_flow_embd * qkv->nb[0]);
        };
        ggml_tensor * q = build_norm(heads(0), b.q_norm_w, b.q_norm_b, NORM_TYPE_NORMAL, 1e-5f, -1);
        ggml_tensor * k = build_norm(heads(1), b.k_norm_w, b.k_norm_b, NORM_TYPE_NORMAL, 1e-5f, -1);
        ggml_tensor * v = ggml_view_3d(ctx0, qkv, n_flow_embd, T, 2, qkv->nb[1], T * qkv->nb[1], (size_t) 2 * n_flow_embd * qkv->nb[0]);
        k = cached(ggml_reshape_3d(ctx0, k, n_flow_embd, T, 2), 0);
        v = cached(v, 1);
        x = add_gated(build_attn(b.o_w, b.o_b, q, k, v, mask, 1.0f / sqrtf((float) d), -1), 2);
    }

    // two causal convs of 3 frames: a window of frames is one row, times the kernel [channels, 3, channels]
    {
        ggml_tensor * tails = slot("dit_tail");
        auto conv3 = [&](ggml_tensor * w, ggml_tensor * bias, ggml_tensor * cur, int i) {
            ggml_tensor * all = cat_tail(tails, (int64_t) (2 * idx + i) * 2 * n_dit_tail, n_dit_tail, ggml_reshape_3d(ctx0, cur, n_flow_embd, T, 2));
            // the rows of the view overlap, each starts one frame after the one before
            ggml_tensor * win = ggml_view_3d(ctx0, all, 3 * n_flow_embd, T, 2, all->nb[1], all->nb[2], 0);
            win = ggml_reshape_2d(ctx0, ggml_cast(ctx0, win, w->type), 3 * n_flow_embd, 2 * T);
            return cbx_linear(ggml_reshape_2d(ctx0, w, 3 * n_flow_embd, n_flow_embd), bias, win);
        };
        ggml_tensor * cur = conv3(b.conv1_w, b.conv1_b, modulate(x, ada, 6, 7), 0);
        cur = build_norm(cur, b.norm_w, b.norm_b, NORM_TYPE_NORMAL, 1e-5f, -1);
        cur = ggml_mul(ctx0, cur, ggml_tanh(ctx0, ggml_softplus(ctx0, cur))); // mish
        x = add_gated(conv3(b.conv2_w, b.conv2_b, cur, 1), 8);
    }

    ggml_tensor * cur = ggml_gelu(ctx0, cbx_linear(b.ff_1_w, b.ff_1_b, modulate(x, ada, 3, 4)));
    return add_gated(cbx_linear(b.ff_2_w, b.ff_2_b, cur), 5);
}

ggml_cgraph * mtmd_graph_minicpmo_gen::build_flow() {
    const auto & g = model.mcpo;
    const int n_out = io.n_tok - (io.last ? 0 : n_ahead);
    const int T     = 2 * n_out;
    const int n_blk = (int) g.blocks.size();
    GGML_ASSERT(n_out > 0 && n_out <= (io.n_voice == 0 ? n_voice_max : n_chunk_max));

    ggml_tensor * mu   = build_mu(n_out);
    ggml_tensor * spk  = cbx_linear(model.cbx.spk_affine_w, model.cbx.spk_affine_b, input("inp_spk", GGML_TYPE_F32, 192));
    ggml_tensor * cond = input("inp_cond", GGML_TYPE_F32, n_flow_mel, T); // the mel of the voice, zero after it
    ggml_tensor * x    = input("inp_noise", GGML_TYPE_F32, n_flow_mel, T);
    ggml_tensor * rows = input("inp_rows", GGML_TYPE_I32, T);
    ggml_tensor * mask = input("inp_mask", flash_attn_type == MTMD_FLASH_ATTN_TYPE_ENABLED ? GGML_TYPE_F16 : GGML_TYPE_F32, n_dit_rows, T);

    // the conditioning of all steps: [512, n_steps], for each block [9 * 512, n_steps]
    ggml_tensor * temb = input("inp_temb", GGML_TYPE_F32, g.time_1_w->ne[0], n_steps);
    temb = ggml_silu(ctx0, cbx_linear(g.time_1_w, g.time_1_b, temb));
    temb = ggml_silu(ctx0, cbx_linear(g.time_2_w, g.time_2_b, temb));
    ggml_tensor * ada_one = input("inp_ada_one", GGML_TYPE_F32, g.blocks[0].ada_b->ne[0]);     // 1 at the scales
    ggml_tensor * out_one = input("inp_out_one", GGML_TYPE_F32, g.out_ada_b->ne[0]);
    std::vector<ggml_tensor *> ada(n_blk);
    for (int i = 0; i < n_blk; i++) {
        ada[i] = ggml_add(ctx0, ggml_mul_mat(ctx0, g.blocks[i].ada_w, temb), ggml_add(ctx0, g.blocks[i].ada_b, ada_one));
        ggml_build_forward_expand(gf, ada[i]);
    }
    ggml_tensor * out_ada = ggml_add(ctx0, ggml_mul_mat(ctx0, g.out_ada_w, temb), ggml_add(ctx0, g.out_ada_b, out_one));

    // the inputs that all steps share, for the conditional half; they are zero in the other one
    ggml_tensor * rest = ggml_concat(ctx0, mu, ggml_repeat_4d(ctx0, spk, n_flow_mel, T, 1, 1), 0);
    rest = ggml_pad(ctx0, ggml_concat(ctx0, rest, cond, 0), 0, 0, 1, 0); // [240, T, 2]

    for (int s = 0; s < n_steps; s++) {
        auto step_of = [&](ggml_tensor * t) {
            return ggml_view_1d(ctx0, t, t->ne[0], (size_t) s * t->nb[1]);
        };
        ggml_tensor * h = ggml_concat(ctx0, ggml_repeat_4d(ctx0, x, n_flow_mel, T, 2, 1), rest, 0);
        h = cbx_linear(g.in_w, g.in_b, ggml_reshape_2d(ctx0, h, h->ne[0], 2 * T));
        for (int i = 0; i < n_blk; i++) {
            h = dit_block(g.blocks[i], h, step_of(ada[i]), rows, mask, s * n_blk + i);
        }
        h = cbx_linear(g.out_w, g.out_b, modulate(h, step_of(out_ada), 0, 1)); // [80, 2 * T]

        const float dt = time_at(s + 1) - time_at(s);
        ggml_tensor * v_c = ggml_view_2d(ctx0, h, n_flow_mel, T, h->nb[1], 0);
        ggml_tensor * v_u = ggml_view_2d(ctx0, h, n_flow_mel, T, h->nb[1], T * h->nb[1]);
        x = ggml_add(ctx0, x, ggml_scale(ctx0, v_c, dt * (1.0f + cfg)));
        x = ggml_add(ctx0, x, ggml_scale(ctx0, v_u, -dt * cfg));
    }
    return output("out_mel", x);
}

//
// vocoder, x is [T, C] here: the convs run over ne[0]
//

ggml_tensor * mtmd_graph_minicpmo_gen::conv(ggml_tensor * w, ggml_tensor * b, ggml_tensor * x, int stride, int dil, int pad_l, int pad_r) const {
    if (pad_l > 0 || pad_r > 0) {
        x = ggml_pad_ext(ctx0, x, pad_l, pad_r, 0, 0, 0, 0, 0, 0);
    }
    x = ggml_conv_1d(ctx0, w, x, stride, 0, dil);
    x = ggml_reshape_2d(ctx0, x, x->ne[0], x->ne[1]);
    return ggml_add(ctx0, x, ggml_reshape_2d(ctx0, b, 1, ggml_nelements(b)));
}

ggml_tensor * mtmd_graph_minicpmo_gen::causal_resblock(const mtmd_chatterbox::hift_res & r, ggml_tensor * x) const {
    // x + sin^2(alpha x) / alpha
    auto snake = [&](ggml_tensor * cur, ggml_tensor * alpha) {
        alpha = ggml_reshape_2d(ctx0, alpha, 1, ggml_nelements(alpha));
        ggml_tensor * s = ggml_sin(ctx0, ggml_mul(ctx0, cur, alpha));
        return ggml_add(ctx0, cur, ggml_div(ctx0, ggml_mul(ctx0, s, s), alpha));
    };
    static const int dil[3] = { 1, 3, 5 };
    for (size_t j = 0; j < r.units.size(); j++) {
        const auto & u = r.units[j];
        const int d = dil[j % 3];
        ggml_tensor * cur = snake(x, u.act1_alpha);
        cur = conv(u.conv1_w, u.conv1_b, cur, 1, d, (int) (u.conv1_w->ne[0] - 1) * d, 0);
        cur = snake(cur, u.act2_alpha);
        cur = conv(u.conv2_w, u.conv2_b, cur, 1, 1, (int) u.conv2_w->ne[0] - 1, 0);
        x = ggml_add(ctx0, x, cur);
    }
    return x;
}

// mel [n_mel, 80] -> f0 of the frames that have their look-ahead
ggml_cgraph * mtmd_graph_minicpmo_gen::build_f0_causal() {
    const auto & c = model.cbx;
    ggml_tensor * x = input("inp_mel", GGML_TYPE_F32, io.n_mel, n_flow_mel);
    for (size_t i = 0; i < c.f0_condnet.size(); i++) {
        const auto & fc = c.f0_condnet[i];
        const int k = (int) fc.w->ne[0];
        x = ggml_elu(ctx0, conv(fc.w, fc.b, x, 1, 1, i == 0 ? 0 : k - 1, i == 0 && io.last ? k - 1 : 0));
    }
    x = ggml_cont(ctx0, ggml_transpose(ctx0, x));
    return output("out_f0", ggml_abs(ctx0, cbx_linear(c.f0_classifier_w, c.f0_classifier_b, x)));
}

// mel [n_mel, 80] and the source STFT [120 * T + 1, 18] -> STFT coefficients [120 * T + 1, 18], T frames have their look-ahead
ggml_cgraph * mtmd_graph_minicpmo_gen::build_vocoder_causal() {
    const auto & c = model.cbx;
    const int T = io.n_mel - (io.last ? 0 : voc_ahead);
    GGML_ASSERT(T > 0);

    ggml_tensor * mel    = input("inp_mel", GGML_TYPE_F32, io.n_mel, n_flow_mel);
    ggml_tensor * source = input("inp_sstft", GGML_TYPE_F32, vocode_stft_per_mel * T + 1, 18);

    ggml_tensor * x = conv(c.hift_pre_w, c.hift_pre_b, mel, 1, 1, 0, io.last ? voc_ahead : 0);
    for (size_t i = 0; i < c.hift_ups.size(); i++) {
        const auto & up = c.hift_ups[i];
        const bool is_last = i + 1 == c.hift_ups.size();
        const int  k       = (int) up.up_w->ne[0];
        const int  s       = is_last ? 3 : k / 2; // 16/8, 11/5, 7/3

        x = ggml_leaky_relu(ctx0, x, 0.1f, false);
        x = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, x, 1, x->ne[0], x->ne[1]), s, x->ne[0], x->ne[1], 1);
        x = ggml_reshape_2d(ctx0, x, x->ne[0] * x->ne[1], x->ne[2]);
        x = conv(up.up_w, up.up_b, x, 1, 1, k - 1, 0);
        if (is_last) {
            x = ggml_pad_reflect_1d(ctx0, x, 1, 0);
        }

        const int s_down = std::max((int) up.source_down_w->ne[0] / 2, 1);
        ggml_tensor * si = conv(up.source_down_w, up.source_down_b, source, s_down, 1, s_down - 1, 0);
        x = ggml_add(ctx0, x, causal_resblock(up.source_res, si));

        ggml_tensor * sum = causal_resblock(up.res_0, x);
        sum = ggml_add(ctx0, sum, causal_resblock(up.res_1, x));
        sum = ggml_add(ctx0, sum, causal_resblock(up.res_2, x));
        x = ggml_scale(ctx0, sum, 1.0f / 3.0f);
    }
    x = ggml_leaky_relu(ctx0, x, 0.01f, false);
    x = conv(c.hift_post_w, c.hift_post_b, x, 1, 1, (int) c.hift_post_w->ne[0] - 1, 0);
    return output("out_spec", x);
}
