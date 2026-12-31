#include "models.h"

ggml_cgraph * mtmd_graph_whisper_enc::build() {
    const int n_frames = img.nx();
    int       n_pos    = (n_frames + 1) / 2; // stride-2 conv1d with padding 1
    int       n_past   = 0;

    ggml_tensor * inp = build_inp_raw(1);

    // conv1d block
    {
        // convolution + gelu
        ggml_tensor * cur = ggml_conv_1d_ph(ctx0, model.conv1d_1_w, inp, 1, 1);
        cur = ggml_add(ctx0, cur, model.conv1d_1_b);

        cur = ggml_gelu_erf(ctx0, cur);

        cur = ggml_conv_1d_ph(ctx0, model.conv1d_2_w, cur, 2, 1);
        cur = ggml_add(ctx0, cur, model.conv1d_2_b);

        cur = ggml_gelu_erf(ctx0, cur);
        // transpose
        if (state) {
            // a chunk of a stream: the frames of context on both sides only serve the convs
            const int n_pre = state->n_pre / 2;
            n_pos  -= n_pre + mtmd_audio_preprocessor_minicpmo::n_context / 2;
            n_past  = state->n_past;
            cur = ggml_view_2d(ctx0, cur, n_pos, cur->ne[1], cur->nb[1], n_pre * cur->nb[0]);
        }
        inp = ggml_cont(ctx0, ggml_transpose(ctx0, cur));
        cb(inp, "after_conv1d", -1);
    }
    GGML_ASSERT(model.position_embeddings->ne[1] >= n_past + n_pos);

    // sanity check (only check one layer, but it should be the same for all)
    GGML_ASSERT(model.layers[0].ln_1_w && model.layers[0].ln_1_b);
    GGML_ASSERT(model.layers[0].ln_2_w && model.layers[0].ln_2_b);
    GGML_ASSERT(model.layers[0].q_b);
    GGML_ASSERT(model.layers[0].v_b);
    GGML_ASSERT(!model.layers[0].k_b); // no bias for k

    ggml_tensor * pos_embd_selected = ggml_view_2d(
        ctx0, model.position_embeddings,
        model.position_embeddings->ne[0], n_pos,
        model.position_embeddings->nb[1], n_past * model.position_embeddings->nb[1]
    );
    build_vit_opts opts;
    if (state) {
        // a chunk sees itself and all the chunks before it
        opts.callback_kv = [&](ggml_tensor *& k, ggml_tensor *& v, int il) {
            auto update = [&](ggml_tensor * cache, ggml_tensor * cur) {
                ggml_tensor * dst = ggml_view_2d(ctx0, cache, cache->ne[0], n_pos, cache->nb[1], n_past * cache->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_reshape_2d(ctx0, cur, cache->ne[0], n_pos), dst));
                return ggml_view_3d(ctx0, cache, d_head, n_head, n_past + n_pos, ggml_row_size(cache->type, d_head), cache->nb[1], 0);
            };
            k = update(state->k[il], k);
            v = update(state->v[il], v);
        };
    } else if (proj_type == PROJECTOR_TYPE_MINICPMO5_5_A) {
        // a frame sees its own chunk of attn_window_size frames and all the chunks before it
        opts.attn_mask = build_inp_attn_mask(n_pos, n_pos);
    }
    ggml_tensor * cur = build_vit(
                            inp, n_pos,
                            NORM_TYPE_NORMAL,
                            hparams.ffn_op,
                            pos_embd_selected,
                            nullptr,
                            opts);

    cb(cur, "after_transformer", -1);

    if (model.audio_has_stack_frames()) {
        // StackAudioFrames
        // https://huggingface.co/fixie-ai/ultravox-v0_5-llama-3_2-1b/blob/main/ultravox_model.py
        cur = build_stack(cur, hparams.proj_stack_factor, n_embd);
        cb(cur, "after_stacked", -1);
    }

    if (proj_type == PROJECTOR_TYPE_ULTRAVOX) {
        // UltravoxProjector
        // pre-norm
        cur = ggml_rms_norm(ctx0, cur, 1e-6);
        cur = ggml_mul(ctx0, cur, model.mm_norm_pre_w);

        // ffn in
        cur = build_mm(model.mm_1_w, cur);

        // swiglu
        // see SwiGLU in ultravox_model.py, the second half passed through is silu, not the first half
        cur = ggml_swiglu_swapped(ctx0, cur);

        // mid-norm
        cur = ggml_rms_norm(ctx0, cur, 1e-6);
        cur = ggml_mul(ctx0, cur, model.mm_norm_mid_w);

        // ffn out
        cur = build_mm(model.mm_2_w, cur);

    } else if (proj_type == PROJECTOR_TYPE_QWEN2A) {
        // projector
        cur = build_mm(model.mm_fc_w, cur);
        cur = ggml_add(ctx0, cur, model.mm_fc_b);

    } else if (proj_type == PROJECTOR_TYPE_LONGCAT_NEXT_A) {
        // bridge over whole groups of 4 frames: LayerNorm(x + down(silu(gate(x)) * up(x)))
        // ref: LongcatNextAudioVQBridger in modular_longcat_next_audio.py
        const int64_t n_tok = cur->ne[1] / 4;
        ggml_tensor * x = ggml_view_2d(ctx0, cur, cur->ne[0], 4 * n_tok, cur->nb[1], 0);
        x = ggml_reshape_2d(ctx0, x, 4 * cur->ne[0], n_tok);
        ggml_tensor * h = ggml_swiglu_split(ctx0, build_mm(model.mm_0_w, x), build_mm(model.mm_1_w, x));
        h = build_mm(model.mm_2_w, h);
        x = build_norm(ggml_add(ctx0, h, x), model.mm_norm_mid_w, model.mm_norm_mid_b, NORM_TYPE_NORMAL, hparams.eps, -1);
        cb(x, "bridge", -1);

        // residual quantizer, one codebook per level; the code of each level picks a row of the LLM embedding
        ggml_tensor * residual = x;
        ggml_tensor * embd = nullptr;
        int64_t off = 0;
        const auto & sizes = hparams.rvq_codebook_size;
        for (size_t l = 0; l < sizes.size(); l++) {
            ggml_tensor * codebook = ggml_view_2d(ctx0, model.rvq_codebook, model.rvq_codebook->ne[0], sizes[l],
                                                  model.rvq_codebook->nb[1], off * model.rvq_codebook->nb[1]);
            ggml_tensor * code_norm = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, codebook))));
            // nearest entry: argmin |r - c|^2 = argmax (2 r.c - |c|^2)
            ggml_tensor * scores = ggml_sub(ctx0, ggml_scale(ctx0, ggml_mul_mat(ctx0, codebook, residual), 2.0f), code_norm);
            ggml_tensor * idx = ggml_argmax(ctx0, scores);
            cb(idx, "rvq_code", (int) l);

            if (l + 1 < sizes.size()) {
                residual = ggml_sub(ctx0, residual, ggml_get_rows(ctx0, codebook, idx));
            }

            ggml_tensor * rows = ggml_view_2d(ctx0, model.mm_a_code_embd, model.mm_a_code_embd->ne[0], sizes[l],
                                              model.mm_a_code_embd->nb[1], off * model.mm_a_code_embd->nb[1]);
            ggml_tensor * e = ggml_get_rows(ctx0, rows, idx);
            embd = embd ? ggml_add(ctx0, embd, e) : e;
            off += sizes[l];
        }
        cur = embd;

    } else if (proj_type == PROJECTOR_TYPE_HIGGS_AUDIO) {
        // depthwise conv (k=3, s=2, p=1) over time, then linear-relu-linear
        cur = ggml_cont(ctx0, ggml_transpose(ctx0, cur));
        cur = ggml_conv_1d_dw(ctx0, model.downsample_conv_w, cur, 2, 1, 1);
        cur = ggml_cont(ctx0, ggml_transpose(ctx0, cur));
        cur = ggml_add(ctx0, cur, model.downsample_conv_b);

        cur = build_mm(model.mm_1_w, cur);
        cur = ggml_add(ctx0, cur, model.mm_1_b);
        cur = ggml_relu(ctx0, cur);
        cur = build_mm(model.mm_2_w, cur);
        cur = ggml_add(ctx0, cur, model.mm_2_b);

    } else if (proj_type == PROJECTOR_TYPE_MINICPMO5_5_A) {
        // linear-relu-linear, then the mean of every proj_stack_factor frames
        cur = ggml_add(ctx0, build_mm(model.mm_1_w, cur), model.mm_1_b);
        cur = ggml_relu(ctx0, cur);
        cur = ggml_add(ctx0, build_mm(model.mm_2_w, cur), model.mm_2_b);
        const int n_pool = hparams.proj_stack_factor;
        cur = ggml_cont(ctx0, ggml_transpose(ctx0, cur));
        cur = ggml_pool_1d(ctx0, cur, GGML_OP_POOL_AVG, n_pool, n_pool, 0);
        cur = ggml_cont(ctx0, ggml_transpose(ctx0, cur));

    } else if (proj_type == PROJECTOR_TYPE_VOXTRAL) {
        // projector
        cur = build_ffn(cur,
            model.mm_1_w, model.mm_1_b,
            nullptr, nullptr,
            model.mm_2_w, model.mm_2_b,
            FFN_GELU_ERF,
            -1);

    } else if (proj_type == PROJECTOR_TYPE_MUSIC_FLAMINGO) {
        // projector
        cur = build_ffn(cur,
            model.mm_1_w, model.mm_1_b,
            nullptr, nullptr,
            model.mm_2_w, model.mm_2_b,
            FFN_GELU_ERF,
            -1);

    } else if (proj_type == PROJECTOR_TYPE_MERALION) {
        // stack (above) -> ln -> linear0+silu -> GLU -> out
        cur = ggml_norm(ctx0, cur, hparams.eps);
        cur = ggml_mul(ctx0, cur, model.mm_norm_pre_w);
        cur = ggml_add(ctx0, cur, model.mm_norm_pre_b);

        cur = ggml_mul_mat(ctx0, model.mm_0_w, cur);
        cur = ggml_add(ctx0, cur, model.mm_0_b);
        cur = ggml_silu(ctx0, cur);

        ggml_tensor * gate = ggml_mul_mat(ctx0, model.mm_1_w, cur);
        gate = ggml_add(ctx0, gate, model.mm_1_b);
        gate = ggml_silu(ctx0, gate);

        ggml_tensor * pool = ggml_mul_mat(ctx0, model.mm_2_w, cur);
        pool = ggml_add(ctx0, pool, model.mm_2_b);

        cur = ggml_mul(ctx0, gate, pool);

        cur = ggml_mul_mat(ctx0, model.mm_3_w, cur);
        cur = ggml_add(ctx0, cur, model.mm_3_b);

    } else if (proj_type == PROJECTOR_TYPE_GLMA) {
            cur = ggml_norm(ctx0, cur, hparams.eps);
            cur = ggml_mul(ctx0, cur, model.mm_norm_pre_w);
            cur = ggml_add(ctx0, cur, model.mm_norm_pre_b);
            cur = build_stack(cur, hparams.proj_stack_factor, n_embd);
            cur = build_ffn(cur, model.mm_1_w, model.mm_1_b, nullptr, nullptr, model.mm_2_w, model.mm_2_b, hparams.ffn_op, 0);
            cur = ggml_concat(ctx0, model.mm_boi, cur, 1);
            cur = ggml_concat(ctx0, cur, model.mm_eoi, 1);
    } else {
        GGML_ABORT("%s: unknown projector type", __func__);
    }

    cb(cur, "projected", -1);

    ggml_build_forward_expand(gf, cur);

    return gf;
}
