#include "models.h"
#include "../llama-memory-hybrid-iswa.h"

void llama_model_inkling2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_QK_CLIP,           hparams.f_qk_clip);
    ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE,         hparams.attn_res_block_size);
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);

    // relative-position bias, and the log-scaled positions of the full-attention layers
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_LENGTH, hparams.n_relative);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_EXTENT, hparams.n_relative_extent);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_CLIP,   hparams.f_relative_clip);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_FLOOR, hparams.n_log_scale_floor);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_ALPHA, hparams.f_log_scale_alpha);

    // the embedding and output tensors are padded past the vocabulary
    ml.get_key(LLM_KV_VOCAB_SIZE,          hparams.n_vocab_padded);
    ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED, hparams.n_vocab_unpadded);

    // MoE
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    ml.get_key(LLM_KV_ACTIVATION_SITU_BETA,        hparams.situ_beta);
    ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, hparams.situ_linear_beta);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);

    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, hparams.f_final_logit_softcapping, false);

    // sliding window
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,         hparams.n_swa);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    uint32_t n_pattern = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);

    if (n_pattern != hparams.n_layer() || !hparams.n_relative || !hparams.n_relative_extent || !hparams.n_swa ||
        !hparams.attn_res_block_size || !hparams.n_log_scale_floor || hparams.n_shortconv_l_cache < 2 ||
        hparams.n_shortconv_l_cache > 64 || hparams.n_relative_extent > INT32_MAX || hparams.n_swa > INT32_MAX ||
        !hparams.n_vocab_unpadded || hparams.n_vocab_unpadded > hparams.n_vocab_padded) {
        throw std::runtime_error("inkling2: invalid dimensions, vocabulary, or layer pattern");
    }

    for (float value : {hparams.f_norm_rms_eps, hparams.f_qk_clip, hparams.f_relative_clip, hparams.situ_beta, hparams.situ_linear_beta}) {
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::runtime_error("inkling2: normalization, clipping and scaling parameters must be finite and positive");
        }
    }

    if (!std::isfinite(hparams.f_log_scale_alpha) || hparams.f_log_scale_alpha < 0.0f) {
        throw std::runtime_error("inkling2: invalid logarithmic scale");
    }

    hparams.swa_type                = LLAMA_SWA_TYPE_STANDARD;
    hparams.expert_router_f32       = true;
    hparams.expert_weights_norm_eps = 1e-20f;

    // no RoPE, the relative-position bias carries the positions
    hparams.rope_pattern.fill(false);

    // the convolution states: K and V of the widest layer in the s state, the attention and FFN outputs in the r state
    //   (under a split by head the first is split with the kv heads, the second mirrored like the outputs)
    uint64_t n_channels_max = 0;

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.n_head_kv(il) || hparams.n_head(il) % hparams.n_head_kv(il) ||
            hparams.n_embd_head_k(il) != hparams.n_embd_head_v(il) || !hparams.n_expert_used(il) ||
            hparams.n_expert_used(il) > hparams.n_expert || !hparams.n_ff_exp(il)) {
            throw std::runtime_error("inkling2: invalid attention or expert dimensions");
        }

        n_channels_max = std::max<uint64_t>(n_channels_max, 2ull * hparams.n_embd_k_gqa(il));
    }

    if (std::max<uint64_t>(n_channels_max, 2ull * hparams.n_embd) * (hparams.n_shortconv_l_cache - 1) > UINT32_MAX) {
        throw std::runtime_error("inkling2: convolution state is too large");
    }

    hparams.n_sconv_channels   = 2 * hparams.n_embd;
    hparams.n_sconv_channels_s = n_channels_max;

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_inkling2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    if (hparams.n_vocab_unpadded != vocab.n_tokens()) {
        throw std::runtime_error("inkling2: tokenizer size must equal the unpadded vocabulary size");
    }

    const int64_t n_vocab_padded = hparams.n_vocab_padded;
    const int64_t n_rel          = hparams.n_relative;
    const int64_t n_conv         = hparams.n_shortconv_l_cache;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,      "weight"),    {n_embd, n_vocab_padded}, 0);
    tok_norm = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), {n_embd}, 0);

    // output
    output           = create_tensor(tn(LLM_TENSOR_OUTPUT,           "weight"), {n_embd, n_vocab_padded}, 0);
    prec_policy.set_acc(output, GGML_PREC_F32);
    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,      "weight"), {n_embd}, 0);
    output_res_query = create_tensor(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight"), {n_embd}, TENSOR_NO_SCALE);

    for (int i = 0; i < n_layer_phys(); ++i) {
        auto & layer = layers[i];

        const int64_t n_head      = hparams.n_head(i);
        const int64_t n_head_kv   = hparams.n_head_kv(i);
        const int64_t n_embd_head = hparams.n_embd_head_k(i);
        const int64_t n_ff_exp    = hparams.n_ff_exp(i);
        const int64_t n_extent    = hparams.is_swa(i) ? hparams.n_swa : hparams.n_relative_extent;

        // attention
        layer.wq        = create_tensor(tn(LLM_TENSOR_ATTN_Q,    "weight", i), {n_embd, n_embd_head*n_head}, 0);
        layer.wk        = create_tensor(tn(LLM_TENSOR_ATTN_K,    "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        layer.wv        = create_tensor(tn(LLM_TENSOR_ATTN_V,    "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", i), {n_embd_head*n_head, n_embd}, 0);
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head*n_head}, 0);

        layer.attn_q_clip    = create_tensor(tn(LLM_TENSOR_ATTN_Q_CLIP,    "weight", i), {n_embd_head, n_head}, 0);
        layer.attn_sink_proj = create_tensor(tn(LLM_TENSOR_ATTN_SINK_PROJ, "weight", i), {n_embd, n_head}, 0);

        // relative-position bias
        layer.attn_rel      = create_tensor(tn(LLM_TENSOR_ATTN_REL,      "weight", i), {n_embd, n_rel*n_head}, 0);
        layer.attn_rel_bias = create_tensor(tn(LLM_TENSOR_ATTN_REL_BIAS, "weight", i), {n_rel, n_extent}, TENSOR_NO_SCALE);
        layer.attn_rel_clip = create_tensor(tn(LLM_TENSOR_ATTN_REL_CLIP, "weight", i), {n_rel, n_head}, 0);

        // short convolutions
        layer.attn_k_conv    = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_v_conv    = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_post_conv = create_tensor(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", i), {n_conv, n_embd}, 0);
        layer.ffn_post_conv  = create_tensor(tn(LLM_TENSOR_FFN_POST_CONV,  "weight", i), {n_conv, n_embd}, 0);

        if (hparams.is_swa(i)) {
            layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        } else {
            // full-attention layers: separate Q, K and V input norms, and input-dependent taps for the K and V convolutions
            layer.attn_q_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_K_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_v_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_V_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
            layer.attn_v_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
        }

        // block attention residuals
        if (i > 0) {
            layer.attn_res_query = create_tensor(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", i), {n_embd, hparams.is_swa(i) ? 1 : 3}, TENSOR_NO_SCALE);
        }
        layer.ffn_res_query = create_tensor(tn(LLM_TENSOR_FFN_RES_QUERY, "weight", i), {n_embd}, TENSOR_NO_SCALE);

        // MoE
        layer.ffn_norm         = create_tensor(tn(LLM_TENSOR_FFN_NORM,         "weight", i), {n_embd}, 0);
        layer.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED);
        layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, 2*n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
    }
}

llama_model::memory_layers llama_model_inkling2::get_memory_layers(const llama_memory_params &, const llama_cparams &) const {
    memory_layers res;

    res.attn = [](uint32_t) { return true; };
    res.recr = [](uint32_t) { return true; };

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_inkling2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// scale each row down to an L2 norm of at most threshold, after the optional per-channel scale
ggml_tensor * llama_model_inkling2::graph::clip(ggml_tensor * cur, ggml_tensor * scale, float threshold) {
    if (scale) {
        cur = ggml_mul(ctx0, cur, scale);
    }

    // the SQR .. MUL chain, not t*l2_norm(x, t) (upstream #32940, the same but for the 1e-6): CUDA runs this chain in
    //   one launch (ggml_cuda_l2_clip_chain), the Q and R clips as a pair, and K's clip in its convolution's launch
    ggml_tensor * norm = ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, cur)));
    norm = ggml_scale_bias(ctx0, norm, 1.0f, 1e-6f);

    ggml_tensor * factor = ggml_div(ctx0, ggml_fill(ctx0, norm, threshold), norm);

    return ggml_mul(ctx0, cur, ggml_clamp(ctx0, factor, 0.0f, 1.0f));
}

// attention over the depth: mix the earlier block outputs and cur with learned queries
ggml_tensor * llama_model_inkling2::graph::mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query) {
    // the normed blocks are the same for every mix until the next block, normed once and grown by one block at a time
    ggml_tensor * states = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens), 1e-6f);
    if (!blocks.empty()) {
        ggml_tensor *& normed = blocks_n[blocks];
        if (normed == nullptr) {
            ggml_tensor * last = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, blocks.back(), n_embd, 1, n_tokens), 1e-6f);
            if (blocks.size() == 1) {
                normed = last;
            } else {
                ggml_tensor * prev = blocks_n[std::vector<ggml_tensor *>(blocks.begin(), blocks.end() - 1)];
                normed = prev ? ggml_concat(ctx0, prev, last, 1) : nullptr;
            }
            if (normed == nullptr) {
                normed = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, blocks[0], n_embd, 1, n_tokens), 1e-6f);
                for (size_t ib = 1; ib < blocks.size(); ++ib) {
                    normed = ggml_concat(ctx0, normed, ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, blocks[ib], n_embd, 1, n_tokens), 1e-6f), 1);
                }
            }
        }
        states = ggml_concat(ctx0, normed, states, 1);
    }

    const int64_t n_states  = states->ne[1];
    const int64_t n_queries = query->ne[1];

    // scores [n_states, n_queries, n_tokens]; for a batch, one product of the queries with every state of every token
    ggml_tensor * scores;
    if (n_tokens == 1) {
        scores = ggml_mul_mat(ctx0, states, query);
    } else {
        scores = ggml_mul_mat(ctx0, query, ggml_reshape_2d(ctx0, states, n_embd, n_states*n_tokens));
        scores = ggml_reshape_3d(ctx0, scores, n_queries, n_states, n_tokens);
        scores = n_queries == 1 ? ggml_reshape_3d(ctx0, scores, n_states, 1, n_tokens) : ggml_cont(ctx0, ggml_permute(ctx0, scores, 1, 0, 2, 3));
    }
    scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);

    // the scores first, so that the weighted sum follows the transposed copy of the states, and the weighted sum right
    //   away: the mix is one run of nodes (one kernel on CUDA)
    ggml_build_forward_expand(gf, scores);

    ggml_tensor * out = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, states)), scores);
    ggml_build_forward_expand(gf, out);

    return out;
}

// causal short convolution with a residual; dynamic adds input-dependent taps per head
// the last n_conv - 1 inputs of each sequence live in the recurrent state at channel offset `offset`
ggml_tensor * llama_model_inkling2::graph::convolve(
        ggml_tensor * cur,
        ggml_tensor * weight,
        ggml_tensor * dynamic,
        ggml_tensor * state,
        ggml_tensor * history,
        llm_graph_input_rs * inp,
        int64_t offset) {
    const int64_t n_conv       = hparams.n_shortconv_l_cache;
    const int64_t n_channels   = cur->ne[0];
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;

    // the input first: the gather of the history below then follows it, also when the input is the all-reduced output of
    //   a projection split across devices (in the same subgraph as the convolution, which CUDA runs as one kernel)
    ggml_build_forward_expand(gf, cur);

    // the history of this convolution alone, gathered from the cache next to it: on CUDA the convolution kernel then reads
    //   it itself and also stores the new history; a dynamic one of a long ubatch reads it from the layer's gather of the
    //   rows of its state, history [n_state, n_seqs]
    const size_t esize = ggml_element_size(state);
    ggml_tensor * cols = ggml_view_2d(ctx0, state, (n_conv - 1)*n_channels, state->ne[1], state->nb[1],
            offset*(n_conv - 1)*esize);
    ggml_tensor * past = dynamic && history ?
        ggml_view_3d(ctx0, history, n_conv - 1, n_channels, n_seqs, (n_conv - 1)*esize, history->nb[1], offset*(n_conv - 1)*esize) :
        ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, cols, inp->s_copy_main), n_conv - 1, n_channels, n_seqs);

    ggml_tensor * x = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cur, n_channels, n_seq_tokens, n_seqs));
    x = ggml_concat(ctx0, past, x, 0);

    build_conv_state_store(inp, state, x, n_conv - 1, offset*(n_conv - 1)*ggml_element_size(state));

    ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);
    out = ggml_reshape_2d(ctx0, out, n_channels, n_tokens);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0]/n_conv;

        dynamic = ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens);

        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap    = ggml_view_3d(ctx0, dynamic, 1, n_heads, n_tokens, dynamic->nb[1], dynamic->nb[2], lag*dynamic->nb[0]);
            ggml_tensor * window = ggml_view_3d(ctx0, x, n_seq_tokens, n_channels, n_seqs, x->nb[1], x->nb[2], (n_conv - 1 - lag)*x->nb[0]);

            window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            window = ggml_reshape_3d(ctx0, window, n_channels/n_heads, n_heads, n_tokens);

            ggml_tensor * term = ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, n_tokens);

            out = ggml_add(ctx0, out, term);
        }
    }

    return ggml_scale(ctx0, ggml_add(ctx0, cur, out), 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));
}

// mix a cross-pass message into a looped layer input: (1 - forget)*cur + gain*message, both gated on cur and message
ggml_tensor * llama_model_inkling2::graph::control(ggml_tensor * cur, ggml_tensor * cur_n, ggml_tensor * message, ggml_tensor * message_n,
        const loop_layer & loop, int ctrl) {
    // a prompt multiplies f16 copies of F32 gate weights (BF16 values stored as F32, so exact but for a few subnormals):
    //   tensor-core GEMMs instead of f32 ones; one token keeps the f32 matvecs. Quantized gate weights (a GGUF that
    //   requantized them) keep their own product: no backend casts a quantized tensor to F16
    const bool f16 = n_tokens >= 64;
    auto mm = [&](ggml_tensor * w, ggml_tensor * x) {
        return f16 && w->type == GGML_TYPE_F32 ? ggml_mul_mat(ctx0, ggml_cast(ctx0, w, GGML_TYPE_F16), x) : build_lora_mm(w, x);
    };

    ggml_tensor * gate = ggml_concat(ctx0, cur_n, message_n, 0);
    gate = mm(loop.ctrl_down[ctrl], gate);

    ggml_tensor * gain   = mm(loop.ctrl_gain[ctrl],   gate);
    ggml_tensor * forget = mm(loop.ctrl_forget[ctrl], gate);

    // the message, then the products, so that the gating is one run of element-wise ops right after them (CUDA runs the
    //   gating of one token in the launch of the products, and else in one kernel)
    ggml_build_forward_expand(gf, message);
    ggml_build_forward_expand(gf, gain);
    ggml_build_forward_expand(gf, forget);

    forget = ggml_tanh(ctx0, forget);
    ggml_tensor * keep = ggml_sub(ctx0, cur, ggml_mul(ctx0, forget, cur));

    gain = ggml_tanh(ctx0, gain);

    // the gating right after the products, also for the controls of Q, K and V built one after the other
    ggml_tensor * out = ggml_add(ctx0, keep, ggml_mul(ctx0, gain, message));
    ggml_build_forward_expand(gf, out);

    return out;
}

ggml_tensor * llama_model_inkling2::graph::build_inputs() {
    inp  = build_inp_mem_hybrid_iswa_rel(hparams.n_relative_extent, hparams.n_swa);
    recr = inp->get_recr();

    ggml_tensor * inp_pos = build_inp_pos();
    inp_out_ids = build_inp_out_ids();

    // log-scaled positions: 1 + alpha*log(max(1, (pos + 1)/floor)), multiplies q and r of the full-attention layers
    tau = ggml_scale_bias(ctx0, ggml_cast(ctx0, inp_pos, GGML_TYPE_F32), 1.0f, 1.0f);
    tau = ggml_log(ctx0, ggml_clamp(ctx0, ggml_scale(ctx0, tau, 1.0f/hparams.n_log_scale_floor), 1.0f, INFINITY));
    tau = ggml_reshape_3d(ctx0, ggml_scale_bias(ctx0, tau, hparams.f_log_scale_alpha, 1.0f), 1, 1, n_tokens);

    ggml_tensor * cur = build_inp_embd(model.tok_embd);

    // important: do not normalize raw embeddings input (i.e. encoded image embeddings)
    if (ubatch.token) {
        cur = build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }

    return cur;
}

ggml_tensor * llama_model_inkling2::graph::build_layer(int il, int ip, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks,
        ggml_tensor * messages, const loop_layer * loop) {
    GGML_ASSERT(!messages == !loop);

    const auto & layer = model.layers[il];

    const bool    is_swa       = hparams.is_swa(il);
    const int64_t n_head       = hparams.n_head(il);
    const int64_t n_head_kv    = hparams.n_head_kv(il);
    const int64_t n_embd_head  = hparams.n_embd_head_k(il);
    const int64_t n_embd_k_gqa = n_embd_head*n_head_kv;

    // the message of controller ctrl, [n_embd, n_tokens], and its rms norm
    ggml_tensor * messages_n = messages ? ggml_rms_norm(ctx0, messages, 1e-6f) : nullptr;
    auto message = [&](ggml_tensor * m, int ctrl) {
        return ggml_view_2d(ctx0, m, n_embd, n_tokens, m->nb[2], ctrl*m->nb[1]);
    };

    // the conv history of K and V (the s state, split with the kv heads under a split by head) and of the attention and FFN
    //   outputs (the r state). Each convolution gathers its own history (convolve) and build_rs only copies the states of
    //   sequences copied from another, but the dynamic convolutions of a long ubatch read theirs from one gather of the
    //   rows (on CUDA the convolution kernel reads the history itself up to 8 tokens of a sequence, dynamic taps included)
    auto no_rows = [](ggml_context * ctx, ggml_tensor * states, ggml_tensor *) {
        return ggml_view_2d(ctx, states, states->ne[0], 0, states->nb[1], 0);
    };
    ggml_tensor * state_kv = recr->mctx->get_s_l(il);
    ggml_tensor * state    = recr->mctx->get_r_l(il);
    ggml_tensor * history  = nullptr;
    if (!is_swa && ubatch.n_seq_tokens > 8) {
        history = build_rs(recr, state_kv, hparams.n_embd_s(), ubatch.n_seqs, nullptr, true);
    } else {
        build_rs(recr, state_kv, hparams.n_embd_s(), ubatch.n_seqs, no_rows);
    }
    build_rs(recr, state, hparams.n_embd_r(), ubatch.n_seqs, no_rows);

    ggml_tensor * inpSA = cur;

    // attention inputs: SWA layers mix one, full-attention layers one each for Q, K and V
    ggml_tensor * inputs[3] = {cur, cur, cur};
    if (layer.attn_res_query && is_swa) {
        inputs[0] = inputs[1] = inputs[2] = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.attn_res_query), n_embd, n_tokens);
    } else if (layer.attn_res_query) {
        ggml_tensor * mixed = mix(blocks, cur, layer.attn_res_query);
        for (int j = 0; j < 3; ++j) {
            inputs[j] = ggml_cont(ctx0, ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[2], j*mixed->nb[1]));
        }
    }

    if (messages) {
        // the messages make the Q, K and V inputs of a SWA layer differ
        ggml_tensor * inputs_n[3];
        for (int j = 0; j < 3; ++j) {
            inputs_n[j] = j > 0 && inputs[j] == inputs[j - 1] ? inputs_n[j - 1] : ggml_rms_norm(ctx0, inputs[j], 1e-6f);
        }
        for (int j = 0; j < 3; ++j) {
            inputs[j] = control(inputs[j], inputs_n[j], message(messages, LOOP_CTRL_Q + j), message(messages_n, LOOP_CTRL_Q + j),
                    *loop, LOOP_CTRL_Q + j);
        }
    }

    if (is_swa && messages) {
        for (int j = 0; j < 3; ++j) {
            inputs[j] = build_norm(inputs[j], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        }
    } else if (is_swa) {
        inputs[0] = build_norm(inputs[0], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = inputs[2] = inputs[0];
    } else {
        inputs[0] = build_norm(inputs[0], layer.attn_q_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = build_norm(inputs[1], layer.attn_k_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[2] = build_norm(inputs[2], layer.attn_v_inp_norm, nullptr, LLM_NORM_RMS, il);
    }

    // self-attention
    {
        ggml_tensor * Qcur  = build_lora_mm(layer.wq,             inputs[0]);
        ggml_tensor * Kproj = build_lora_mm(layer.wk,             inputs[1]);
        ggml_tensor * Vproj = build_lora_mm(layer.wv,             inputs[2]);
        ggml_tensor * Rcur  = build_lora_mm(layer.attn_rel,       inputs[0]);
        ggml_tensor * sinks = build_lora_mm(layer.attn_sink_proj, inputs[0]);
        ggml_tensor * gate  = build_lora_mm(layer.wqkv_gate,      inputs[0]);
        ggml_tensor * Kdyn  = is_swa ? nullptr : build_lora_mm(layer.attn_k_conv_proj, inputs[1]);
        ggml_tensor * Vdyn  = is_swa ? nullptr : build_lora_mm(layer.attn_v_conv_proj, inputs[2]);

        // the projections of one input next to each other, which CUDA runs as the rows of one launch
        {
            const bool k_shared = inputs[1] == inputs[0];
            const bool v_shared = inputs[2] == inputs[0];
            for (ggml_tensor * t : { Qcur, k_shared ? Kproj : nullptr, v_shared ? Vproj : nullptr, Rcur, sinks, gate,
                                     k_shared ? nullptr : Kproj, Kdyn, v_shared ? nullptr : Vproj, Vdyn }) {
                if (t) {
                    ggml_build_forward_expand(gf, t);
                }
            }
        }

        // the clip of K and the norm of V right after their convolutions (CUDA runs each in the convolution's launch)
        ggml_tensor * Kcur = convolve(Kproj, layer.attn_k_conv, Kdyn, state_kv, history, recr, 0);
        Kcur = clip(ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens), nullptr, hparams.f_qk_clip);
        ggml_build_forward_expand(gf, Kcur);
        ggml_tensor * Vcur = convolve(Vproj, layer.attn_v_conv, Vdyn, state_kv, history, recr, n_embd_k_gqa);
        Vcur = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens), hparams.f_norm_rms_eps);
        ggml_build_forward_expand(gf, Vcur);

        Qcur = clip(ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head, n_tokens), layer.attn_q_clip, hparams.f_qk_clip);
        Rcur = clip(ggml_reshape_3d(ctx0, Rcur, hparams.n_relative, n_head, n_tokens), layer.attn_rel_clip, hparams.f_relative_clip);

        if (!is_swa) {
            Qcur = ggml_mul(ctx0, Qcur, tau);
            Rcur = ggml_mul(ctx0, Rcur, tau);
        }
        // the clips of Q and R next to each other (CUDA runs both, with the log-position scale, in one launch)
        ggml_build_forward_expand(gf, Qcur);
        ggml_build_forward_expand(gf, Rcur);

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
        cb(Rcur, "Rcur", il);

        // the attention projects r on the bias table for the cells within its extent as it builds its per-head mask
        //   (ggml_rel_pos_mask_factored): no [n_head, n_extent, n_tokens] table, a distance beyond the extent takes a zero bias

        // the sink logit t is per query: exp(s - t)/(1 + sum(exp(s - t))) = exp(s)/(exp(t) + sum(exp(s))), with a zero sink:
        //   the mask takes the bias minus t, the attention a zero sink
        if (sinks_zero == nullptr || sinks_zero->ne[0] != n_head) {
            sinks_zero = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f);
        }

        cur = build_attn(inp,
                nullptr, nullptr,
                Qcur, Kcur, Vcur, Rcur, layer.attn_rel_bias, sinks, sinks_zero, 1.0f/sqrtf(n_embd_head), il);

        cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
        cur = convolve(build_lora_mm(layer.wo, cur), layer.attn_post_conv, nullptr, state, nullptr, recr, 0);
        cb(cur, "attn_out", il);
    }

    // the first layer of each block starts a new residual stream, the earlier one joins the mixed blocks
    if (ip % hparams.attn_res_block_size == 0) {
        blocks.push_back(inpSA);
    } else {
        cur = ggml_add(ctx0, inpSA, cur);
    }

    ggml_tensor * ffn_inp = cur;
    cb(ffn_inp, "ffn_inp", il);

    // MoE
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.ffn_res_query), n_embd, n_tokens);
    if (messages) {
        cur = control(cur, ggml_rms_norm(ctx0, cur, 1e-6f), message(messages, LOOP_CTRL_FFN), message(messages_n, LOOP_CTRL_FFN),
                *loop, LOOP_CTRL_FFN);
    }
    cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);

    cur = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            nullptr,
            nullptr,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            hparams.n_expert,
            hparams.n_expert_used(il),
            LLM_FFN_SITU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
            il,
            nullptr,
            layer.ffn_gate_up_exps);

    cur = convolve(cur, layer.ffn_post_conv, nullptr, state, nullptr, recr, n_embd);
    cb(cur, "ffn_out", il);

    cur = ggml_add(ctx0, ffn_inp, cur);
    cb(cur, "l_out", il);

    return cur;
}

void llama_model_inkling2::graph::build_output(ggml_tensor * cur, const std::vector<ggml_tensor *> & blocks) {
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, model.output_res_query), n_embd, n_tokens);
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    // DSpark target features: the last one is the final norm output of every token
    res->t_layer_inp[n_layer] = cur;

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);

    if (hparams.f_final_logit_softcapping != 0.0f) {
        const float cap = hparams.f_final_logit_softcapping;

        cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/cap)), cap);
    }

    // drop the padded vocabulary; logits split over the vocab cannot be cut by a view, so a multi-device backend gathers
    //   them first (it fills a mirrored copy with an all-gather instead of running the copy)
    cur = ggml_cont(ctx0, cur);
    cur->flags |= GGML_TENSOR_FLAG_MIRRORED;
    cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, hparams.n_vocab_unpadded, cur->ne[1], cur->nb[1], 0));

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_inkling2::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    ggml_tensor * cur = build_inputs();

    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < n_layer; ++il) {
        // DSpark target features: the partial block at the layer input
        res->t_layer_inp[il] = cur;
        cur = build_layer(il, il, cur, blocks);
    }

    build_output(cur, blocks);
}
