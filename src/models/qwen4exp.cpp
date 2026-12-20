#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

// a shared MTP draft has no embedding or head of its own and reads the target's
static const llama_model & qwen4exp_shared_model(
        const llama_cparams & cparams,
        const llama_model & model,
        const char * name) {
    if (cparams.ctx_other == nullptr) {
        throw std::runtime_error(format("QWEN4EXP MTP: this draft head has no '%s' of its own; "
                                        "load it as a draft of its target model (-md), not on its own", name));
    }

    const llama_model & other = *llama_get_model(cparams.ctx_other);
    if (other.hparams.n_embd != model.hparams.n_embd ||
            other.vocab.n_tokens() != model.vocab.n_tokens()) {
        throw std::runtime_error(format("QWEN4EXP MTP: draft and target disagree on the shape of '%s'", name));
    }

    return other;
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    if (hparams.n_layer_nextn >= hparams.n_layer_all) {
        throw std::runtime_error("qwen4exp nextn layer count must leave at least one trunk layer");
    }

    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_nextn_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        const uint64_t ple_n_heads = (uint64_t)(hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        if (ple_n_heads == 0 || ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %" PRIu64 " is out of range", ple_n_heads));
        }
        hparams.ple_n_heads  = (uint32_t) ple_n_heads;
        hparams.ple_head_dim = hparams.n_embd_per_layer;

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }

        // each head owns its own rows; overlap means corrupt metadata (e.g. values rounded to bf16 by the converter)
        for (uint32_t a = 0; a < hparams.ple_n_heads; ++a) {
            for (uint32_t b = a + 1; b < hparams.ple_n_heads; ++b) {
                if (head_offsets[a] < head_offsets[b] + head_vocab_sizes[b] &&
                    head_offsets[b] < head_offsets[a] + head_vocab_sizes[a]) {
                    throw std::runtime_error(format(
                        "PLE heads %u and %u have overlapping row ranges [%" PRIu64 ", %" PRIu64 ") and [%" PRIu64 ", %" PRIu64 "); "
                        "the PLE metadata is corrupt (integers rounded through a float type during conversion?)",
                        a, b, head_offsets[a], head_offsets[a] + head_vocab_sizes[a],
                        head_offsets[b], head_offsets[b] + head_vocab_sizes[b]));
                }
            }
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    // a compress ratio means something on attention layers only, so one value (a scalar --override-kv) can set them all
    bool any_qsa = false;
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_recr(i)) {
            hparams.dsv4_compress_ratios[i] = 0;
        }
        any_qsa = any_qsa || (i < hparams.n_layer() && hparams.dsv4_compress_ratios[i] > 0);
    }

    // every attention layer loads its indexer weights, but without a ratio it runs dense attention and never uses them
    if (!any_qsa) {
        LLAMA_LOG_WARN("%s: no attention layer has a QSA compress ratio: attention is dense and the indexer weights go unused; "
                       "if the GGUF lost them, --override-kv %s=int:<ratio> restores them (Qwen3.8-Flash-Next: 4)\n",
                       __func__, ml.llm_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS).c_str());
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    // an MTP draft file holds only the NextN block, so the trunk tensors are absent
    const bool mtp_only = hparams.n_layer_nextn > 0 && ml.get_weight("blk.0.hc_attn_norm.weight") == nullptr;
    const int trunk_flags = mtp_only ? TENSOR_NOT_REQUIRED : 0;

    // LLAMA_TOK_EMBD_ON_GPU=1 under -sm tensor: the input embeddings go to the devices (mirrored) instead of host memory;
    //   a token then runs as one graph split, with no CPU split before the layers
    bool tok_embd_dev = false;
    {
        const char * env = getenv("LLAMA_TOK_EMBD_ON_GPU");
        tok_embd_dev = env != nullptr && atoi(env) != 0 && split_mode() == LLAMA_SPLIT_MODE_TENSOR;
    }
    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab },
                             trunk_flags | (tok_embd_dev ? TENSOR_LAYER_DEVICE : 0));

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    int64_t n_vocab_out = n_vocab;
    const ggml_tensor * d2t_meta = ml.get_tensor_meta("d2t");
    if (mtp_only && d2t_meta) {
        n_vocab_out = d2t_meta->ne[0];
        d2t = create_tensor(tn(LLM_TENSOR_D2T), { n_vocab_out }, 0);
        LLAMA_LOG_INFO("%s: QWEN4EXP MTP using d2t draft-vocab trim (n_vocab_out = %lld)\n",
                __func__, (long long) n_vocab_out);
    }

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab_out }, d2t ? 0 : TENSOR_NOT_REQUIRED);
    if (output == NULL && tok_embd != NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        // LLAMA_PLE_ON_GPU=1 under -sm tensor: the table goes to the devices, each with a slice of every row's columns,
        //   instead of host memory; ple_key and ple_value then split their K the same way and all-reduce
        {
            const char * env = getenv("LLAMA_PLE_ON_GPU");
            per_layer_tok_embd_split = env != nullptr && atoi(env) != 0 && split_mode() == LLAMA_SPLIT_MODE_TENSOR;
        }
        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows },
                                           per_layer_tok_embd_split ? TENSOR_LAYER_DEVICE : TENSOR_READ_LAZY);
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }

    const int mtp_flags = !ml.load_mtp ? TENSOR_SKIP : 0;

    for (int il = 0; il < n_layer_all; ++il) {
        auto & layer = layers[il];

        const int flags = il < n_layer ? trunk_flags : mtp_flags;

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, hc_dim }, flags);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
        } else {
            layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
            create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

            layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
            layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
            layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
            layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
        }

        if (il < n_layer) {
            continue;
        }

        layer.nextn.enorm   = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,   "weight", il), { n_embd }, flags);
        layer.nextn.hnorm   = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,   "weight", il), { hc_dim }, flags);
        layer.nextn.eh_proj = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", il), { 2 * n_embd, n_embd }, flags);

        layer.nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, flags);
        layer.nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, flags);

        // a self-contained draft carries its own embedding and head, a shared one borrows the target's
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab }, flags | TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab }, flags | TENSOR_NOT_REQUIRED);
    }
}

llama_memory_i * llama_model_qwen4exp::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    // the MTP draft head runs dense attention over a plain KV cache (graph_mtp reads it with build_attn_inp_kv), not over
    //   the hybrid memory get_memory_layers describes for it; a two block MTP head holds the attention in its first block
    //   only
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        memory_layers layers;
        layers.attn = [this](uint32_t il) { return il >= hparams.n_layer() && hparams.n_head_kv(il) != 0; };

        return create_memory_attn(params, cparams, layers);
    }

    return llama_model_base::create_memory(params, cparams);
}

llama_model::memory_layers llama_model_qwen4exp::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
    memory_layers res = get_memory_layers_trunk();

    if (hparams.indexer_head_size > 0) {
        // QSA runs on the dense-attention layers that have a compress ratio
        res.idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il) && hparams.dsv4_compress_ratios[il] > 0; };
    }

    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        res.recr = [](uint32_t)        { return false; };
        if (res.idx) {
            res.idx = [this](uint32_t il) { return il >= hparams.n_layer(); };
        }
    }

    // a null idx filter means the GGUF has no indexer tensors
    res.use_idx = true;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    if (hc_head_norm == nullptr) {
        throw std::runtime_error("this model is an MTP draft head without a trunk; "
                                 "load it as a draft of its target model (-md), not on its own");
    }
    return std::make_unique<graph>(params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps);
    // "norm" keeps the first op of the layer on the layer's device, so only the residual crosses a device boundary
    cb(xn, "norm", il);
    xn = ggml_mul(ctx0, xn, w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc,   nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        if (nt > 1) {
            // the rows are strided views, and the CUDA SCALE (below and in build_hc_combine) reads its src as one block
            lo     = ggml_cont(ctx0, lo);
            inject = ggml_cont(ctx0, inject);
        }
        cb(inject, "hc_inject", il);
    } else {
        lo = build_lora_mm(w_down, xn);
        if (w_inject) {
            // the injection reads the same input: expanded right after the down projection, a backend can run both in one
            //   launch (CUDA at one token) instead of quantizing the input again after the block's all-reduce
            inject = build_lora_mm(w_inject, xn);
            cb(inject, "hc_inject", il);
            ggml_build_forward_expand(gf, lo);
            ggml_build_forward_expand(gf, inject);
        }
    }
    // inject stays unscaled: build_hc_combine applies its 1/hc, where CUDA folds it into the DSV4_HC_POST
    lo = ggml_silu(ctx0, ggml_scale(ctx0, lo, 1.0f / (float) hc));
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, ggml_scale(ctx0, inject, 1.0f / (float) hc));
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);

    for (int il = 0; il < n_layer; ++il) {
        const bool tap_inp = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];
        if (tap_inp && !cparams.embeddings_layer_inp_block) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        hc_mix attn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                il);
        ggml_tensor * cur = attn_mix.cur;

        if (tap_inp && cparams.embeddings_layer_inp_block) {
            // the attention block input: the gated stream mix, with this layer's PLE term (keeps its name for the fusions)
            res->t_layer_inp[il] = cur;
        }

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, cur, inp_pos, il);
        }

        // an MTP draft needs the hidden state of every token, so gather after publishing it
        const bool gather_now = !cparams.embeddings_nextn || cparams.embeddings_nextn_masked;

        if (il == n_layer - 1 && inp_out_ids && gather_now) {
            // everything below is per token, so drop the rows that produce no output
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

        hc_mix ffn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                il);
        cur = ffn_mix.cur;

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

        res_hc = build_cvec(res_hc, il);
        cb(res_hc, "l_last", il);
    }

    if (cparams.embeddings_nextn) {
        ggml_tensor * h_nextn = ggml_cont_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        cb(h_nextn, "h_nextn", -1);
        res->t_h_nextn = h_nextn;
        ggml_build_forward_expand(gf, h_nextn);

        if (!cparams.embeddings_nextn_masked && inp_out_ids) {
            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

// The draft head uses dense attention: it has no QSA path of its own.
llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "QWEN4EXP MTP requires one NextN block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    GGML_ASSERT(hparams.n_embd_nextn() == (uint32_t) hc_dim && "QWEN4EXP MTP hidden width mismatch");

    GGML_ASSERT(cparams.nextn_layer_offset >= 0 &&
                cparams.nextn_layer_offset < (int) hparams.n_layer_nextn &&
                "nextn_layer_offset out of range");
    const int il = hparams.n_layer() + cparams.nextn_layer_offset;
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj      && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm        && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm        && "MTP block missing nextn.hnorm");
    GGML_ASSERT(layer.nextn.hc_head_norm && "MTP block missing nextn.hc_head_norm");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hc_dim);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;
        if (tok_embd_w == nullptr) {
            tok_embd_w = qwen4exp_shared_model(cparams, model, "token_embd.weight").tok_embd;
        }
        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    build_inp_embd_h_state(inp.get(), hc_dim);

    ggml_tensor * h_state = ggml_reshape_3d(ctx0, inp->h, n_embd, hc, n_tokens);
    cb(h_state, "mtp_h_state", il);

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    auto * inp_attn = build_attn_inp_kv();

    // RMS per hc stream, not one over hc*n_embd as vLLM and SGLang do: Qwen3.8-Flash-Next's MTP head accepts about
    //   3 points more drafts this way, Qwen4-35B's the same
    ggml_tensor * h_norm = ggml_rms_norm(ctx0, h_state, hparams.f_norm_rms_eps);
    h_norm = ggml_reshape_2d(ctx0, h_norm, hc_dim, n_tokens);
    h_norm = ggml_mul(ctx0, h_norm, layer.nextn.hnorm);
    h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    // one matmul over all hc*n_tokens rows: a 3D input runs as n_tokens matmuls of hc columns each
    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, 0); // [2*n_embd, hc, n_tokens]
    cb(concat, "mtp_concat", il);

    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_reshape_2d(ctx0, concat, 2*n_embd, hc*n_tokens));
    res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc,
            layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject,
            il);
    ggml_tensor * cur = attn_mix.cur;
    cb(cur, "mtp_hc_attn_pre", il);

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // a fused QKV weight (wqkv): the three projections of one matmul, see build_qkv
    ggml_tensor * Qcur_full = nullptr;
    ggml_tensor * Kcur      = nullptr;
    ggml_tensor * Vcur      = nullptr;
    if (layer.wqkv) {
        const llm_graph_qkv qkv = build_qkv(layer, cur,
                n_embd_head * 2, n_head,
                n_embd_head,     n_head_kv,
                n_embd_head,     n_head_kv,
                il, false);
        Qcur_full = qkv.q;
        Kcur      = qkv.k;
        Vcur      = qkv.v;
    } else {
        Qcur_full = build_lora_mm(layer.wq, cur);
    }
    cb(Qcur_full, "mtp_Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "mtp_Qcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "mtp_gate", il);

    if (!Kcur) {
        Kcur = build_lora_mm(layer.wk, cur);
    }
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "mtp_Kcur_normed", il);

    if (!Vcur) {
        Vcur = build_lora_mm(layer.wv, cur);
    }
    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    cb(Vcur, "mtp_Vcur", il);

    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);
    cb(Qcur, "mtp_Qcur", il);
    cb(Kcur, "mtp_Kcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp_attn,
            nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "mtp_attn_pregate", il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    cb(cur, "mtp_attn_gated", il);

    cur = build_lora_mm(layer.wo, cur);
    cb(cur, "mtp_attn_out", il);

    if (inp_out_ids) {
        cur             = ggml_get_rows(ctx0, cur, inp_out_ids);
        attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

        res_hc = ggml_reshape_2d(ctx0, res_hc, hc_dim, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);
    cb(res_hc, "mtp_hc_attn_post", il);

    hc_mix ffn_mix = build_hc_mix(res_hc,
            layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject,
            il);
    cur = ffn_mix.cur;
    cb(cur, "mtp_hc_ffn_pre", il);

    cur = build_layer_ffn(cur, il);
    cb(cur, "mtp_ffn_out", il);

    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);
    cb(res_hc, "mtp_hc_ffn_post", il);

    ggml_tensor * h_nextn = ggml_cont_2d(ctx0, res_hc, hc_dim, res_hc->ne[2]);
    cb(h_nextn, "h_nextn", -1);
    res->t_h_nextn = h_nextn;
    ggml_build_forward_expand(gf, h_nextn);

    cur = build_hc_mix(res_hc,
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, -1).cur;
    cb(cur, "mtp_hc_head", -1);

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    if (head_w == nullptr) {
        const llama_model & other = qwen4exp_shared_model(cparams, model, "output.weight");
        head_w = other.output;
        GGML_ASSERT(head_w && "QWEN4EXP MTP target has no LM head to borrow");
    }

    cur = build_lora_mm(head_w, cur);
    cb(cur, "result_output", -1);

    if (model.d2t) {
        cur = build_d2t_logits(cur, model.d2t, model.vocab.n_tokens());
    }

    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    // expanded together, the two projections of one input are adjacent and a backend can run them in one launch
    ggml_build_forward_expand(gf, qkv_mixed);
    ggml_build_forward_expand(gf, z);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the gate goes in before the norm: otherwise its projection lands between the norm and the gate op,
    //   and the CUDA backend cannot fuse the four ops into one kernel
    ggml_build_forward_expand(gf, input);
    ggml_build_forward_expand(gf, gate);

    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// LLAMA_QSA_FUSED_MIN_TOKENS: tokens per stream from which the QSA indexer scores with one lightning-indexer op
//   over per-cell keys instead of the block matmul plus a per-layer expansion of the scores. Off by default:
//   on 4x V100 it is +2.5% prefill at 64k context (+4.8% with LLAMA_QSA_FUSED_F16), and the top-k picks move
//   with the scoring arithmetic, wikitext PPL 2.5956 -> 2.5984 (f32) / 2.6031 (f16) over 3 chunks at n_ctx 8192.
static int64_t qwen4exp_qsa_fused_min_tokens() {
    static const int64_t n = [] {
        const char * env = getenv("LLAMA_QSA_FUSED_MIN_TOKENS");
        return env ? atoll(env) : 0;
    }();
    return n;
}

// LLAMA_QSA_GATHER_KV: 0 keeps the decode attention over every cell under the top-k mask, 1 gathers the
//   picked cells whenever the batch is small enough. Unset, it gathers once the cache is long enough to pay
//   for the copies: on a V100 at 6 q heads per kv head the dense read costs ~4.0 us per 1k cells for one
//   token and ~6.5 us for four, the gathered path ~63 us and ~150 us, so the crossover is ~16k and ~23k cells.
static bool qwen4exp_qsa_gather_kv(int64_t n_kv, int64_t n_tps) {
    static const int mode = [] {
        const char * env = getenv("LLAMA_QSA_GATHER_KV");
        return env ? atoi(env) : -1;
    }();
    if (mode == 0 || n_tps > 8) {
        return false;
    }
    return mode > 0 || n_kv >= 4096*(n_tps + 3);
}

// The per-block bias of a long ubatch is built on each device from the first index of every block and the index of every
//   query, as the KQ mask is: filled on the host it is n_blocks x n_tokens F32 (134 MB at 131k cells and 1024 tokens) and
//   goes to every device. One sequence per stream, causal attention. LLAMA_QSA_BIAS_DEVICE=0 keeps the host bias.
static bool qwen4exp_qsa_bias_on_device(const llama_ubatch & ubatch, int64_t n_stream, bool blk_bias, bool causal_attn) {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_QSA_BIAS_DEVICE");
        return env == nullptr || atoi(env) != 0;
    }();

    const int64_t n_tps = ubatch.n_tokens/n_stream;
    if (!enabled || !blk_bias || !causal_attn || n_tps < 64) {
        return false;
    }
    for (int64_t i = 0; i < (int64_t) ubatch.n_tokens; ++i) {
        if (ubatch.seq_id[i][0] != ubatch.seq_id[(i/n_tps)*n_tps][0]) {
            return false;
        }
    }
    return true;
}

// QSA attends to a budget of whole blocks of compress_ratio tokens, plus the incomplete tail
// one mean-pooled indexer key scores each block; set_input resolves the cache layout
class llama_model_qwen4exp::llm_graph_input_qsa : public llm_graph_input_i {
public:
    llm_graph_input_qsa(const llama_memory_hybrid_idx_context * mctx, uint32_t ratio, bool blk_bias, bool causal_attn,
            bool pool_write, bool pool_short, uint32_t n_pool_new, int64_t width, bool gather) :
        mctx(mctx), ratio(ratio), blk_bias(blk_bias), causal_attn(causal_attn),
        pool_write(pool_write), pool_short(pool_short), n_pool_new(n_pool_new), width(width), gather(gather) {}
    virtual ~llm_graph_input_qsa() = default;

    // a ubatch can skip the full lists only on a graph built for it, see qsa_pool_n_new
    // n_kv is the one the graph is built for, n_kv_used the one it runs at (less when the graph is reshaped)
    static uint32_t n_pool_new_for(const llama_memory_hybrid_idx_context * mctx, const llama_ubatch & ubatch, uint32_t ratio,
            bool pool_short, int64_t n_kv, int64_t n_kv_used, int64_t n_stream) {
        return pool_short && n_stream == 1 && n_kv % ratio == 0 && n_kv_used % ratio == 0 ? mctx->qsa_pool_n_new(ubatch, ratio) : 0;
    }

    // the reference returns indexer_top_k + compress_ratio - 1: whole blocks plus the tail
    static int64_t width_for(int64_t n_kv, uint32_t top_k, uint32_t ratio) {
        return std::min<int64_t>(n_kv, (int64_t) top_k + ratio - 1);
    }

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        if (n_pool_new > 0) {
            mctx->set_input_qsa_pool(pool_cells, pool_pos, pool_rows, bias_q, ubatch, ratio);
        } else {
            mctx->set_input_qsa(cell_blk, blk_cells, blk_pos, bias_blk ? nullptr : bias, bias_blk, bias_q, ubatch, ratio, blk_bias, causal_attn,
                    pool_write);
        }

        if (ones != nullptr) {
            std::vector<float> v(ggml_nelements(ones), 1.0f);
            ggml_backend_tensor_set(ones, v.data(), 0, ggml_nbytes(ones));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        const int64_t n_kv      = idx->get_n_kv();
        const int64_t n_kv_used = idx->get_n_kv_used();
        const int64_t n_stream  = mctx->get_n_stream();
        const int64_t n_blocks  = (n_kv + ratio - 1)/ratio;

        bool res = true;

        res &= params.ubatch.n_tokens % n_stream == 0;

        res &= k_idxs->ne[0]    == params.ubatch.n_tokens;

        // whether the ubatch can skip the full lists depends on the edits since the last one
        res &= (mctx->qsa_pool_on() && n_stream == 1) == pool_write;
        res &= n_pool_new_for(mctx, params.ubatch, ratio, pool_short, n_kv, n_kv_used, n_stream) == n_pool_new;

        // the top-k width and the gathered attention are fixed when the graph is built
        res &= width_for(n_kv_used, top_k, ratio) == width;
        res &= qwen4exp_qsa_gather_kv(n_kv_used, params.ubatch.n_tokens/n_stream) == gather;
        if (!res) {
            return false;
        }

        res &= bias->ne[1]      == params.ubatch.n_tokens/n_stream;

        // a graph built for more cells follows the n_kv in place (the block rows are roots of the reshape)
        if (n_kv_built > 0) {
            return res && n_pool_new > 0 && n_kv_used <= n_kv_built;
        }

        res &= bias->ne[0]      == (blk_bias ? n_blocks : n_kv);

        if (n_pool_new > 0) {
            return res;
        }

        res &= cell_blk->ne[0]  == n_kv;
        res &= cell_blk->ne[1]  == n_stream;
        res &= blk_cells->ne[0] == (int64_t) ratio*n_blocks;
        res &= blk_pos->ne[0]   == 4*n_blocks*n_stream;
        res &= ones == nullptr || ones->ne[1] == params.ubatch.n_tokens/n_stream;

        // a host bias holds for any ubatch, a device-built one only for those it is built for
        res &= bias_blk == nullptr || qwen4exp_qsa_bias_on_device(params.ubatch, n_stream, blk_bias, causal_attn);

        return res;
    }

    // per stream: a cell index names a different token in each stream
    ggml_tensor * k_idxs    = nullptr;   // I32 [n_tokens]
    ggml_tensor * cell_blk  = nullptr;   // I32 [n_kv, n_stream]
    ggml_tensor * blk_cells = nullptr;   // I32 [ratio*n_blocks, n_stream]
    ggml_tensor * blk_pos   = nullptr;   // I32 [4*n_blocks*n_stream]
    ggml_tensor * bias      = nullptr;   // F32 [n_blocks or n_kv, n_tokens/n_stream, n_stream]
    ggml_tensor * bias_blk  = nullptr;   // I32 [n_blocks, 1, 1, n_stream], a device builds bias from these two
    ggml_tensor * bias_q    = nullptr;   // I32 [n_tokens/n_stream, 1, 1, n_stream]
    ggml_tensor * ones      = nullptr;   // F32 [n_idx_h, n_tokens/n_stream, 1, n_stream], fused path only

    // with n_pool_new rows to rewrite in the kept pool (see qsa_pool_n_new) these, the bias from bias_q and no other list
    ggml_tensor * pool_cells = nullptr;  // I32 [ratio*n_pool_new]
    ggml_tensor * pool_pos   = nullptr;  // I32 [4*n_pool_new]
    ggml_tensor * pool_rows  = nullptr;  // I64 [n_pool_new]

    // fused path: the per-cell mask (bias expanded to cells plus the KQ mask) does not depend on the layer,
    //   so the layers sharing this input share one
    ggml_tensor * fused_mask = nullptr;  // F16 [n_kv, n_tokens/n_stream, 1, n_stream]

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t ratio;

    // the per-cell half of the bias is the attention mask, so only the per-block half is uploaded
    const bool blk_bias;

    // this is fixed for the graph's lifetime, as causal_attn is part of the reuse key (llm_graph_params::allow_reuse)
    const bool causal_attn;

    // the graph writes the kept pool; with n_pool_new > 0 it rewrites that many rows, else it pools every block
    const bool     pool_write;
    const bool     pool_short; // a graph of this shape could take the short path (no fused scoring, a per-block causal bias)
    const uint32_t n_pool_new;

    const int64_t width;  // the cells top-k picks per token
    const bool    gather; // the attention reads a copy of the picked cells, see qwen4exp_qsa_gather_kv

    uint32_t top_k      = 0;
    int64_t  n_kv_built = 0; // the n_kv of a graph that is reshaped to the n_kv it runs at, else 0
};

ggml_tensor * llama_model_qwen4exp::graph::build_qsa_top_k(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor *                           kq_mask,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim  = hparams.indexer_head_size;
    const int64_t n_idx_h  = hparams.indexer_n_head;
    const int64_t r        = hparams.dsv4_compress_ratios[il];
    const int64_t n_kv     = mctx_idx->get_n_kv();

    // less than n_kv when the graph is built for more cells and then reshaped, see llama_graph_reshape_group
    const int64_t n_kv_used = mctx_idx->get_n_kv_used();

    GGML_ASSERT(r > 0);

    const int64_t n_blocks = (n_kv + r - 1)/r;

    // build_attn_qsa and the KQ mask need the tokens to divide evenly across the streams
    const int64_t n_stream = mctx_hyb->get_n_stream();
    GGML_ASSERT(n_tokens % n_stream == 0);
    const int64_t n_tps = n_tokens/n_stream;

    // only the "which block is visible" half of the bias varies per block
    // the rest is the visible/not test the attention mask already carries, so upload the per-block half only: 1/ratio of the cells
    // alibi writes distances instead of a mask, so it opts out
    // the mask also holds an mrope rule for the query's own position, but only 2d image positions can differ there
    const bool blk_bias = kq_mask != nullptr &&
        kq_mask->ne[0] == n_kv && kq_mask->ne[1] == n_tps && kq_mask->ne[3] == n_stream &&
        !hparams.use_alibi;

    // Fused scoring: one lightning-indexer op over per-cell keys replaces the block matmul and the per-layer
    //   expansion of the block scores to cells. Under -sm tensor the meta backend splits that op by query token
    //   (handle_lightning_indexer) and the top-k rows are gathered back, so the mirrored indexer work drops
    //   n_devices-fold. The per-cell keys cost compress_ratio times the block matmul on one device, so only
    //   a large batch takes it.
    const int64_t fused_min = qwen4exp_qsa_fused_min_tokens();
    const bool    fused     = fused_min > 0 && n_tps >= fused_min;

    // nothing above depends on the layer, so the layers sharing a ratio share one input set
    llm_graph_input_qsa * inp = nullptr;

    const auto it = qsa_inps.find((uint32_t) r);
    if (it != qsa_inps.end()) {
        inp = it->second;
    } else {
        const bool     pool_write = mctx_hyb->qsa_pool_on() && n_stream == 1;
        const bool     pool_short = pool_write && !fused && blk_bias && cparams.causal_attn;
        const uint32_t n_pool_new = llm_graph_input_qsa::n_pool_new_for(mctx_hyb, ubatch, (uint32_t) r, pool_short, n_kv, n_kv_used,
                n_stream);
        const int64_t  width      = llm_graph_input_qsa::width_for(n_kv_used, hparams.indexer_top_k, (uint32_t) r);
        const bool     gather     = qwen4exp_qsa_gather_kv(n_kv_used, n_tps);

        auto qsa = std::make_unique<llm_graph_input_qsa>(mctx_hyb, (uint32_t) r, blk_bias, cparams.causal_attn,
                pool_write, pool_short, n_pool_new, width, gather);
        qsa->top_k = hparams.indexer_top_k;

        qsa->k_idxs = mctx_idx->build_input_k_idxs(ctx0, ubatch);

        if (n_pool_new > 0) {
            qsa->pool_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, r*n_pool_new, n_stream);
            qsa->pool_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_pool_new);
            qsa->pool_rows  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_pool_new);
            qsa->bias_q     = ggml_new_tensor_4d(ctx0, GGML_TYPE_I32, n_tps, 1, 1, n_stream);
            ggml_set_input(qsa->pool_cells);
            ggml_set_input(qsa->pool_pos);
            ggml_set_input(qsa->pool_rows);
            ggml_set_input(qsa->bias_q);

            // block b starts at position b*r: the bias of the full lists, but for blocks past the last, which cover only
            //   empty cells and so lose to the attention mask either way
            ggml_tensor * ramp = mctx_hyb->get_qsa_pool_ramp(il);
            const size_t nb = ggml_row_size(ramp->type, n_blocks);
            ramp = ggml_view_4d(ctx0, ramp, n_blocks, 1, 1, 1, nb, nb, nb, 0);
            if (mctx_idx->add_graph_root(ramp, 0, r)) {
                qsa->n_kv_built = n_kv;
            }
            qsa->bias = ggml_reshape_3d(ctx0, ggml_kq_block_bias(ctx0, ramp, qsa->bias_q, (int) r), n_blocks, n_tps, n_stream);
        } else {
            qsa->cell_blk  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_stream);
            qsa->blk_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, r*n_blocks, n_stream);
            qsa->blk_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_blocks*n_stream);
            ggml_set_input(qsa->cell_blk);
            ggml_set_input(qsa->blk_cells);
            ggml_set_input(qsa->blk_pos);

            if (qwen4exp_qsa_bias_on_device(ubatch, n_stream, blk_bias, cparams.causal_attn)) {
                qsa->bias_blk = ggml_new_tensor_4d(ctx0, GGML_TYPE_I32, n_blocks, 1, 1, n_stream);
                qsa->bias_q   = ggml_new_tensor_4d(ctx0, GGML_TYPE_I32, n_tps,    1, 1, n_stream);
                ggml_set_input(qsa->bias_blk);
                ggml_set_input(qsa->bias_q);

                qsa->bias = ggml_reshape_3d(ctx0, ggml_kq_block_bias(ctx0, qsa->bias_blk, qsa->bias_q, (int) r), n_blocks, n_tps, n_stream);
            } else {
                qsa->bias = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, blk_bias ? n_blocks : n_kv, n_tps, n_stream);
                ggml_set_input(qsa->bias);
            }
        }

        if (fused) {
            qsa->ones = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_idx_h, n_tps, 1, n_stream);
            ggml_set_input(qsa->ones);
        }

        inp = qsa.get();
        res->add_input(std::move(qsa));
        qsa_inps.emplace((uint32_t) r, inp);
    }

    // cached indexer keys are raw: pooling precedes norm and rotation, so apply neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    k_raw = ggml_reshape_3d(ctx0, k_raw, idx_dim, 1, n_tokens);
    cb(k_raw, "indexer_k_raw", il);

    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, k_raw, inp->k_idxs, il));

    // one key head, so rows are contiguous. get_k gives [idx_dim, n_head_kv, n_kv, n_stream].
    ggml_tensor * k_all = mctx_idx->get_k(ctx0, il);
    k_all = ggml_view_3d(ctx0, k_all, idx_dim, n_kv, n_stream, k_all->nb[2], k_all->nb[3], 0);

    // the scored key of each block named by cells/pos: the mean of its members, normed and rotated. Each block is
    //   pooled alone, so a block gets the same bits from a short list as from the full one
    auto build_pool = [&](ggml_tensor * cells, ggml_tensor * pos, int64_t n_rows) {
        // mean over the block members, gathered per stream: row s of cells indexes stream s's own cells
        ggml_tensor * pooled = nullptr;
        if (cparams.fused_qsa_pool) {
            pooled = ggml_get_rows_mean(ctx0, k_all, cells, (int) r);
            res->add_fused_node({LLM_FUSED_OP_QSA_POOL, pooled, il});
        } else {
            ggml_tensor * members = ggml_get_rows(ctx0, k_all, cells);
            members = ggml_reshape_4d(ctx0, members, idx_dim, r, n_rows, n_stream);

            // r is small, so summing slices beats a transpose plus sum_rows
            for (int64_t i = 0; i < r; ++i) {
                ggml_tensor * slice = ggml_cont(ctx0,
                        ggml_view_3d(ctx0, members, idx_dim, n_rows, n_stream,
                                members->nb[2], members->nb[3], i*members->nb[1]));
                pooled = pooled ? ggml_add(ctx0, pooled, slice) : slice;
            }
            pooled = ggml_scale(ctx0, pooled, 1.0f/(float) r);
        }
        cb(pooled, "indexer_k_pooled", il);

        // count blocks along ne1: rms_norm launches gridDim.y = ne2, capped at 65535, and 262144/4 = 65536
        pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, n_rows*n_stream, 1);
        pooled = build_norm(pooled, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

        // rope wants [n_dims, n_head, n_tokens]: lay every stream's blocks flat, split after.
        pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_rows*n_stream);
        pooled = build_rope(pooled, pos, il);
        return ggml_reshape_3d(ctx0, pooled, idx_dim, n_rows, n_stream);
    };

    // with a kept pool, a short ubatch rewrites the rows it changes and scores all rows from there,
    //   any other ubatch pools every block and stores the result for the ones after it
    ggml_tensor * pool = inp->pool_write ? mctx_hyb->get_qsa_pool(il) : nullptr;
    GGML_ASSERT(pool != nullptr || !inp->pool_write);

    ggml_tensor * pooled = nullptr;
    if (inp->n_pool_new > 0) {
        GGML_ASSERT(pool != nullptr && n_stream == 1);

        ggml_tensor * fresh = build_pool(inp->pool_cells, inp->pool_pos, inp->n_pool_new);
        ggml_tensor * dst   = ggml_set_rows(ctx0, pool, ggml_reshape_2d(ctx0, fresh, idx_dim, inp->n_pool_new), inp->pool_rows);

        pooled = ggml_view_3d(ctx0, dst, idx_dim, n_blocks, 1, dst->nb[1], dst->nb[1]*n_blocks, 0);
        const bool root = mctx_idx->add_graph_root(pooled, 1, r);
        GGML_ASSERT(root == (inp->n_kv_built > 0));
    } else {
        pooled = build_pool(inp->blk_cells, inp->blk_pos, n_blocks);

        if (pool != nullptr) {
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_reshape_2d(ctx0, pooled, idx_dim, n_blocks),
                    ggml_view_2d(ctx0, pool, idx_dim, n_blocks, pool->nb[1], 0)));
        }
    }
    cb(pooled, "indexer_k", il);

    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    // the cells of the n_kv the graph runs at: a reshape keeps it
    const int64_t width = inp->width;

    if (fused) {
        // every cell scores against its block's pooled key: the same value the expansion below would copy
        ggml_tensor * k_cells = ggml_get_rows(ctx0, pooled, inp->cell_blk);
        k_cells = ggml_reshape_4d(ctx0, k_cells, idx_dim, 1, n_kv, n_stream);
        cb(k_cells, "indexer_k_cells", il);

        if (inp->fused_mask == nullptr) {
            ggml_tensor * m = nullptr;
            if (blk_bias) {
                ggml_tensor * bias_t = ggml_cont(ctx0, ggml_permute(ctx0, inp->bias, 1, 0, 2, 3));
                m = ggml_get_rows(ctx0, bias_t, inp->cell_blk);
                m = ggml_cont(ctx0, ggml_permute(ctx0, m, 1, 0, 2, 3));
                ggml_tensor * mask = kq_mask->type == GGML_TYPE_F32 ? kq_mask : ggml_cast(ctx0, kq_mask, GGML_TYPE_F32);
                m = ggml_add(ctx0, m, ggml_reshape_3d(ctx0, mask, n_kv, n_tps, n_stream));
            } else {
                m = inp->bias;
            }
            // the forced-block bias is 1e9, past f16; -inf has to stay -inf
            m = ggml_clamp(ctx0, m, -INFINITY, 60000.0f);
            m = ggml_cast(ctx0, m, GGML_TYPE_F16);
            inp->fused_mask = ggml_reshape_4d(ctx0, m, n_kv, n_tps, 1, n_stream);
            cb(inp->fused_mask, "indexer_mask", il);
        }

        ggml_tensor * q4    = ggml_reshape_4d(ctx0, q, idx_dim, n_idx_h, n_tps, n_stream);
        ggml_tensor * score = ggml_lightning_indexer(ctx0, q4, k_cells, inp->ones, inp->fused_mask);
        // LLAMA_QSA_FUSED_F16=1 takes the tensor-core product; the default keeps the f32 scores of the block matmul
        static const bool prec_f16 = getenv("LLAMA_QSA_FUSED_F16") != nullptr;
        if (!prec_f16) {
            ggml_lightning_indexer_set_prec(score, GGML_PREC_F32);
        }
        cb(score, "indexer_score_tokens", il);

        ggml_tensor * top_k = ggml_top_k(ctx0, score, width);

        // Under -sm tensor each device scored a slice of the queries and every device needs all rows for the mask.
        //   The all-gather concatenates along dim 0, so hand it the token-major flattening: one contiguous block
        //   per device. On one device, or when the indexer stayed mirrored, this is a plain copy.
        ggml_tensor * flat = ggml_cont(ctx0, ggml_reshape_2d(ctx0, top_k, width*n_tps, n_stream));
        flat->flags |= GGML_TENSOR_FLAG_MIRRORED;
        cb(flat, "indexer_top_k_gathered", il);

        top_k = ggml_reshape_4d(ctx0, flat, width, n_tps, 1, n_stream);
        cb(top_k, "indexer_top_k", il);

        return top_k;
    }

    // rectify each head dot product before the sum, as in the DeepSeek lightning indexer
    // mul_mat matches ne[2], so the queries of stream s only meet the blocks of stream s
    ggml_tensor * score = ggml_mul_mat(ctx0, pooled,
            ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h*n_tps, n_stream));
    score = ggml_reshape_4d(ctx0, score, n_blocks, n_idx_h, n_tps, n_stream);
    score = ggml_relu(ctx0, score);

    // the heads sit side by side on ne[1] and there are only a few of them
    ggml_tensor * summed = nullptr;
    for (int64_t h = 0; h < n_idx_h; ++h) {
        ggml_tensor * slice = ggml_view_3d(ctx0, score, n_blocks, n_tps, n_stream,
                score->nb[2], score->nb[3], h*score->nb[1]);
        summed = summed ? ggml_add(ctx0, summed, slice) : ggml_cont(ctx0, slice);
    }

    score = summed;
    cb(score, "indexer_score", il);

    // one value per block, so it is cheaper to bias here than after the cells are expanded
    if (blk_bias) {
        score = ggml_add(ctx0, score, inp->bias);
    }

    // every token of a block gets the block score; the budget is whole blocks, so top-k cuts on a block boundary
    ggml_tensor * expanded = nullptr;
    if (inp->n_pool_new > 0) {
        // the identity layout: cell j is in block j/r
        expanded = ggml_repeat_4d(ctx0, ggml_reshape_4d(ctx0, score, 1, n_blocks, n_tps, n_stream), r, n_blocks, n_tps, n_stream);
        expanded = ggml_reshape_3d(ctx0, expanded, n_kv, n_tps, n_stream);
    } else {
        expanded = ggml_get_rows(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, score, 1, 0, 2, 3)), inp->cell_blk);
        expanded = ggml_cont(ctx0, ggml_permute(ctx0, expanded, 1, 0, 2, 3));
    }

    if (blk_bias) {
        // flash attention keeps the mask in f16; the scores are f32
        ggml_tensor * mask = kq_mask->type == GGML_TYPE_F32 ? kq_mask : ggml_cast(ctx0, kq_mask, GGML_TYPE_F32);
        expanded = ggml_add(ctx0, expanded, ggml_reshape_3d(ctx0, mask, n_kv, n_tps, n_stream));
    } else {
        expanded = ggml_add(ctx0, expanded, inp->bias);
    }
    cb(expanded, "indexer_score_tokens", il);

    ggml_tensor * top_k = ggml_top_k(ctx0, expanded, width);

    // build_attn_qsa reads [n_top_k, n_batch, 1, n_stream], matching the KQ mask.
    top_k = ggml_reshape_4d(ctx0, top_k, width, n_tps, 1, n_stream);
    cb(top_k, "indexer_top_k", il);

    return top_k;
}

// Dense GQA self-attention restricted to the cells that top_k names.
// The mask build below copies the MLA sparse path in llm_graph_context::build_attn.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             top_k,
        float                     kq_scale,
        int                       il) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_top_k, so top_k is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * kq_mask = inp->self_attn_mask.raw;

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    // k/v are [head_dim, n_head_kv, n_kv, n_stream], top_k is [n_top_k, n_batch, 1, n_stream]
    const int64_t n_kv     = k->ne[2];
    const int64_t n_stream = k->ne[3];
    const int64_t n_top_k  = top_k->ne[0];
    const int64_t n_tps    = top_k->ne[1];

    // the CUDA vector kernel takes a multiple of 256 cells (FATTN_KQ_STRIDE)
    const int64_t n_top_k_pad = GGML_PAD(n_top_k, 256);

    // decided for the n_kv the graph runs at, which a reshape keeps on the same side, see llm_graph_input_qsa::can_reuse
    const bool gather = cparams.flash_attn && qwen4exp_qsa_gather_kv(mctx_cur->get_n_kv_used(), n_tps) &&
        kq_mask->type == GGML_TYPE_F16 && ggml_is_contiguous(kq_mask) &&
        kq_mask->ne[0] == n_kv && kq_mask->ne[1] == n_tps && kq_mask->ne[3] == n_stream &&
        k->nb[1] == ggml_row_size(k->type, k->ne[0]) && v->nb[1] == ggml_row_size(v->type, v->ne[0]) &&
        v->nb[1] <= v->nb[2];

    if (gather) {
        // Attend to a copy of the picked cells instead of every cell under a -inf mask. Each token of the
        //   batch becomes a stream of its own with its own cells. The rows are copied unchanged, so any cache
        //   type stays exact, and the pad repeats picked cells that the mask then hides.
        ggml_tensor * idx = top_k;
        while (idx->ne[0] < n_top_k_pad) {
            const int64_t n = std::min(idx->ne[0], n_top_k_pad - idx->ne[0]);
            idx = ggml_concat(ctx0, idx, ggml_view_4d(ctx0, idx, n, idx->ne[1], idx->ne[2], idx->ne[3],
                    idx->nb[1], idx->nb[2], idx->nb[3], 0), 0);
        }
        idx = ggml_reshape_2d(ctx0, idx, n_top_k_pad*n_tps, n_stream);

        // one row of n_head_kv*head_dim per cell
        auto gather_cells = [&](ggml_tensor * t) {
            ggml_tensor * rows = ggml_view_3d(ctx0, t, t->ne[0]*t->ne[1], n_kv, n_stream, t->nb[2], t->nb[3], 0);
            rows = ggml_get_rows_same_type(ctx0, rows, idx);
            return ggml_reshape_4d(ctx0, rows, t->ne[0], t->ne[1], n_top_k_pad, n_tps*n_stream);
        };
        k = gather_cells(k);
        v = gather_cells(v);
        cb(k, "k_picked", il);
        cb(v, "v_picked", il);

        // the mask as rows of one value: [1, n_kv, n_batch, n_stream]
        ggml_tensor * m_rows = ggml_view_4d(ctx0, kq_mask, 1, n_kv, n_tps, n_stream,
                kq_mask->nb[0], kq_mask->nb[1], kq_mask->nb[3], 0);
        ggml_tensor * m_idx  = ggml_view_3d(ctx0, top_k, n_top_k, n_tps, n_stream, top_k->nb[1], top_k->nb[3], 0);
        ggml_tensor * m_sel  = ggml_get_rows_same_type(ctx0, m_rows, m_idx);
        m_sel = ggml_reshape_4d(ctx0, m_sel, n_top_k, 1, 1, n_tps*n_stream);
        if (n_top_k_pad > n_top_k) {
            if (qsa_mask_pad == nullptr || qsa_mask_pad->ne[0] != n_top_k_pad - n_top_k || qsa_mask_pad->ne[3] != n_tps*n_stream) {
                qsa_mask_pad = ggml_new_tensor_4d(ctx0, GGML_TYPE_F16, n_top_k_pad - n_top_k, 1, 1, n_tps*n_stream);
                qsa_mask_pad = ggml_fill(ctx0, qsa_mask_pad, -INFINITY);
            }
            m_sel = ggml_concat(ctx0, m_sel, qsa_mask_pad, 0);
        }
        cb(m_sel, "kq_mask_picked", il);

        // the cells are the sparse set already, so no n_kv_max
        ggml_tensor * cur = build_attn_mha(q, k, v, m_sel, nullptr, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
        cb(cur, "kqv_out", il);

        if (inp->self_v_rot[il]) {
            cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
        }

        return cur;
    }

    // prepare new kq mask - starts filled with -INFINITY
    ggml_tensor * kq_mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);

    // reshape KQ mask into tensor with rows of size 1:
    // [n_kv, n_batch, 1, n_stream] -> [1, n_kv, n_batch, n_stream]
    kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3], kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

    // reshape top_k indices: [n_top_k, n_batch, 1, n_stream] -> [n_top_k, n_batch, n_stream, 1]
    ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1, top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

    // prepare zero-filled tensor with rows of size 1: [1, n_top_k, n_batch, n_stream]
    // this will be our source of zero values for unmasking top k mask elements
    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
    zeros = ggml_fill(ctx0, zeros, 0.0f);

    // modify KQ mask by unmasking elements that are in top_k indices
    // ggml_set_rows([1, n_kv, n_batch, n_stream], [1, n_top_k, n_batch, n_stream], [n_top_k, n_batch, n_stream, 1])
    ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);

    // reshape to restore the original shape of KQ mask:
    // [1, n_kv, n_batch, n_stream] -> [n_kv, n_batch, 1, n_stream]
    kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3], kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);

    // combine with the original kq mask
    kq_mask_top_k = ggml_add(ctx0, kq_mask_top_k, kq_mask);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask_top_k, nullptr, nullptr, nullptr, nullptr, nullptr, top_k->ne[0], kq_scale, il);
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = mctx_hyb->get_idx() != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    // QSA reads the KQ mask by cell, so the cache cannot use kv_rows
    GGML_ASSERT(!qsa || inp->self_attn_mask.rows == nullptr);

    ggml_tensor * top_k = qsa ? build_qsa_top_k(mctx_hyb, cur, inp_pos, inp->self_attn_mask.raw, il) : nullptr;

    // Qwen3Next uses a single Q projection that outputs query + gate
    // a fused QKV weight (wqkv): the three projections of one matmul, see build_qkv
    ggml_tensor * Qcur_full = nullptr; // [ (n_embd_head * 2) * n_head, n_tokens ]
    ggml_tensor * Kcur      = nullptr;
    ggml_tensor * Vcur      = nullptr;
    if (model.layers[il].wqkv) {
        const llm_graph_qkv qkv = build_qkv(model.layers[il], cur,
                n_embd_head * 2, n_head,
                n_embd_head,     n_head_kv,
                n_embd_head,     n_head_kv,
                il, false);
        Qcur_full = qkv.q;
        Kcur      = qkv.k;
        Vcur      = qkv.v;
    } else {
        Qcur_full = build_lora_mm(model.layers[il].wq, cur);
    }
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    if (!Kcur) {
        Kcur = build_lora_mm(model.layers[il].wk, cur);
    }
    cb(Kcur, "Kcur", il);

    if (!Vcur) {
        Vcur = build_lora_mm(model.layers[il].wv, cur);
    }
    cb(Vcur, "Vcur", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (top_k) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, top_k, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    // the gate and beta projections before qkv and z, as qwen35moe: they all read cur, which qkv and z then keep alive
    //   while a backend writes the gate and beta (ggml-cuda runs the two and their elementwise ops as one launch with
    //   qkv and z at one token), and qkv and z are adjacent
    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);
    ggml_build_forward_expand(gf, gate);
    ggml_build_forward_expand(gf, beta);

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);

    // read from a gather, not in place: the CUDA scan fusion folds that GET_ROWS
    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs, nullptr, true);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL,
            model.layers[il].ffn_gate, NULL,
            model.layers[il].ffn_down, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    const bool has_shexp = model.layers[il].ffn_up_shexp != nullptr;

    // the router and the shared expert gate read the same input: expanded back to back, a backend can run the
    //   gate's one row in the router's launch (CUDA at one token, see ggml_cuda_try_fuse)
    ggml_tensor * logits      = nullptr;
    ggml_tensor * shared_gate = nullptr;
    if (has_shexp) {
        logits = build_lora_mm(model.layers[il].ffn_gate_inp, cur);
        cb(logits, "ffn_moe_logits", il);
        shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);
        ggml_build_forward_expand(gf, logits);
        ggml_build_forward_expand(gf, shared_gate);
    }

    // the shared expert's activations (the input of its down projection) go first: at one token, CUDA runs its gate/up
    //   with those of the routed experts and its down projection with theirs
    ggml_tensor * ffn_shexp = nullptr;
    if (has_shexp) {
        ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL,
                model.layers[il].ffn_gate_shexp, NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        ggml_tensor * down = ffn_shexp;
        while (down->op != GGML_OP_MUL_MAT) {
            down = down->src[0];
        }
        ggml_build_forward_expand(gf, down->src[1]);
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            logits, model.layers[il].ffn_gate_up_exps);
    cb(moe_out, "ffn_moe_out", il);

    // shared experts, as in the Qwen3Next reference
    if (has_shexp) {
        // under -sm tensor the shared expert is split like the routed experts: its gated output added right after
        //   theirs lets the meta backend reduce both in one all-reduce
        ggml_build_forward_expand(gf, moe_out);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token), built with the router
        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        return rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
};

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
            }
        }
    }

    {
        ggml_tensor * ple = model.per_layer_tok_embd;

        const bool prefetch = model.can_prefetch.count(ple);
        if (prefetch) {
            llama_prefetch_rows(ple, idx.data(), idx.size());
        }
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    if (cparams.rs_replay) {
        // the history rows from a gather, not in place: the CUDA replay conv fusion folds that GET_ROWS
        ggml_tensor * hist_rows = build_rs(inp, conv_states_all, conv_states_all->ne[0], ubatch.n_seqs, nullptr, true);
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il, hist_rows);
    }

    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs, nullptr, true)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    // [TAG_RECURRENT_ROLLBACK_SPLITS] keep the last state_cols columns once per rollback slot,
    // slot s ending s tokens earlier so a rollback of s tokens reads a history that never saw them
    const size_t row_size = ggml_row_size(conv_states_all->type, row_total);
    const uint32_t mem_size = mctx_cur->get_size();

    const int64_t n_slots = (int64_t) cparams.n_rs_seq + 1;

    // a batch shorter than n_slots carries no window for the deeper slots, so leave those with the
    //   history an earlier batch put there rather than filling them with this batch's oldest window
    const int64_t n_seq_tokens = conv_input->ne[0] - state_cols;
    const int64_t slot_last    = std::min<int64_t>(n_seq_tokens, n_slots - 1);

    for (int64_t slot = 0; slot <= slot_last; ++slot) {
        const int64_t s_idx = n_seq_tokens - slot;

        ggml_tensor * tail = ggml_view_3d(ctx0, conv_input,
                state_cols, channels, n_seqs,
                conv_input->nb[1], conv_input->nb[2],
                ggml_row_size(conv_input->type, s_idx));

        ggml_tensor * dst = ggml_view_2d(ctx0, conv_states_all,
                state_cols * channels, n_seqs,
                conv_states_all->nb[1],
                (slot * mem_size + kv_head) * row_size);

        // the window copied as a view of the concat, as build_conv_state does: ggml-cuda then runs the gather, the
        //   concat, these copies and the convolution as one kernel at one token (ggml_cuda_ssm_conv_state_fusion_match)
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, dst));
    }

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb->get_attn());

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * conv_out = nullptr;
    for (int64_t k = 0; k < kern; ++k) {
        // tap k reads (kern-1-k)*dilation positions back
        const int64_t start = hist - (kern - 1 - k) * dil;

        ggml_tensor * shifted = ggml_cont(ctx0,
                ggml_transpose(ctx0,
                        ggml_view_3d(ctx0, padded, n_seq_tokens, hc_dim, n_seqs,
                                padded->nb[1], padded->nb[2],
                                ggml_row_size(padded->type, start))));

        // column k of the [kern, hc_dim] kernel is one weight per channel
        ggml_tensor * wk = ggml_view_2d(ctx0, model.layers[il].ple_conv1d, 1, hc_dim,
                model.layers[il].ple_conv1d->nb[1],
                k * model.layers[il].ple_conv1d->nb[0]);
        // this kernel keeps the file type, so cast it before it multiplies an f32 activation. The cast reads the strided
        //   column itself: a cont of it is a 2-byte-wide 2D memcpy on CUDA, ~17 us of copy engine a tap and token.
        //   LLAMA_PLE_CONV_CONT_TAPS=1 makes the column contiguous first.
        static const bool cont_taps = getenv("LLAMA_PLE_CONV_CONT_TAPS") != nullptr;
        if (wk->type != GGML_TYPE_F32 && !cont_taps) {
            wk = ggml_reshape_1d(ctx0, ggml_cast(ctx0, wk, GGML_TYPE_F32), hc_dim);
        } else {
            wk = ggml_reshape_1d(ctx0, ggml_cont(ctx0, wk), hc_dim);
            if (wk->type != GGML_TYPE_F32) {
                wk = ggml_cast(ctx0, wk, GGML_TYPE_F32);
            }
        }

        ggml_tensor * term = ggml_mul(ctx0, shifted, wk);
        conv_out = conv_out ? ggml_add(ctx0, conv_out, term) : term;
    }

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, ggml_cont(ctx0, conv_out), n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
