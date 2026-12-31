#include "llama-context.h"

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>

//
// llama_context
//

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (moe_cache != nullptr) {
            for (const ggml_tensor * cached : moe_cache->get_experts_all(w)) {
                forward.emplace(cached, t);
            }
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_qsa_pool_probe = {
    /*.op               =*/ LLM_FUSED_OP_QSA_POOL,
    /*.name             =*/ "fused QSA key pooling",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_conv_2d_dw_probe = {
    /*.op               =*/ LLM_FUSED_OP_CONV_2D_DW,
    /*.name             =*/ "direct depthwise conv",
    /*.n_tokens_per_seq =*/ 1,
};

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    // -sm tensor splits every conv column of a NemoChonk replay row in 2 segments, and a split holds 16
    if (model.arch == LLM_ARCH_NEMOCHONK && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        const uint32_t n_rs_max = 8 - hparams.ssm_d_conv;
        if (cparams.n_rs_seq > n_rs_max) {
            LLAMA_LOG_WARN("%s: n_rs_seq = %u is too long for -sm tensor, using %u: longer drafts are slow, each needs a checkpoint\n",
                    __func__, cparams.n_rs_seq, n_rs_max);
            cparams.n_rs_seq = n_rs_max;
        }
    }

    // TODO: consider a dedicated llm_arch_supports_rs_replay helper for the delta-net architecture list
    // delta-net rollback keeps one state and the inputs of the last ubatch; the gdn op replays the kept tokens before the new ones
    cparams.rs_replay = cparams.n_rs_seq > 0 && (
            model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QUOKKA || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP ||
            model.arch == LLM_ARCH_CLOVER_MOE || model.arch == LLM_ARCH_NEMOCHONK ||
            // KDA
            model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT ||
            model.arch == LLM_ARCH_BAILINGMOE3 || model.arch == LLM_ARCH_RAON1_MINI);

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_input_dev    = false;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // kept for every architecture, cparams.ctx_other only for the ones that read the parent's state
    ctx_parent = params.ctx_other;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH || model.arch == LLM_ARCH_QWEN4EXP) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        }

        // draft reads the concatenated target layer features (not the qwen4exp MTP heads: they read the target's embedding and head)
        if (params.ctx_other && (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH)) {
            const auto & hparams_tgt = llama_get_model(params.ctx_other)->hparams;

            for (const auto id : model.target_layer_ids) {
                if (id < 0 || (uint32_t) id > hparams_tgt.n_layer()) {
                    throw std::runtime_error(format("%s target layer id %d is out of range [0, %u]",
                                                    model.arch_name().c_str(), id, hparams_tgt.n_layer()));
                }
            }

            const uint64_t n_embd_inp_enc = (uint64_t) model.target_layer_ids.size() * hparams_tgt.n_embd;
            if (n_embd_inp_enc != hparams.n_embd_inp_enc()) {
                throw std::runtime_error(model.arch_name() + " encoder width mismatch: draft " +
                                         std::to_string(hparams.n_embd_inp_enc()) + " != target " + std::to_string(n_embd_inp_enc));
            }
        }
    }

    // older DFlash GGUFs for M-RoPE targets have no rope sections
    // NeoX rope == degenerate M-RoPE [n_rot/2, 0, 0, 0], so switch the draft to M-RoPE to follow the target positions
    if (model.arch == LLM_ARCH_DFLASH && params.ctx_other != nullptr &&
            params.ctx_other->get_model().hparams.n_pos_per_embd() > 1 &&
            hparams.rope_type == LLAMA_ROPE_TYPE_NEOX && model.layers[0].rope_freqs == nullptr) {
        LLAMA_LOG_WARN("%s: DFlash draft has no rope sections but the target uses M-RoPE, using [%u, 0, 0, 0]\n", __func__, hparams.n_rot_full / 2);
        auto & hparams_mut = const_cast<llama_model &>(model).hparams;
        hparams_mut.rope_sections = { (int) hparams.n_rot_full / 2, 0, 0, 0 };
        hparams_mut.rope_type     = llama_model_rope_type(&model);
        GGML_ASSERT(hparams.rope_type == LLAMA_ROPE_TYPE_MROPE);
        balloc = std::make_unique<llama_batch_allocr>(hparams.n_pos_per_embd(), llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT);
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    cparams.yarn_attn_factor = model.get_yarn_attn_factor(cparams);
    if (cparams.yarn_ext_factor != 0) {
        const float factor = 1.0f / cparams.rope_freq_scale;
        // ggml re-applies mscale * (1 + 0.1f * logf(1.0f / freq_scale)) when ext_factor != 0, so cancel it here
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }
    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    cparams.fused_qsa_pool = true;
    cparams.auto_fqsa      = model.arch == LLM_ARCH_QWEN4EXP;

    // only the indexer models build this mask, skip the probe for the others
    // not under -sm tensor: the indexer may score a slice of the tokens per device, ggml_top_k_mask needs them all
    //   Hy4 Flash gathers the picks and masks without the score
    cparams.fused_top_k_mask = model.split_mode() != LLAMA_SPLIT_MODE_TENSOR || model.arch == LLM_ARCH_HY_V4_FLASH;
    cparams.auto_ftkm        = cparams.fused_top_k_mask && hparams.indexer_top_k > 0;
    cparams.n_tp_dev         = model.split_mode() == LLAMA_SPLIT_MODE_TENSOR ? model.get_split_state_ud.n_devices : 0;
    cparams.split_tensor     = model.split_mode() == LLAMA_SPLIT_MODE_TENSOR;

    // the qwen4exp PLE conv keeps its taps (ggml_mul + ggml_add per tap), nothing builds the direct depthwise conv: no probe
    cparams.fused_conv_2d_dw = false;
    cparams.auto_fcdw        = false;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    // an explicitly requested physical batch size is honored as-is - it is not clamped to n_batch,
    //   instead the logical batch grows to fit it: a logical batch is never smaller than the
    //   physical batches it is split into, so a larger n_ubatch would otherwise never be filled
    cparams.n_ubatch = params.n_ubatch == 0 ? cparams.n_batch : params.n_ubatch;

    if (cparams.n_ubatch > cparams.n_batch) {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) > n_batch (%u) - increasing n_batch to %u\n",
                __func__, cparams.n_ubatch, cparams.n_batch, cparams.n_ubatch);

        cparams.n_batch = cparams.n_ubatch;
    }

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload = params.op_offload;
    if (cparams.op_offload && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR &&
            !llm_arch_supports_sm_tensor_expert_offload(model.arch)) {
        LLAMA_LOG_INFO("%s: disabling op_offload, %s keeps its expert weights resident under SPLIT_MODE_TENSOR\n",
            __func__, llm_arch_name(model.arch));
        cparams.op_offload = false;
    }
    cparams.kv_unified     = params.kv_unified;
    cparams.kv_quantized   = ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v);

    // resolved for each reserve, see resolve_act_type()
    cparams.act_type_req = params.type_act;
    cparams.act_type     = GGML_TYPE_F32;

    // the Hy4 flash pools gather their members from a single KV stream
    if (model.arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__, llm_arch_name(model.arch));
        cparams.kv_unified = true;
    }

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;
    cparams.moe_cache_host_size = params.moe_cache_host_size;

    if (params.kv_offload_dir != nullptr && params.kv_offload_dir[0] != '\0') {
#if !defined(__linux__) && !defined(__APPLE__)
        throw std::runtime_error("kv_offload_dir is only supported on Linux and macOS");
#endif
        // the memory of the model decides which layers go to the file, see the check after create_memory
        cparams.kv_offload_dir = params.kv_offload_dir;
    }

    // resolved after flash attention, see resolve_fused_ops()
    {
        cparams.fused_kv_rows = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        if (!LLAMA_KV_ROWS_DISABLE) {
            // not under -sm tensor (meta does not split the rows) nor for qwen4exp (QSA reads the mask by cell) or nemochonk
            cparams.auto_fkvr = cparams.kv_unified && model.split_mode() != LLAMA_SPLIT_MODE_TENSOR &&
                                model.arch != LLM_ARCH_QWEN4EXP && model.arch != LLM_ARCH_NEMOCHONK;
        } else {
            LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            cparams.auto_fkvr = false;
        }
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    {
        const char * env = getenv("LLAMA_PREFILL_SKIP");
        const auto & hp  = model.hparams;
        if (env != nullptr && atoi(env) != 0) {
            if (hp.prefill_cut < 0) {
                LLAMA_LOG_WARN("%s: LLAMA_PREFILL_SKIP: this model cannot stop early, ignored\n", __func__);
            } else {
                prefill_skip = true;
                prefill_exact.assign(cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max, -1);
                prefill_cut_end.assign(prefill_exact.size(), -1);
                LLAMA_LOG_INFO("%s: prefill skip: rows %u+ positions before an exact position run layers 0-%d only\n",
                        __func__, hp.prefill_reach, hp.prefill_cut);
            }
        }
    }

    {
        const char * LLAMA_MOE_RANDOM_ROUTING = getenv("LLAMA_MOE_RANDOM_ROUTING");
        cparams.moe_random_routing = LLAMA_MOE_RANDOM_ROUTING ? (atoi(LLAMA_MOE_RANDOM_ROUTING) != 0) : false;

        if (cparams.moe_random_routing && hparams.n_expert > 0) {
            LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: rs_replay             = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        if (hparams.n_ctx_train_is_max) {
            throw std::runtime_error(format("n_ctx_seq (%u) > n_ctx_train (%u): this model has no data for later positions",
                    cparams.n_ctx_seq, hparams.n_ctx_train));
        }
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    {
        const int64_t max_nodes = graph_max_nodes();

        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);
        for (auto & res : gf_res_prev) {
            res = std::make_unique<llm_graph_result>(max_nodes);
        }
    }

    // page-sparse decode is only implemented and tested on CUDA, with all layers and the KV cache on the GPU
    if (const char * e = getenv("LLAMA_SPARSE_DECODE"); e && atoi(e) > 0 && !hparams.vocab_only) {
        const bool all_cuda = !model.devices.empty() && std::all_of(model.devices.begin(), model.devices.end(), [&](const llama_device & d) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d.dev);
            // the meta device of -sm tensor has no registry of its own, it splits over the GPUs
            if (reg == nullptr) {
                return model.split_mode() == LLAMA_SPLIT_MODE_TENSOR;
            }
            return strcmp(ggml_backend_reg_name(reg), "CUDA") == 0;
        });
        if (!all_cuda || !cparams.offload_kqv || model.n_gpu_layers() <= llama_model_n_layer_offload(&model)) {
            throw std::runtime_error("LLAMA_SPARSE_DECODE needs all layers and the KV cache on CUDA devices (CUDA build, -ngl 99, KV offload on)");
        }
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        // only for the shared KV: a draft that borrows the target head has its own Meta device under -sm tensor, a second one would be added here
        if (cparams.ctx_other && model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc(),
        };

        memory.reset(model.create_memory(params_mem, cparams));

        // LLAMA_GRAPH_RESHAPE=0 builds the graph of every ubatch for the n_kv it needs, see llama_graph_reshape_group
        if (memory) {
            const char * env = getenv("LLAMA_GRAPH_RESHAPE");
            memory->set_graph_reshape(env == nullptr || atoi(env) != 0);
        }

        // a model whose memory keeps no layer in the file does not support it (the draft heads may have none)
        if (!cparams.kv_offload_dir.empty() && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && params.ctx_other == nullptr &&
                (!memory || memory->n_layers_in_file() == 0)) {
            throw std::runtime_error(std::string("kv_offload_dir is not supported for ") + llm_arch_name(model.arch));
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > llama_model_n_layer_offload(&model) &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share, cparams.moe_cache_host_size);
        } else if (llama_moe_cache::required(model)) {
            throw std::runtime_error("the experts that are not in host memory need a MoE cache (moe_cache_size > 0)");
        }

        sched_reserve();

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }

    // registered last, so that a constructor that throws leaves no dangling child in the parent
    if (sched_child) {
        ctx_parent->ctx_children.push_back(this);
    }
}

llama_context::~llama_context() {
    // the destinations of an async state save may be gone already
    state_read_copies.clear();

    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    // the MoE cache reads its counters from the devices
    moe_cache.reset();

    // the children allocate their graphs in the compute buffers of this context, they must be freed first
    GGML_ASSERT(ctx_children.empty());

    if (sched_child) {
        auto & children = ctx_parent->ctx_children;
        children.erase(std::remove(children.begin(), children.end(), this), children.end());
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else if ((sched_child || !ctx_children.empty()) && size_act > size_exp) {
                // shared compute buffers also fit the graphs of the parent or child contexts
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, shared with the parent or child contexts, expectation %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

bool llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            // ACCEL devices run ops of the CPU layers
            const bool is_cpu_accel = device_fused && device_layer &&
                ggml_backend_dev_type(device_fused) == GGML_BACKEND_DEVICE_TYPE_ACCEL &&
                ggml_backend_dev_type(device_layer) == GGML_BACKEND_DEVICE_TYPE_CPU;

            if (device_fused != device_layer && !is_cpu_accel) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    bool fa_auto_disabled = false;
    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
        fa_auto_disabled = !cparams.flash_attn;
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        if (cparams.fused_kv_rows && cparams.kv_unified) {
            for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
                if (node.op == LLM_FUSED_OP_FLASH_ATTN) {
                    kv_rows_active = false;
                    break;
                }
                if (node.op == LLM_FUSED_OP_FLASH_ATTN_KV_ROWS) {
                    kv_rows_active = true;
                }
            }
        }
        cparams.auto_fkvr = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_fqsa) {
        LLAMA_LOG_INFO("%s: resolving fused QSA key pooling support:\n", func);
        resolve(llm_fused_op_qsa_pool_probe, cparams.fused_qsa_pool);
        cparams.auto_fqsa = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }

    if (cparams.auto_fcdw) {
        resolve(llm_fused_op_conv_2d_dw_probe, cparams.fused_conv_2d_dw);
        cparams.auto_fcdw = false;
    }

    return fa_auto_disabled;
}

void llama_context::resolve_act_type(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    cparams.act_type = GGML_TYPE_F32;

    if (cparams.act_type_req == GGML_TYPE_F32) {
        return;
    }

    const ggml_type act_type = cparams.act_type_req;

    std::string reason;
    std::set<ggml_backend_dev_t> devs;

    if (!llm_arch_supports_act_bf16(model.arch)) {
        reason = "the model architecture is not supported";
    } else if (loras && !loras->empty()) {
        reason = "LoRA adapters are not supported";
    } else if (cparams.cb_eval) {
        // eval callbacks (imatrix, cvector-generator) read the activations as F32
        reason = "eval callbacks are not supported";
    } else if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        reason = "the tensor split mode is not supported";
    } else if (!cparams.offload_kqv) {
        reason = "the KV cache must be offloaded";
    } else if (cparams.moe_cache_size > 0) {
        reason = "the MoE cache is not supported";
    } else {
        // the CPU backend accepts most ops with any type in supports_op, so the check below cannot test the layers on the CPU
        for (int il = 0; il <= (int) model.hparams.n_layer_all; ++il) {
            ggml_backend_dev_t dev = il < (int) model.hparams.n_layer_all ? model.dev_layer(il) : model.dev_output();
            if (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                reason = il < (int) model.hparams.n_layer_all ? "layer " + std::to_string(il) + " is on the CPU" : "the output layer is on the CPU";
                break;
            }
            devs.insert(dev);
        }
    }

    // every op of the prompt and token graphs that reads or writes the activation type must be supported by the device that runs it
    // the graphs are checked before they reach the scheduler, which aborts on an op that no backend supports
    if (reason.empty()) {
        // the device of a weight or KV tensor that a GPU uses in place, else nullptr
        auto buffer_dev = [](const ggml_tensor * t) -> ggml_backend_dev_t {
            t = t->view_src ? t->view_src : t;
            if (t->buffer == nullptr || llm_graph_buffer_cpu_only(t->buffer)) {
                return nullptr;
            }
            return ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
        };

        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        // the prompt graph with all sequences and with one, and the token graph
        std::vector<std::pair<uint32_t, uint32_t>> shapes = { { n_tokens, n_seqs }, { n_seqs, n_seqs } };
        if (n_seqs > 1) {
            shapes.push_back({ n_tokens, 1 });
        }

        cparams.act_type = act_type;

        // the backends check the result type of a matmul, but not always the types of the other ops
        // so at least one matmul must write the activation type
        bool mm_writes_act = false;

        for (const auto & [n_tokens_probe, n_seqs_probe] : shapes) {
            ggml_cgraph * gf = graph_build_reserve(n_tokens_probe, n_seqs_probe, std::min(n_tokens_probe, cparams.n_outputs_max), mctx);
            if (!gf) {
                throw std::runtime_error("failed to build graph for the activation type check");
            }

            for (int i = 0; i < ggml_graph_n_nodes(gf) && reason.empty(); ++i) {
                const ggml_tensor * node = ggml_graph_node(gf, i);

                bool uses_act_type = node->type == act_type;
                ggml_backend_dev_t dev_node = nullptr;
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    if (node->src[j] == nullptr) {
                        continue;
                    }
                    uses_act_type = uses_act_type || node->src[j]->type == act_type;
                    dev_node = dev_node ? dev_node : buffer_dev(node->src[j]);
                }
                if (!uses_act_type) {
                    continue;
                }

                // a matmul with weights in host memory must read and write F32, see llm_graph_f32_act()
                // build_lora_mm() and build_lora_mm_id() do this, this check catches the other matmuls
                const bool is_mm = node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID;
                const ggml_tensor * w = is_mm ? (node->src[0]->view_src ? node->src[0]->view_src : node->src[0]) : nullptr;
                if (w && w->buffer != nullptr && buffer_dev(w) == nullptr && (node->type == act_type || node->src[1]->type == act_type)) {
                    reason = format("the weights of %s (%s) are in host memory", ggml_op_desc(node), node->name);
                    break;
                }

                // a node with a weight or KV source runs on the device of that source, the others can run on any layer device
                ggml_backend_dev_t dev_bad = nullptr;
                if (dev_node) {
                    dev_bad = ggml_backend_dev_supports_op(dev_node, node) ? nullptr : dev_node;
                } else {
                    for (ggml_backend_dev_t dev : devs) {
                        if (!ggml_backend_dev_supports_op(dev, node)) {
                            dev_bad = dev;
                            break;
                        }
                    }
                }
                if (dev_bad) {
                    reason = format("%s (%s) is not supported on %s", ggml_op_desc(node), node->name, ggml_backend_dev_name(dev_bad));
                }
                mm_writes_act = mm_writes_act || (is_mm && node->type == act_type);
            }

            if (!reason.empty()) {
                break;
            }
        }

        if (reason.empty() && !mm_writes_act) {
            reason = format("no matmul writes a %s result", ggml_type_name(act_type));
        }

        cparams.act_type = GGML_TYPE_F32;
    }

    if (reason.empty()) {
        cparams.act_type = act_type;
    }

    // sched_reserve() runs again after setting changes, log only a new result
    const std::string msg = reason.empty() ?
        format("act_type = %s", ggml_type_name(act_type)) :
        format("act_type = %s is not used, %s - using f32", ggml_type_name(act_type), reason.c_str());
    if (msg != act_type_msg) {
        act_type_msg = msg;
        if (reason.empty()) {
            LLAMA_LOG_INFO("%s: %s\n", __func__, msg.c_str());
        } else {
            LLAMA_LOG_WARN("%s: %s\n", __func__, msg.c_str());
        }
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    if (sched && params.can_reuse(sched_params_cur)) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        return;
    }

    // a draft context becomes a child of its parent when its first scheduler is created
    llama_context * parent = sched == nullptr ? sched_shared_parent() : nullptr;

    // the children allocate their graphs in the compute buffers of this scheduler, and a child in the ones of its parent:
    // neither is replaced (the pipeline parallelism fallback and the expert lend replace a scheduler, neither runs with a child)
    GGML_ASSERT(!sched || (ctx_children.empty() && !sched_child));

    std::vector<ggml_backend_buffer_type_t> bufts = backend_buft;
    for (size_t i = 0; i < bufts.size(); ++i) {
        if (expert_lend_buft != nullptr && backend_ptrs[i] == expert_lend_backend) {
            bufts[i] = expert_lend_buft;
        }
    }

    ggml_backend_sched_t sched_next = parent != nullptr
        ? ggml_backend_sched_new_child(parent->sched.get(),
                backend_ptrs.data(), bufts.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload)
        : ggml_backend_sched_new(
                backend_ptrs.data(), bufts.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload);

    sched.reset(sched_next);

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);

    if (parent != nullptr) {
        sched_child = true;

        LLAMA_LOG_INFO("%s: sharing the compute buffers of the parent context\n", __func__);

        // the first reservation can grow the shared compute buffers
        sched_sync_family();
    }

    sched_params_cur = params;
}

std::vector<std::pair<ggml_backend_t, size_t>> llama_context::moe_cache_borrow_reserve(const llama_memory_context_i * mctx) {
    std::vector<std::pair<ggml_backend_t, size_t>> res;

    const std::vector<ggml_backend_t> backends = moe_cache->borrow_backends();
    if (backends.empty()) {
        return res;
    }

    // a decode step (one token per sequence) must be a small ubatch
    const uint32_t n_tokens = moe_cache->borrow_n_tokens();
    if (n_tokens == 0) {
        LLAMA_LOG_INFO("%s: the MoE cache does not use the compute buffer: every ubatch copies the host experts to the device\n", __func__);
        return res;
    }
    if (std::min(cparams.n_ctx, cparams.n_ubatch) <= n_tokens || cparams.n_seq_max > n_tokens) {
        LLAMA_LOG_INFO("%s: the MoE cache does not use the compute buffer: needs n_ubatch > %u and n_seq_max <= %u\n", __func__, n_tokens, n_tokens);
        return res;
    }

    // the buffers of the new scheduler are still empty, so this reserve gives the size that the small ubatches need
    // a ubatch of all the sequences works with a unified KV cache and with a stream per sequence, the size grows about linearly with its tokens
    const uint32_t n_seqs     = cparams.n_seq_max;
    const uint32_t n_measured = n_tokens/n_seqs*n_seqs;
    // without allocations, the reserve gives the sizes that the buffers would have
    std::vector<size_t> sizes(backend_ptrs.size(), 0);
    if (!graph_reserve(n_measured, n_seqs, std::min(n_measured, cparams.n_outputs_max), mctx, model.no_alloc(), model.no_alloc() ? sizes.data() : nullptr)) {
        LLAMA_LOG_WARN("%s: the MoE cache does not use the compute buffer: failed to reserve a small ubatch graph\n", __func__);
        return res;
    }
    for (ggml_backend_t backend : backends) {
        const size_t ib   = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend) - backend_ptrs.begin();
        const size_t size = model.no_alloc() ? sizes[ib] : ggml_backend_sched_get_buffer_size(sched.get(), backend);
        res.emplace_back(backend, (size_t) ((uint64_t) size*n_tokens/n_measured));
    }
    return res;
}

// what sched_shared_parent needs of each of the two contexts, and what --fit counts (llama_get_compute_shareable)
bool llama_context::sched_shareable() const {
    // LLAMA_SHARE_COMPUTE_BUFFERS=1 turns it on: the contexts then wait for each other at every decode
    {
        const char * env = getenv("LLAMA_SHARE_COMPUTE_BUFFERS");
        if (env == nullptr || atoi(env) == 0) {
            return false;
        }
    }

    // the meta backend (split mode tensor) keeps the per-device tensors of a graph in the compute buffer and recycles them
    // when it builds another graph, so every allocation in a shared buffer would force both contexts to rebuild their graphs
    if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        return false;
    }

    // the expert cache borrows this compute buffer
    if (expert_lend_buft != nullptr) {
        return false;
    }

    // also without allocations, where the MoE cache only tells what it would keep in the compute buffers
    if (moe_cache && moe_cache->borrow_size(nullptr) > 0) {
        return false;
    }

    // pipeline parallelism keeps several copies of the split inputs in flight
    return !cparams.pipeline_parallel;
}

// a context with a parent (the target of a draft context: MTP, DFlash, Eagle3, a draft model) never computes at the same
// time as it, so it can allocate its graphs in the compute buffers of the parent
llama_context * llama_context::sched_shared_parent() const {
    llama_context * parent = ctx_parent;
    if (parent == nullptr) {
        return nullptr;
    }

    // a draft graph can overwrite the experts that the parent keeps between decode steps
    if (parent->moe_cache && parent->moe_cache->borrow_active()) {
        LLAMA_LOG_INFO("%s: the MoE cache uses the parent compute buffers, not sharing them\n", __func__);
        return nullptr;
    }

    // opt-in, split mode tensor, expert lend, MoE borrow and pipeline parallelism: see sched_shareable
    if (!sched_shareable() || !parent->sched_shareable()) {
        return nullptr;
    }

    bool ok = parent->sched != nullptr && parent->backend_ptrs.size() == backend_ptrs.size();

    for (size_t i = 0; ok && i < backend_ptrs.size(); i++) {
        ok = ggml_backend_get_device(backend_ptrs[i]) == ggml_backend_get_device(parent->backend_ptrs[i]) &&
            backend_buft[i] == parent->backend_buft[i];
    }

    if (!ok) {
        LLAMA_LOG_INFO("%s: the parent context uses other backends, not sharing its compute buffers\n", __func__);
        return nullptr;
    }

    return parent;
}

void llama_context::sched_sync_family() {
    llama_context * root = sched_child ? ctx_parent : this;
    if (root != this) {
        ggml_backend_sched_synchronize(root->sched.get());
    }
    for (llama_context * child : root->ctx_children) {
        if (child != this) {
            ggml_backend_sched_synchronize(child->sched.get());
        }
    }
}

// GGML_SPARSE_EXPERTS=1: the down projections that the CPU computes behind a ReLU are laid out by input unit in host memory,
//   so that MUL_MAT_ID can skip the units that are 0 (ggml-unit-major.h). gf: the reserved graph of a single token
static void llama_sparse_experts_init(ggml_cgraph * gf) {
    static const bool enabled = getenv("GGML_SPARSE_EXPERTS") != nullptr && atoi(getenv("GGML_SPARSE_EXPERTS")) != 0;
    if (!enabled || ggml_backend_expert_cache_cap() > 0) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto * apply = reg ? (bool (*)(const ggml_tensor *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_unit_major_apply") : nullptr;
    if (apply == nullptr) {
        return;
    }

    const int64_t t_start_us = ggml_time_us();
    int    n_weights = 0;
    int    n_kept    = 0;
    size_t size      = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        const ggml_tensor * w = node->src[0];
        const ggml_tensor * x = node->src[1];
        if (x->op == GGML_OP_SQR) {
            x = x->src[0];
        }
        if (x->op != GGML_OP_UNARY || ggml_get_unary_op(x) != GGML_UNARY_OP_RELU || w->buffer == nullptr ||
                !ggml_backend_buffer_is_host(w->buffer) || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            continue;
        }
        if (apply(w)) {
            n_weights++;
            size += ggml_nbytes(w);
        } else {
            n_kept++;
        }
    }
    LLAMA_LOG_INFO("%s: %d expert weights (%.2f GiB) laid out by input unit in %.1f s, %d kept in rows\n", __func__,
            n_weights, size/1024.0/1024.0/1024.0, (ggml_time_us() - t_start_us)/1e6, n_kept);
}

void llama_context::sched_reserve() {
    // the contexts that share the compute buffers must be done with them, before this context uses or grows them
    sched_sync_family();

    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes();

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    gf_res_prev_active = nullptr;
    gf_slots_invalidate(true);

    {
        // LLAMA_GRAPH_SLOTS: unset or 1 - every context, 0 - off. With slots the graphs of the steps of a few tokens
        //   outlive the prompts between them: a server request rebuilt and re-split its one-token graph and the small
        //   ubatches of its prompt each time (~50 ms per request for the step, ~90 ms for a short prompt with -sm
        //   tensor), for a few MiB of compute buffers
        const char * env = getenv("LLAMA_GRAPH_SLOTS");
        gf_slots_max = env == nullptr || atoi(env) != 0 ? (uint32_t) gf_slots.size() : 0;
        // LLAMA_GRAPH_SLOTS_NOOUT=0: the prompt chunks without an output share the main graph
        const char * env_noout = getenv("LLAMA_GRAPH_SLOTS_NOOUT");
        gf_slots_noout_max = env_noout == nullptr || atoi(env_noout) != 0 ? gf_slots_max : 0;
        // LLAMA_GRAPH_SLOTS_PART=0: the ubatches that output some of their tokens share the slots of those that output all
        const char * env_part = getenv("LLAMA_GRAPH_SLOTS_PART");
        gf_slots_part_max = env_part == nullptr || atoi(env_part) != 0 ? gf_slots_max : 0;
        // LLAMA_GRAPH_SLOT_VARIANTS: graphs kept per token count (default 2, 1 - one, as before), see graph_slot
        const char * env_var = getenv("LLAMA_GRAPH_SLOT_VARIANTS");
        gf_slots_variants = (uint32_t) std::clamp(env_var ? atoi(env_var) : 2, 1, (int) GF_SLOT_VARIANTS_MAX);

        gf_slots_host_experts = false;
        for (const auto & layer : model.layers) {
            for (const ggml_tensor * w : { layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps, layer.ffn_gate_up_exps }) {
                gf_slots_host_experts = gf_slots_host_experts || (w && w->buffer && ggml_backend_buffer_is_host(w->buffer));
            }
        }
    }

    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();
    for (auto & res : gf_res_prev) {
        res->set_max_nodes(max_nodes);
        res->reset();
    }

    // with the MoE cache only the first reserve creates the scheduler (no pipeline parallelism), the later ones reuse it
    const bool sched_created = !sched;

    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });
    sched_cur = sched.get();

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    // the fused-op probes use F32 activations, the activation type is resolved after them
    // a fused op without a BF16 version on its device makes the whole context use F32, the op is not unfused
    cparams.act_type = GGML_TYPE_F32;

    // auto flash attention is resolved only in the first reserve, before anything is stored in the memory
    const bool fa_auto_disabled = resolve_fused_ops(mctx.get(), n_seqs);

    // the memory was created before auto flash attention was resolved, with V laid out for flash attention;
    // without it that layout costs a full V transpose per layer and token, so recreate the (still empty) memory
    if (fa_auto_disabled && memory) {
        LLAMA_LOG_INFO("%s: flash attention disabled, recreating the memory with transposed V\n", __func__);
        mctx.reset();
        memory.reset();
        memory.reset(model.create_memory(params_mem, cparams));
        {
            const char * env = getenv("LLAMA_GRAPH_RESHAPE");
            memory->set_graph_reshape(env == nullptr || atoi(env) != 0);
        }
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // only the recreate above uses the memory parameters
    params_mem.mem_other = nullptr;

    resolve_act_type(mctx.get(), n_seqs);

    // the device expert cache borrows the main compute buffer while the graph slots run: size it from the pp graph, then
    //   allocate it in the arena of the pools of the host expert weights (not the MTP layers, the main graph skips them)
    // a scheduler that shares its compute buffers is never replaced
    if (expert_lend_buft == nullptr && !sched_child && ctx_children.empty() && gf_slots_max > 0 && gf_slots_host_experts && !model.no_alloc() && !moe_cache &&
            !cparams.pipeline_parallel && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        std::vector<size_t> sizes(backend_ptrs.size(), 0);
        auto * gf = graph_reserve(n_tokens, n_seqs, std::min(n_tokens, cparams.n_outputs_max), mctx.get(), true, sizes.data());
        std::vector<ggml_tensor *> weights;
        for (uint32_t il = 0; gf != nullptr && il < model.hparams.n_layer() && il < model.layers.size(); ++il) {
            const auto & layer = model.layers[il];
            for (ggml_tensor * w : { layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps, layer.ffn_gate_up_exps }) {
                // scaled experts are never read from a pool
                if (w != nullptr && w->buffer != nullptr && ggml_backend_buffer_is_host(w->buffer) &&
                        model.w_scales.get(w) == nullptr && model.w_scales.get_input(w) == nullptr) {
                    weights.push_back(w);
                }
            }
        }
        for (size_t i = 0; !weights.empty() && expert_lend_buft == nullptr && i < backend_ptrs.size(); ++i) {
            expert_lend_buft = ggml_backend_meta_expert_lend_init(backend_buft[i], weights.data(), (int) weights.size(), sizes[i]);
            expert_lend_backend = expert_lend_buft != nullptr ? backend_ptrs[i] : nullptr;
        }
        if (expert_lend_buft != nullptr) {
            // create the scheduler again so that it takes the lent buffer type, a reuse would keep the old one
            sched.reset();
            sched_new({
                /*.max_nodes  =*/ max_nodes,
                /*.parallel   =*/ cparams.pipeline_parallel,
                /*.op_offload =*/ cparams.op_offload,
            });
            sched_cur = sched.get();
        }
    }

    // the MoE cache borrows the part of the compute buffer that only the large ubatches use
    // only the main decoder uses the borrowed layers
    // without allocations nothing is borrowed, the cache only tells what it would borrow (see llama_get_moe_cache_borrow_size)
    std::vector<std::pair<ggml_backend_t, size_t>> borrow_need;
    if (sched_created && !sched_child && moe_cache && memory && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training) {
        if (gf_slots_max > 0) {
            // the graph slots run the small ubatches in compute buffers of their own
            LLAMA_LOG_INFO("%s: the MoE cache does not use the compute buffer: the graph slots are on (LLAMA_GRAPH_SLOTS=0 turns them off)\n", __func__);
        } else {
            borrow_need = moe_cache_borrow_reserve(mctx.get());
        }
    }

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.no_alloc(), model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched_new({
                    /*.max_nodes  =*/ max_nodes,
                    /*.parallel   =*/ false,
                    /*.op_offload =*/ cparams.op_offload,
                });
                sched_cur = sched.get();
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
    }

    // the margin covers the small graphs that need more than the measured one, and the alignment and padding of the banks
    for (const auto & [backend, need] : borrow_need) {
        const size_t ib     = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend) - backend_ptrs.begin();
        const size_t have   = model.no_alloc() ? backend_buf_exp_size[ib] : ggml_backend_sched_get_buffer_size(sched.get(), backend);
        const size_t margin = need/4;
        LLAMA_LOG_INFO("%s: %s compute buffer = %.2f MiB, the small ubatches need %.2f MiB + %.2f MiB margin\n", __func__,
                ggml_backend_name(backend), have/1024.0/1024.0, need/1024.0/1024.0, margin/1024.0/1024.0);
        moe_cache->borrow(backend, have > need + margin ? have - need - margin : 0, model.no_alloc());
    }

    // fill the MoE cache after borrowing, before the first graph; no_alloc probes skip it
    if (sched_created && !sched_child && moe_cache && memory &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training && !model.no_alloc()) {
        moe_cache->warmup();
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.no_alloc());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;

        // only the copies of the meta backend know the layout
        const bool can_copy = cparams.split_tensor || !cparams.op_offload || model.n_devices() == 0;
        if (can_copy && !moe_cache && !model.no_alloc()) {
            llama_sparse_experts_init(gf);
        }
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.no_alloc());
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    // the copies of an async state save finish before the graph queued behind them
    state_read_async_wait();

    ggml_backend_sched_synchronize(sched.get());

    state_read_buf_old.clear();

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;

    outputs_synced = true;
}

void llama_context::synchronize_outputs() {
    if (!outputs_synced) {
        synchronize();
    }
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            res->reset();
        }
        gf_res_prev_active = nullptr;
        gf_slots_invalidate(false);

        // the update graphs (shift, copies) are built on the main scheduler
        sched_cur = sched.get();

        // the memory update graphs use the compute buffer without the MoE cache banks
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        std::vector<size_t> sizes_prev;
        for (ggml_backend_t backend : backend_ptrs) {
            sizes_prev.push_back(ggml_backend_sched_get_buffer_size(sched.get(), backend));
        }

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }

        // the memory module can raise its worst case with an update
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            const size_t size = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
            if (size > sizes_prev[i]) {
                backend_buf_exp_size[i] = size;
                LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                        ggml_backend_buft_name(backend_buft[i]), size / 1024.0 / 1024.0);
            }
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_raw_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            return nullptr;
        }

        const int64_t j = output_resolve_row(i);
        if ((size_t) j < logits_skipped.size() && logits_skipped[j]) {
            return nullptr;
        }
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception &) {
        return nullptr;
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_span(int32_t span) {
    auto it = embd_span.find(span);
    if (it == embd_span.end()) {
        return nullptr;
    }

    return it->second.data();
}

void llama_context::output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span) {
    ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_cur, t_embd_span);
    GGML_ASSERT(backend_embd != nullptr);

    const auto spans = llama_ubatch_get_spans(ubatch);
    GGML_ASSERT((int64_t) spans.size() <= t_embd_span->ne[1]);

    const size_t n_row = t_embd_span->ne[0];
    for (size_t s = 0; s < spans.size(); ++s) {
        auto & out = embd_span[spans[s].id];
        out.resize(n_row);
        ggml_backend_tensor_get_async(backend_embd, t_embd_span, out.data(), s*n_row*sizeof(float), n_row*sizeof(float));
    }
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_nextn();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        // no backend sampled logits for this row: llama_get_logits_ith returns the full vocab
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return model.vocab.n_tokens();
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_masked(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the reserved graphs output all tokens, a graph with fewer outputs fits in them
    cparams.embeddings_masked = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    const bool changed = cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked;

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    if (changed) {
        // these flags change the graph shape. Reserve now: the speculative init sets them after the server warmup, and a
        //   deferred reserve lands in the first request (~160 ms with -sm tensor)
        sched_need_reserve = true;
        sched_reserve();
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;
}

void llama_context::set_embeddings_layer_inp_block(bool enable) {
    LLAMA_LOG_DEBUG("%s: enable = %d\n", __func__, enable);

    cparams.embeddings_layer_inp_block = enable;
    sched_need_reserve = true;
}

bool llama_context::set_embeddings_layer_inp_attn(bool value) {
    // only the hyper-connection graphs have a block input that differs from the layer input
    if (value && model.arch != LLM_ARCH_QWEN4EXP) {
        return false;
    }

    set_embeddings_layer_inp_block(value);

    return true;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_prefill_exact(llama_seq_id seq_id, llama_pos pos) {
    if (prefill_skip && seq_id >= 0 && (size_t) seq_id < prefill_exact.size()) {
        prefill_exact[seq_id] = pos;
    }
}

bool llama_context::prefill_is_exact(llama_seq_id seq_id, llama_pos pos) const {
    if (!prefill_skip || seq_id < 0 || (size_t) seq_id >= prefill_cut_end.size() || prefill_cut_end[seq_id] < 0) {
        return true;
    }
    return (int64_t) pos >= (int64_t) prefill_cut_end[seq_id] + model.hparams.prefill_reach;
}

int32_t llama_context::prefill_cut_of(const llama_ubatch & ubatch, bool can_cut) const {
    if (!can_cut || n_outputs > 0 || ubatch.n_tokens == 0) {
        return -1;
    }

    const int64_t reach = model.hparams.prefill_reach;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.n_seq_id[i] != 1) {
            return -1;
        }
        const llama_seq_id s = ubatch.seq_id[i][0];
        if (s < 0 || (size_t) s >= prefill_exact.size() || prefill_exact[s] < 0) {
            return -1;
        }
        if ((int64_t) ubatch.pos[i] + reach >= (int64_t) prefill_exact[s]) {
            return -1;
        }
    }

    return model.hparams.prefill_cut;
}

ggml_backend_t llama_context::spec_device_backend() const {
    if (model.devices.size() != 1) {
        return nullptr;
    }
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == model.devices[0].dev) {
            return backend.get();
        }
    }
    return nullptr;
}

bool llama_context::set_spec_states_ring(int32_t n_tokens_max) {
    if (!spec_states || !spec_owner || spec_states->ring.size <= n_tokens_max) {
        return false;
    }
    spec_states->ring.n_tokens_max = std::max(0, n_tokens_max);
    return true;
}

int32_t llama_context::spec_state_row(int32_t i) const {
    if (!spec_states || !spec_owner || i < 0 || (size_t) i >= spec_states->ring.rows.size()) {
        return -1;
    }
    return spec_states->ring.rows[i];
}

int64_t llama_context::spec_states_batch() const {
    return spec_states && spec_owner ? spec_states->ring.n_batches : -1;
}

bool llama_context::spec_states_kept(int64_t batch) const {
    return spec_states && spec_owner && batch >= 0 && spec_states->ring.n_batches - batch < spec_states->ring.n_bank;
}

bool llama_context::spec_state_get(int32_t row, float * dst, bool async) {
    if (!spec_states || !spec_owner || !spec_states->t.h || row < 0 || row >= spec_states->t.h->ne[1]) {
        return false;
    }

    const size_t size = spec_states->t.h->nb[1];
    if (async && state_read_async({ { spec_states->t.h, (uint8_t *) dst, row*size, size } })) {
        return true;
    }
    synchronize();

    ggml_backend_tensor_get(spec_states->t.h, dst, row*size, size);

    return true;
}

bool llama_context::spec_layer_on_device(uint32_t il) const {
    return spec_states && spec_owner && il < spec_states->t.col.size() && spec_states->t.col[il] >= 0;
}

bool llama_context::set_spec_states_device(llama_context & dft) {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_SPEC_STATES_DEVICE");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled || spec_states || dft.spec_states) {
        return false;
    }

    ggml_backend_t backend_tgt = spec_device_backend();
    ggml_backend_t backend_dft = dft.spec_device_backend();
    if (backend_tgt == nullptr || backend_dft == nullptr) {
        LLAMA_LOG_INFO("%s: the target or the draft context has more than one device: the states go through the host\n", __func__);
        return false;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend_tgt);
    if (!ggml_backend_supports_buft(backend_dft, buft)) {
        LLAMA_LOG_INFO("%s: the draft device cannot read %s: the states go through the host\n", __func__, ggml_backend_buft_name(buft));
        return false;
    }

    auto states = std::make_shared<llama_spec_states>();

    states->written.reset(ggml_backend_event_new(ggml_backend_get_device(backend_tgt)));
    states->read   .reset(ggml_backend_event_new(ggml_backend_get_device(backend_dft)));
    if (!states->written || !states->read) {
        LLAMA_LOG_INFO("%s: no device events: the states go through the host\n", __func__);
        return false;
    }

    int32_t n_col = 0;
    states->t.col.assign(cparams.embeddings_layer_inp.size(), -1);
    for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il]) {
            states->t.col[il] = n_col++;
        }
    }
    const bool has_h = cparams.embeddings_nextn && !cparams.embeddings_nextn_masked;
    if (n_col == 0 && !has_h) {
        return false;
    }

    // a row per batch entry, kept until the next batch, then a ring for small batches (llama_spec_states_ring)
    // nextn rows are kept one batch longer: the first token of a batch pairs with the last row of the batch before it.
    //   Not the layer inputs, which are several times larger and have no such pair
    const int64_t n_ring = 256;
    const int64_t n_bank = n_col == 0 ? 2 : 1;
    const int64_t n_rows = n_bank*cparams.n_batch + n_ring;
    states->ring.base        = n_bank*cparams.n_batch;
    states->ring.size        = n_ring;
    states->ring.n_bank      = n_bank;
    states->ring.n_bank_rows = cparams.n_batch;
    states->t.ring           = &states->ring;

    ggml_init_params params = {
        /*.mem_size   =*/ 2*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    states->ctx.reset(ggml_init(params));
    if (n_col > 0) {
        states->t.feat = ggml_new_tensor_2d(states->ctx.get(), GGML_TYPE_F32, (int64_t) n_col*model.hparams.n_embd, n_rows);
        ggml_set_name(states->t.feat, "spec_states_feat");
    }
    if (has_h) {
        states->t.h = ggml_new_tensor_2d(states->ctx.get(), GGML_TYPE_F32, model.hparams.n_embd_nextn(), n_rows);
        ggml_set_name(states->t.h, "spec_states_h");
    }
    states->buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(states->ctx.get(), buft));
    if (!states->buf) {
        LLAMA_LOG_WARN("%s: failed to allocate the states: they go through the host\n", __func__);
        return false;
    }

    LLAMA_LOG_INFO("%s: %10s target states = %8.2f MiB (%d layer inputs%s, %" PRId64 " rows)\n", __func__,
            ggml_backend_buffer_name(states->buf.get()), ggml_backend_buffer_get_size(states->buf.get())/1024.0/1024.0,
            n_col, has_h ? ", nextn" : "", n_rows);

    synchronize();
    dft.synchronize();

    spec_states  = states;
    spec_owner   = true;
    spec_backend = backend_tgt;

    dft.spec_states  = states;
    dft.spec_owner   = false;
    dft.spec_backend = backend_dft;

    // the layer inputs leave the host output buffer
    if (n_col > 0 && buf_output) {
        buf_output.reset();
        output_reserve(n_seq_max());
    }

    // the target graphs write the states and no longer output the layer inputs, the draft graphs read them
    sched_need_reserve = true;
    sched_reserve();
    dft.sched_need_reserve = true;
    dft.sched_reserve();

    return true;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        samplers_changed();

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        const bool changed = sampling.samplers.erase(seq_id) > 0;
        if (changed) {
            samplers_changed();
        }

        return false;
    }

    sampling.samplers.erase(seq_id);

    samplers_changed();

    return true;
}

void llama_context::set_sampler_raw_logits(llama_seq_id seq_id, bool raw) {
    if (raw) {
        sampling.raw_logits.insert(seq_id);
    } else {
        sampling.raw_logits.erase(seq_id);
    }
}

// A backend sampler changes the graphs, not the buffers they need: rebuilding them is enough while they stay within
//   the node budget of the last reserve. A reserve takes ~0.8 s with -sm tensor and drops the graph slots, and a server
//   sets or clears the sampler of a slot for each request with a grammar or penalties, and for the one after it.
void llama_context::samplers_changed() {
    if (!sched_need_reserve && gf_res_reserve &&
            (int64_t) graph_max_nodes() <= gf_res_reserve->get_max_nodes()) {
        gf_res_prev_active = nullptr;
        gf_slots_invalidate(false);

        // the caller may free the old sampler and the next one land at its addresses: a graph a scheduler last built
        //   with the old one would then look the same and keep what the backends derived for the freed tensors
        ggml_backend_sched_renew_uids(sched.get());
        for (auto * slots : { &gf_slots, &gf_slots_noout, &gf_slots_part }) {
            for (auto & set : *slots) {
                for (auto & slot : set) {
                    if (slot.sched) {
                        ggml_backend_sched_renew_uids(slot.sched.get());
                    }
                }
            }
        }
        return;
    }

    sched_need_reserve = true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    bool slot_reusable = false;
    bool no_buffer     = false;
    graph_slot * slot = get_gf_slot(ubatch, mctx, gtype, slot_reusable);

    auto * res = process_ubatch_graph(ubatch, gtype, mctx, slot, slot_reusable, no_buffer, ret);
    if (slot != nullptr && no_buffer) {
        // the compute buffer of the main scheduler was reserved for every ubatch
        LLAMA_LOG_WARN("%s: no memory for the graph of %u tokens, using the main compute buffer (slower)\n", __func__, ubatch.n_tokens);
        ggml_backend_sched_synchronize(slot->sched.get());
        slot->sched.reset();
        gf_slots_retry_us = ggml_time_us() + 10'000'000;
        if (mctx) {
            // those of the graph that did not run
            std::vector<llama_graph_reshape_group> groups;
            mctx->take_graph_reshape(groups);
        }
        res = process_ubatch_graph(ubatch, gtype, mctx, nullptr, false, no_buffer, ret);
    }
    return res;
}

llm_graph_result * llama_context::process_ubatch_graph(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx,
        graph_slot * slot, bool slot_reusable, bool & no_buffer, ggml_status & ret) {
    no_buffer = false;

    if (expert_lend_buft != nullptr) {
        expert_lend_step(slot == nullptr);
    }

    sched_cur = slot ? slot->sched.get() : sched.get();

    auto * res = slot ? slot->res.get() : get_gf_res_prev();
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype);

    const bool res_active = slot ? slot->active : gf_res_prev_active == res;

    // the graph is no longer allocated if a context that shares the compute buffers reallocated them
    bool reused = !graph_reuse_disable && res_active && (slot_reusable || res->can_reuse(gparams)) && ggml_backend_sched_can_reuse(sched_cur);
    if (reused) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        // the n_kv may have moved
        if (!res->reshape_groups.empty() && graph_reshape(res) < 0) {
            reused = false;
        } else {
            n_reused++;
        }
    }
    for (int attempt = 0; !reused; attempt++) {
        if (slot) {
            slot->active = false;
        } else {
            gf_res_prev_active = nullptr;
        }
        res->reset();

        ggml_backend_sched_reset(sched_cur);
        ggml_backend_sched_set_eval_callback(sched_cur, cparams.cb_eval, cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        try {
            gf = model.build_graph(gparams);
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("%s: failed to build graph: %s\n", __func__, err.what());
            gf = nullptr;
        }

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        // the samplers were applied to this graph, their input tensors are in it now
        if (!res->t_sampled.empty()) {
            sampling.res = res;
        }

        if (!ggml_backend_sched_alloc_graph(sched_cur, gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            // a failed allocation can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
            if (moe_cache) {
                moe_cache->borrow_invalidate();
            }
            no_buffer = true;
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        // built for more n_kv than this ubatch needs: shrink it to that in place
        if (mctx) {
            mctx->take_graph_reshape(res->reshape_groups);
        }
        if (!res->reshape_groups.empty()) {
            if (attempt == 0) {
                graph_reshape_check(res);
            } else {
                res->reshape_ok = false; // runs at the size it was built for
            }
            if (graph_reshape(res) < 0) {
                // a backend could not follow: build it again, and the graphs of this context for their n_kv from now on
                memory->set_graph_reshape(false);
                GGML_ASSERT(attempt == 0);
                continue;
            }
        }

        if (slot) {
            slot->active = true;
        } else {
            gf_res_prev_active = res;
        }
        reused = true; // ends the loop
    }

    // the graph is ready, wait for the rows that were still being computed
    if (embd_fill != nullptr) {
        const auto fill = embd_fill;
        embd_fill = nullptr;
        if (!fill(embd_fill_data)) {
            LLAMA_LOG_ERROR("%s: failed to get the embeddings of the batch\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }
    }

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        // the previous graph may still read the device input
        if (ubatch.has_embd() && cparams.embeddings_input_dev) {
            ggml_backend_sched_synchronize(sched.get());
        }
        res->set_inputs(&ubatch);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    // the target states on the devices: a write waits for the draft graphs that read the last ones, a read for the write.
    //   The devices wait behind the input copies, so the host can queue the draft graph behind a target graph that runs
    if (spec_states) {
        if (res->spec_written && spec_states->read_pending) {
            ggml_backend_sched_set_wait_event(sched_cur, spec_backend, spec_states->read.get());
            spec_states->read_pending = false;
        }
        if (res->spec_read) {
            ggml_backend_sched_set_wait_event(sched_cur, spec_backend, spec_states->written.get());
        }
    }

    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    if (status == GGML_STATUS_SUCCESS && spec_states) {
        if (res->spec_written) {
            ggml_backend_event_record(spec_states->written.get(), spec_backend);
        }
        if (res->spec_read) {
            ggml_backend_event_record(spec_states->read.get(), spec_backend);
            spec_states->read_pending = true;
        }
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    // cleared on the way out too: a synchronize() inside (reserve, output buffer growth) must not count for the
    //   outputs this call enqueues after it
    outputs_synced = false;
    struct outputs_guard { bool & synced; ~outputs_guard() { synced = false; } } outputs_guard_{ outputs_synced };
    // the copies of an async state save queued before this call are done once it returns, after its graphs were launched
    struct state_read_guard { llama_context & ctx; ~state_read_guard() { ctx.state_read_async_wait(); } } state_read_guard_{ *this };

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    if (!cparams.embeddings_input_dev && batch_inp.has_device_embd()) {
        cparams.embeddings_input_dev = true;
        sched_need_reserve = true;
    }

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_spans_max = llm_graph_n_spans_max(cparams);
    if (balloc->get_n_spans() > n_spans_max) {
        LLAMA_LOG_ERROR("%s: too many spans, n_spans = %u > %u\n", __func__, balloc->get_n_spans(), n_spans_max);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    auto * t_embd_span = ubatch.span ? res->get_embd_span() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched_cur, t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_outputs*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd_span) {
        output_embd_spans(ubatch, t_embd_span);
    } else if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_cur, t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched_cur, t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_nextn();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if ((model.arch == LLM_ARCH_T5 || model.arch == LLM_ARCH_COHERE_ASR_V2) && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers,
        const std::set<llama_seq_id> & raw_logits) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler, or one that wants the raw
        //   logits too.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end() || raw_logits.count(seq_id) > 0) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

int llama_context::decode(const llama_batch_ext & batch_inp) {
    // cleared on the way out too: a synchronize() inside (reserve, output buffer growth) must not count for the
    //   outputs this call enqueues after it
    outputs_synced = false;
    struct outputs_guard { bool & synced; ~outputs_guard() { synced = false; } } outputs_guard_{ outputs_synced };
    // the copies of an async state save queued before this call are done once it returns, after its graphs were launched
    struct state_read_guard { llama_context & ctx; ~state_read_guard() { ctx.state_read_async_wait(); } } state_read_guard_{ *this };
    // the prefill hints hold for this call only
    struct prefill_exact_guard {
        std::vector<llama_pos> & v;
        ~prefill_exact_guard() { std::fill(v.begin(), v.end(), -1); }
    } prefill_exact_guard_{ prefill_exact };

    embd_fill      = batch_inp.fill;
    embd_fill_data = batch_inp.fill_data;
    struct embd_fill_guard { bool (*& fill)(void *); ~embd_fill_guard() { fill = nullptr; } } embd_fill_guard_{ embd_fill };

    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings && !cparams.embeddings_masked;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!cparams.embeddings_input_dev && batch_inp.has_device_embd()) {
        cparams.embeddings_input_dev = true;
        sched_need_reserve = true;
    }

    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    const bool sampled_ids = model.dspark_fuse && batch_inp.tokens.front().has_state;
    const bool sampled_probs = sampled_ids && batch_inp.state[batch_inp.tokens.front().state_off + hparams.n_embd] > 0;
    if (sampled_ids) {
        const auto & first = batch_inp.tokens.front();
        if (n_tokens_all != hparams.dflash_block_size || n_tokens_all > cparams.n_ubatch ||
                n_outputs_all == 0 || n_outputs_all >= n_tokens_all || first.seq_ids.size() != 1 ||
                (sampled_probs && (n_outputs_all + 1 > 2ULL*hparams.n_embd || n_vocab <= 1 || n_vocab > (1 << 23)))) {
            LLAMA_LOG_ERROR("%s: invalid Inkling2 draft block size or output count\n", __func__);
            return -1;
        }
        for (size_t i = 0; i < n_tokens_all; ++i) {
            const auto & row = batch_inp.tokens[i];
            if (row.seq_ids != first.seq_ids || row.id == LLAMA_TOKEN_NULL || row.has_embd ||
                    row.output != (i > 0 && i <= n_outputs_all)) {
                LLAMA_LOG_ERROR("%s: invalid Inkling2 draft block layout\n", __func__);
                return -1;
            }
        }
    }

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    // a cut ubatch makes no outputs, no hidden rows and no state other than the KV of the layers up to the cut
    const bool can_cut = prefill_skip && !cparams.embeddings && !cparams.embeddings_nextn && !sampled_ids &&
        !spec_states && !cparams.embeddings_layer_inp_block &&
        std::none_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool b) { return b; }) &&
        std::any_of(prefill_exact.begin(), prefill_exact.end(), [](llama_pos p) { return p >= 0; });

    if (n_tokens_all > cparams.n_batch) {
        LLAMA_LOG_ERROR("%s: n_tokens = %u exceeds n_batch = %u\n",
                __func__, n_tokens_all, cparams.n_batch);
        return -1;
    }

    const uint32_t n_spans_max = llm_graph_n_spans_max(cparams);
    if (balloc->get_n_spans() > n_spans_max) {
        LLAMA_LOG_ERROR("%s: too many spans, n_spans = %u > %u\n", __func__, balloc->get_n_spans(), n_spans_max);
        return -1;
    }

    // a span cannot be split over two ubatches
    if (output_all && balloc->has_spans() && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: a batch with spans is read in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens_all, cparams.n_ubatch);
        return -1;
    }

    if (!cparams.causal_attn && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: non-causal attention requires n_ubatch >= n_tokens (n_ubatch = %u, n_tokens = %u)\n",
                __func__, cparams.n_ubatch, n_tokens_all);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    if (spec_states && spec_owner) {
        spec_states->ring.new_batch = true;
    }

    sched_reserve();

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    llama_memory_context_ptr mctx;

    // LLAMA_SMALL_BATCH_UBATCH=<n>: a batch of at most LLAMA_SMALL_BATCH_MAX tokens (default 4*n) runs in ubatches of n
    //   tokens, whose graphs the slots keep; a short prompt (a chat turn) otherwise builds and allocates a graph of its own
    //   length every time. Off by default: other ubatch sizes change the rounding of the prompt's KV.
    static const uint32_t small_ubatch = [] {
        const char * env = getenv("LLAMA_SMALL_BATCH_UBATCH");
        return env ? (uint32_t) std::max(0, atoi(env)) : 0u;
    }();
    static const uint32_t small_batch_max = [] {
        const char * env = getenv("LLAMA_SMALL_BATCH_MAX");
        return env ? (uint32_t) std::max(0, atoi(env)) : 4*small_ubatch;
    }();
    uint32_t n_ubatch = cparams.n_ubatch;
    // non-causal and embedding batches stay in one ubatch
    if (small_ubatch > 0 && !embd_all && balloc->get_n_tokens() <= small_batch_max) {
        n_ubatch = std::min(n_ubatch, small_ubatch);
    }

    while (true) {
        mctx = memory->init_batch(*balloc, n_ubatch, embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all, sampled_ids, sampled_probs) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    logits_skipped.assign(n_outputs_all, 0);

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    do {
        const auto & ubatch = mctx->get_ubatch();

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        if (prefill_skip) {
            // a decode at p replaces whatever the sequence held from p on, cut rows included
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
                    const llama_seq_id s = ubatch.seq_id[i][k];
                    if (s >= 0 && (size_t) s < prefill_cut_end.size() && ubatch.pos[i] < prefill_cut_end[s]) {
                        prefill_cut_end[s] = ubatch.pos[i] > 0 ? ubatch.pos[i] : -1;
                    }
                }
            }

            ubatch_cut = prefill_cut_of(ubatch, can_cut);
            if (ubatch_cut >= 0) {
                for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                    const llama_seq_id s = ubatch.seq_id[i][0];
                    prefill_cut_end[s] = std::max(prefill_cut_end[s], ubatch.pos[i] + 1);
                }
                n_prefill_cut++;
                n_prefill_cut_rows += ubatch.n_tokens;
            } else if (n_prefill_cut_rows > 0) {
                LLAMA_LOG_INFO("%s: prefill skip: %u rows ran layers 0-%d only (%" PRIu64 " ubatches so far)\n",
                        __func__, n_prefill_cut_rows, model.hparams.prefill_cut, n_prefill_cut);
                n_prefill_cut_rows = 0;
            }
        }

        ggml_status status;

        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);

        ubatch_cut = -1;

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        auto * t_embd_span = cparams.embeddings && ubatch.span ? res->get_embd_span() : nullptr;

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers, sampling.raw_logits)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched_cur, t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
        } else if (n_outputs > 0) {
            std::fill(logits_skipped.begin() + n_outputs_prev, logits_skipped.begin() + n_outputs_prev + n_outputs, 1);
        }

        // extract embeddings
        if (embd.data && t_embd_span) {
            output_embd_spans(ubatch, t_embd_span);
        } else if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_cur, t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched_cur, t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_nextn();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers || sampled_ids) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched_cur);
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched_cur, &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched_cur, &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched_cur, &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
    } while (mctx->next());

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // Device embeddings can replace the worst-case graph reservation used for text prefill.
    if (batch_inp.has_device_embd()) {
        sched_need_reserve = true;
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs, bool sampled_ids, bool sampled_probs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    logits_skipped.clear(); // decode marks the rows it does not copy

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out   = hparams.n_embd_out();
    const auto n_embd_nextn = hparams.n_embd_nextn();

    bool has_logits     = !sampled_ids && (!cparams.embeddings || graph_has_logits);
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5 || model.arch == LLM_ARCH_COHERE_ASR_V2) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_nextn*n_outputs_max : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_nextn * n_batch;
    }

    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !spec_layer_on_device(il)) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (sampled_ids && !has_sampling) {
        backend_token_count = n_outputs_max;
        backend_float_count = sampled_probs ? n_vocab*n_outputs_max : 0;
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !spec_layer_on_device(il)) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.candidates_count.clear();
    }

    if (has_sampling || sampled_probs) {
        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);
        sampling.probs_count.assign(n_outputs_max, 0);
    } else {
        sampling.probs = {nullptr, 0};
        sampling.probs_count.clear();
    }
    if (has_sampling || sampled_ids) {
        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);
        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.sampled = {nullptr, 0};
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il] || spec_layer_on_device(il)) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched_cur, t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();
    const uint64_t n_embd_nextn = model.hparams.n_embd_nextn();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (std::max(i0, i1) < logits_skipped.size()) {
            std::swap(logits_skipped[i0], logits_skipped[i1]);
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_nextn; k++) {
                std::swap(embd_nextn.data[i0*n_embd_nextn + k], embd_nextn.data[i1*n_embd_nextn + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
        if (sampling.probs.has_data()) {
            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }
            std::swap(sampling.probs_count[i0], sampling.probs_count[i1]);
        }
        if (sampling.sampled.has_data()) {
            std::swap(sampling.sampled.data[i0], sampling.sampled.data[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_nextn; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_nextn + k], embd_nextn.data[j*n_embd_nextn + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes() const {
    // the nodes per tensor come from the model class (llama_model::graph_nodes_per_tensor): inkling2_loop runs its core
    //   layers once per pass from the weights of one, so it has more nodes per tensor than inkling2
    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    // page-sparse decode adds the page statistics and the page selection to every attention layer
    if (getenv("LLAMA_SPARSE_DECODE")) {
        res += 128u*model.hparams.n_layer();
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    // a quantized KV cache may rotate Q and K (K cache) and V and the attention output (V cache) of each layer,
    // 3 nodes per rotation plus the rotation matrices, which the per-tensor estimate above does not cover for
    // models with few tensors per layer (e.g. fused QKV)
    if (cparams.kv_quantized) {
        res += 16u*model.hparams.n_layer_all;
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    uint32_t n_sampling_total = 0;
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        n_sampling_total += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    // room for a small backend sampler per sequence (a top-k is a few nodes) whether one is set or not: setting one
    //   after the reserve then needs no new reserve, see samplers_changed
    res += std::max(n_sampling_total, 32u*cparams.n_seq_max);
    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llama_context::graph_slot * llama_context::get_gf_slot(const llama_ubatch & ubatch, const llama_memory_context_i * mctx,
        llm_graph_type gtype, bool & reusable) {
    reusable = false;
    const bool noout = n_outputs == 0;
    const bool part  = !noout && (uint32_t) n_outputs < ubatch.n_tokens && gf_slots_part_max > 0;
    if (ubatch.n_tokens == 0 || ubatch.n_tokens > (noout ? gf_slots_noout_max : part ? gf_slots_part_max : gf_slots_max)) {
        return nullptr;
    }
    // a ubatch the expert cache cannot gather puts a full-size copy of a host expert weight in its scheduler's compute
    //   buffer on every device (1.7 GB for DeepSeek-V4.1 IQ3_XXS); the main graph has that copy already, a slot would add
    //   one more. LLAMA_GRAPH_SLOTS_WIDE=1 gives these ubatches a slot again
    static const bool slots_wide = getenv("LLAMA_GRAPH_SLOTS_WIDE") != nullptr;
    const int expert_cache_cap = ggml_backend_expert_cache_cap();
    if (!slots_wide && gf_slots_host_experts && expert_cache_cap > 0 &&
            (int64_t) ubatch.n_tokens*model.hparams.n_expert_used() > expert_cache_cap) {
        return nullptr;
    }
    auto & set = (noout ? gf_slots_noout : part ? gf_slots_part : gf_slots)[ubatch.n_tokens - 1];

    // the last new slot got no memory for its compute buffer
    const bool no_new = ggml_time_us() < gf_slots_retry_us;

    graph_slot * pick = &set[0];
    if (gf_slots_variants > 1 && !graph_reuse_disable) {
        // the variant whose graph runs this ubatch, else one never built, else one with a stale graph, else the one used
        //   least recently
        graph_slot * fresh = nullptr;
        graph_slot * stale = nullptr;
        graph_slot * lru   = nullptr;
        pick = nullptr;
        for (uint32_t i = 0; i < gf_slots_variants && pick == nullptr; ++i) {
            graph_slot & v = set[i];
            if (!v.sched) {
                fresh = fresh ? fresh : &v;
            } else if (!v.active) {
                stale = stale ? stale : &v;
            } else {
                // graph_params reads the scheduler of the graph
                sched_cur = v.sched.get();
                if (v.res->can_reuse(graph_params(v.res.get(), ubatch, mctx, gtype))) {
                    pick = &v;
                    reusable = true;
                } else if (lru == nullptr || v.t_used < lru->t_used) {
                    lru = &v;
                }
            }
        }
        if (pick == nullptr) {
            pick = fresh && !no_new ? fresh : stale ? stale : lru ? lru : fresh;
        }
    }

    graph_slot & slot = *pick;
    if (!slot.sched) {
        if (no_new) {
            return nullptr;
        }
        const size_t max_nodes = gf_res_reserve->get_max_nodes();
        slot.sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, false, cparams.op_offload));
        ggml_backend_sched_set_copy_callback(slot.sched.get(), sched_copy_experts, this);
        slot.res.reset(new llm_graph_result(max_nodes));
        slot.active = false;
    }
    slot.t_used = ++gf_slots_clock;
    return &slot;
}

void llama_context::expert_lend_step(bool main_graph) {
    if (main_graph) {
        expert_lend_slots = 0;
        if (ggml_backend_meta_expert_lend_take(expert_lend_backend)) {
            expert_lend_delay = expert_lend_lent < 32 ? std::min(2*expert_lend_delay, 1024) : std::max(1, expert_lend_delay/2);
            // the cache wrote over the compute buffer: build the graph again, so that nothing reads what an input left there
            gf_res_prev_active = nullptr;
        }
        return;
    }
    if (++expert_lend_slots >= expert_lend_delay && ggml_backend_meta_expert_lend_give(expert_lend_backend)) {
        expert_lend_lent = 0;
    }
    expert_lend_lent++;
}

void llama_context::gf_slots_invalidate(bool free_slots) {
    for (auto * slots : { &gf_slots, &gf_slots_noout, &gf_slots_part }) {
        for (auto & set : *slots) {
            for (auto & slot : set) {
                slot.active = false;
                if (free_slots) {
                    slot.res.reset();
                    slot.sched.reset();
                }
            }
        }
    }
    if (free_slots) {
        sched_cur = sched.get();
    }
}

int llama_context::graph_reshape(llm_graph_result * res) {
    std::vector<ggml_tensor *> tensors;
    std::vector<int>           dims;
    std::vector<int64_t>       sizes;
    bool same = true;
    bool fits = true; // the graph covers the n_kv as it is, attending padding cells
    for (const auto & g : res->reshape_groups) {
        if (g.kv->get_n_kv_cur() % g.div != 0) {
            return -1;
        }
        const int64_t n_kv = g.kv->get_n_kv_cur()/g.div;
        for (const auto & [t, dim] : g.tensors) {
            tensors.push_back(t);
            dims.push_back(dim);
            sizes.push_back(n_kv);
            same = same && t->ne[dim] == n_kv;
            fits = fits && t->ne[dim] >= n_kv;
        }
    }
    if (same) {
        return 1;
    }
    if (!res->reshape_ok) {
        return fits ? 1 : -1;
    }
    const int64_t n_kv_before = tensors.front()->ne[dims.front()];
    const int r = ggml_backend_sched_reshape(sched_cur, (int) tensors.size(), tensors.data(), dims.data(), sizes.data());
    LLAMA_LOG_DEBUG("%s: n_kv %" PRId64 " -> %" PRId64 ": %d\n", __func__, n_kv_before, sizes.front(), r);
    if (r == 0) {
        // something reads them that cannot follow: this graph keeps its size, the next ones are built for their n_kv
        LLAMA_LOG_INFO("%s: the graph cannot follow the n_kv in place, graphs are built for it from now on\n", __func__);
        res->reshape_ok = false;
        memory->set_graph_reshape(false);
        return fits ? 1 : -1;
    }
    return r;
}

void llama_context::graph_reshape_check(llm_graph_result * res) {
    // an input sized by the n_kv that the cache did not record would keep the size the graph was built with
    std::unordered_set<const ggml_tensor *> roots;
    std::vector<int64_t> n_kv_built;
    for (const auto & g : res->reshape_groups) {
        for (const auto & [t, dim] : g.tensors) {
            roots.insert(t);
            n_kv_built.push_back(t->ne[dim]);
        }
    }
    const int n_nodes = ggml_graph_n_nodes(res->get_gf());
    for (int i = 0; res->reshape_ok && i < n_nodes; i++) {
        const ggml_tensor * node = ggml_graph_node(res->get_gf(), i);
        for (int s = 0; res->reshape_ok && s < GGML_MAX_SRC; s++) {
            const ggml_tensor * src = node->src[s];
            if (src == nullptr || src->op != GGML_OP_NONE || !(src->flags & GGML_TENSOR_FLAG_INPUT) || roots.count(src)) {
                continue;
            }
            for (int k = 0; k < GGML_MAX_DIMS; k++) {
                if (std::find(n_kv_built.begin(), n_kv_built.end(), src->ne[k]) != n_kv_built.end()) {
                    res->reshape_ok = false;
                }
            }
        }
    }
    if (!res->reshape_ok) {
        LLAMA_LOG_INFO("%s: an input of the graph is sized by the n_kv, graphs are built for it from now on\n", __func__);
        memory->set_graph_reshape(false);
    }
}

llm_graph_result * llama_context::get_gf_res_prev() {
    return gf_res_prev[n_outputs > 0].get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_build_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx) {
    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    this->n_outputs = save_n_outputs;

    return gf;
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    sched_cur = sched.get();
    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : gf_res_prev) {
        res->reset();
    }
    gf_res_prev_active = nullptr;
    // the slots keep their own schedulers, but a reserve means the graphs changed (samplers, adapters)
    gf_slots_invalidate(false);

    auto * gf = graph_build_reserve(n_tokens, n_seqs, n_outputs, mctx);

    if (!gf_res_reserve->t_sampled.empty()) {
        sampling.res = gf_res_reserve.get();
    }

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);

    // let devices preprocess the graph (e.g. remote devices prefetch supports_op results)
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto * graph_preprocess_fn = reg ? (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_graph_preprocess") : nullptr;
        if (graph_preprocess_fn) {
            graph_preprocess_fn(dev, gf);
        }
    }

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        // a failed reserve can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    return {
        /*.model       =*/ &model,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched_cur,
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.w_scales    =*/ &model.w_scales,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
        /*.res_sampling =*/ sampling.res,
        /*.spec_write  =*/ spec_states &&  spec_owner ? &spec_states->t : nullptr,
        /*.spec_read   =*/ spec_states && !spec_owner ? &spec_states->t : nullptr,
        /*.prefill_cut =*/ ubatch_cut,
    };
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    decltype(ggml_threadpool_pause) * pause_fn = nullptr;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
        pause_fn = (decltype(ggml_threadpool_pause) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause");
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    copy_experts.reset();

    auto status = ggml_backend_sched_graph_compute_async(sched_cur, gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // stop polling while the other backends wrap up
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(sched_cur) > 1) {
        pause_fn(tp);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    // Later loop passes can select different experts from the same device copy.
    // TODO: copy only the experts needed by each pass (see #32807 and #32809).
    // with n_copies > 1, the scheduler shares one device copy across splits, so later passes would miss experts
    if (lctx->model.arch == LLM_ARCH_INKLING2_LOOP || ggml_backend_sched_get_n_copies(lctx->sched.get()) > 1) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        }

        st.ids = ids;
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e && !lctx->moe_cache->upload_experts(backend, src, dst, next*expert_size, (e - next)*expert_size)) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0 && !(lctx->moe_cache && lctx->moe_cache->upload_experts(backend, src, dst, offset, size))) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
        }

        first = last + 1;
    }

    if (lctx->moe_cache) {
        lctx->moe_cache->flush_uploads(backend);
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        // Only name tensors that belong to the graph: those are either not allocated yet or live in a
        //   compute buffer. Anything else outlives the graph - a weight, or a memory module tensor handed
        //   out by get_r_l()/get_s_l() - and renaming it corrupts state that the rest of llama.cpp looks
        //   up by name, in particular the tensor parallelism split configuration.
        //   A view of such a tensor keeps its provenance in its name ("blk.0.ssm_a (reshaped)"), which is
        //   how that lookup still recognizes it, so follow the view chain to the tensor that owns the data.
        const ggml_tensor * root = cur;
        while (root->view_src != nullptr) {
            root = root->view_src;
        }
        const bool owned_by_graph = root->buffer == nullptr ||
            ggml_backend_buffer_get_usage(root->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE;
        if (owned_by_graph) {
            if (il >= 0) {
                ggml_format_name(cur, "%s-%d", name, il);
            } else {
                ggml_set_name(cur, name);
            }
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > llama_model_n_layer_offload(&model);
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched_cur, cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

// a block of state data and its 2-D copies
template <typename T>
struct llama_io_block {
    T * data;
    std::vector<llama_io_tensor_2d> parts;
};

// a range of a tensor as a staged copy: whole rows of a 2-D tensor can go in different chunks, unless it is split so
//   that one row is not a whole part on every device
static llama_context::state_copy llama_io_copy_range(ggml_tensor * t, size_t offset, size_t size, const uint8_t * data) {
    uint8_t * p = const_cast<uint8_t *>(data);
    const size_t row = t->nb[1];
    if (t->ne[2] == 1 && t->ne[3] == 1 && size > row && offset % row == 0 && size % row == 0) {
        ggml_tensor * st = nullptr;
        size_t offset_j = 0;
        size_t size_j   = 0;
        if (ggml_backend_meta_tensor_n_simple(t) == 0 || ggml_backend_meta_tensor_simple_range(t, offset, row, 0, &st, &offset_j, &size_j)) {
            return { t, offset, row, size/row, row, p, row };
        }
    }
    return { t, offset, size, 1, size, p, size };
}

template <typename T>
static void llama_io_copies_add(std::vector<llama_context::state_copy> & copies, const std::vector<llama_io_block<T>> & blocks) {
    for (const auto & block : blocks) {
        for (const auto & p : block.parts) {
            copies.push_back({ p.tensor, p.offset, p.size, p.n_rows, p.stride, const_cast<uint8_t *>(block.data) + p.data_offset, p.data_stride });
        }
    }
}

// size of the pinned staging per buffer type, see llama_context::state_stage
static constexpr size_t llama_state_stage_size = 16*1024*1024;

uint8_t * llama_context::state_stage(ggml_backend_buffer_type_t buft) {
    if (ggml_backend_buft_is_host(buft)) {
        return nullptr;
    }
    auto it = std::find_if(state_stage_bufs.begin(), state_stage_bufs.end(), [&](const auto & s) { return s.first == buft; });
    if (it == state_stage_bufs.end()) {
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        ggml_backend_buffer_type_t buft_host = dev != nullptr ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        state_stage_bufs.emplace_back(buft, buft_host != nullptr ? ggml_backend_buft_alloc_buffer(buft_host, llama_state_stage_size) : nullptr);
        it = std::prev(state_stage_bufs.end());
    }
    return it->second ? (uint8_t *) ggml_backend_buffer_get_base(it->second.get()) : nullptr;
}

// Run the 2-D copies of the blocks, one thread per buffer type: each copy waits for its own transfer, so the parts on
//   different devices run at the same time and the parts on one device run in order. Pageable 2-D copies of a few
//   hundred bytes per row are slow, so with ctx_stage a device moves whole runs of rows through pinned memory and its
//   thread spreads or gathers the rows on the host.
template <typename T, typename F>
static void llama_io_blocks_run(const std::vector<llama_io_block<T>> & blocks, llama_context * ctx_stage, F && copy) {
    std::vector<std::pair<ggml_backend_buffer_type_t, std::vector<std::pair<T *, const llama_io_tensor_2d *>>>> groups;
    size_t n_bytes = 0;
    for (const auto & block : blocks) {
        for (const auto & part : block.parts) {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(part.tensor->buffer);
            auto it = std::find_if(groups.begin(), groups.end(), [&](const auto & g) { return g.first == buft; });
            if (it == groups.end()) {
                groups.push_back({ buft, {} });
                it = std::prev(groups.end());
            }
            it->second.push_back({ block.data, &part });
            n_bytes += part.size*part.n_rows;
        }
    }

    std::vector<uint8_t *> stages(groups.size(), nullptr);
    if (ctx_stage != nullptr) {
        for (size_t i = 0; i < groups.size(); ++i) {
            stages[i] = ctx_stage->state_stage(groups[i].first);
        }
    }

    auto run = [&](size_t i) {
        for (const auto & [data, part] : groups[i].second) {
            copy(data + part->data_offset, *part, part->size <= llama_state_stage_size ? stages[i] : nullptr);
        }
    };

    if (groups.size() < 2 || n_bytes < 1024*1024) {
        for (size_t i = 0; i < groups.size(); ++i) {
            run(i);
        }
        return;
    }

    std::vector<std::thread> workers;
    for (size_t i = 1; i < groups.size(); ++i) {
        workers.emplace_back(run, i);
    }
    run(0);
    for (auto & w : workers) {
        w.join();
    }
}

static void llama_io_blocks_get(const std::vector<llama_io_block<uint8_t>> & blocks, llama_context * ctx_stage) {
    llama_io_blocks_run(blocks, ctx_stage, [](uint8_t * dst, const llama_io_tensor_2d & p, uint8_t * stage) {
        if (stage == nullptr) {
            ggml_backend_tensor_get_2d(p.tensor, dst, p.offset, p.size, p.n_rows, p.stride, p.data_stride);
            return;
        }
        const size_t n_stage = llama_state_stage_size/p.size;
        for (size_t r0 = 0; r0 < p.n_rows; r0 += n_stage) {
            const size_t n = std::min(n_stage, p.n_rows - r0);
            ggml_backend_tensor_get_2d(p.tensor, stage, p.offset + r0*p.stride, p.size, n, p.stride, p.size);
            for (size_t i = 0; i < n; ++i) {
                memcpy(dst + (r0 + i)*p.data_stride, stage + i*p.size, p.size);
            }
        }
    });
}

static void llama_io_blocks_set(const std::vector<llama_io_block<const uint8_t>> & blocks, llama_context * ctx_stage) {
    llama_io_blocks_run(blocks, ctx_stage, [](const uint8_t * src, const llama_io_tensor_2d & p, uint8_t * stage) {
        if (stage == nullptr) {
            ggml_backend_tensor_set_2d(p.tensor, src, p.offset, p.size, p.n_rows, p.stride, p.data_stride);
            return;
        }
        const size_t n_stage = llama_state_stage_size/p.size;
        for (size_t r0 = 0; r0 < p.n_rows; r0 += n_stage) {
            const size_t n = std::min(n_stage, p.n_rows - r0);
            for (size_t i = 0; i < n; ++i) {
                memcpy(stage + i*p.size, src + (r0 + i)*p.data_stride, p.size);
            }
            ggml_backend_tensor_set_2d(p.tensor, stage, p.offset + r0*p.stride, p.size, n, p.stride, p.size);
        }
    });
}

class llama_io_write_layout : public llama_io_write_i {
public:
    bool layout_only() const override { return true; }

    void write(const void * src, size_t size) override {
        const auto * bytes = static_cast<const uint8_t *>(src);
        for (size_t i = 0; i < size; ++i) {
            hash ^= bytes[i];
            hash *= 1099511628211ULL;
        }
        size_written += size;
    }

    void write_tensor(ggml_tensor *, size_t, size_t) override {}

    size_t n_bytes() override { return size_written; }

    uint64_t hash = 14695981039346656037ULL; // FNV-1a
    size_t size_written = 0;
};

uint64_t llama_state_seq_compat_id(const llama_context * ctx) {
    const auto & model   = ctx->get_model();
    const auto & cparams = ctx->get_cparams();

    llama_io_write_layout io;
    const auto add = [&io](const auto & value) {
        io.write(&value, sizeof(value));
    };

    add((uint32_t) LLAMA_STATE_SEQ_VERSION);
    add(model.arch);
    add(cparams.ctx_type);
    add(cparams.n_rs_seq);
    add(cparams.causal_attn);
    add(cparams.rope_freq_base);
    add(cparams.rope_freq_scale);

    for (uint32_t il = 0; il < model.layers.size(); ++il) {
        if (!model.hparams.has_rope(il)) {
            continue;
        }
        const auto rp = model.get_rope_params(cparams, il);
        add(il);
        add(rp.n_rot);
        add(rp.n_offs);
        add(rp.type);
        add(rp.n_ctx_orig);
        add(rp.freq_base);
        add(rp.freq_scale);
        add(rp.ext_factor);
        add(rp.attn_factor);
        add(rp.beta_fast);
        add(rp.beta_slow);
        io.write_string(rp.factors ? ggml_get_name(rp.factors) : "");
    }

    if (const auto * memory = ctx->get_memory()) {
        memory->state_write(io, 0);
    }
    return io.hash;
}

class llama_io_write_dummy : public llama_io_write_i {
public:
    // tensor_2d: the writer it sizes for takes 2-D copies
    llama_io_write_dummy(bool skip_tensors, bool tensor_2d) : skip_tensors(skip_tensors), tensor_2d(tensor_2d) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    bool has_tensor_2d() const override {
        return tensor_2d;
    }

    void write_tensor_2d(size_t size, const std::vector<llama_io_tensor_2d> & /* parts */) override {
        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;
    const bool tensor_2d;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    // with lctx (LLAMA_STATE_SEQ_FLAGS_ASYNC) the caller did not wait for the submitted work
    // ctx_stage: the context whose pinned staging the 2-D copies use
    llama_io_write_host(
            uint8_t * p, size_t len, llama_context * lctx = nullptr, llama_context * ctx_stage = nullptr) : ptr(p), base_ptr(p), buf_size(len), lctx(lctx), ctx_stage(ctx_stage) {}

    ~llama_io_write_host() {
        if (lctx != nullptr) {
            std::vector<llama_context::state_tensor_read> reads;
            reads.reserve(winfos.size());
            for (const auto & winfo : winfos) {
                reads.push_back({ winfo.tensor, base_ptr + winfo.data_offset, winfo.offset, winfo.size });
            }
            if (lctx->state_read_async(reads)) {
                return;
            }
            lctx->synchronize();
        }

        if (ctx_stage != nullptr) {
            std::vector<llama_context::state_copy> copies;
            for (const auto & winfo : winfos) {
                copies.push_back(llama_io_copy_range(winfo.tensor, winfo.offset, winfo.size, base_ptr + winfo.data_offset));
            }
            llama_io_copies_add(copies, blocks);
            if (ctx_stage->state_copy_staged(copies, true)) {
                return;
            }
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), winfos.size());

        llama_io_blocks_get(blocks, ctx_stage);
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    // the queued reads (lctx) take whole tensor ranges only
    bool has_tensor_2d() const override {
        return lctx == nullptr;
    }

    void write_tensor_2d(size_t size, const std::vector<llama_io_tensor_2d> & parts) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        blocks.push_back({ ptr, parts });

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    llama_context * lctx;
    llama_context * ctx_stage;

    std::vector<llama_io_block<uint8_t>> blocks;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len, llama_context * ctx_stage = nullptr) : ptr(p), base_ptr(p), buf_size(len), ctx_stage(ctx_stage) {}

    ~llama_io_read_host() {
        if (ctx_stage != nullptr) {
            std::vector<llama_context::state_copy> copies;
            for (const auto & rinfo : rinfos) {
                copies.push_back(llama_io_copy_range(rinfo.tensor, rinfo.offset, rinfo.size, base_ptr + rinfo.data_offset));
            }
            llama_io_copies_add(copies, blocks);
            if (ctx_stage->state_copy_staged(copies, false)) {
                return;
            }
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), rinfos.size());

        llama_io_blocks_set(blocks, ctx_stage);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    bool has_tensor_2d() const override {
        return true;
    }

    void read_tensor_2d(size_t size, const std::vector<llama_io_tensor_2d> & parts) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        blocks.push_back({ ptr, parts });

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
        blocks.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    llama_context * ctx_stage;

    std::vector<llama_io_block<const uint8_t>> blocks;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f, llama_context * ctx_stage = nullptr) : file(f), ctx_stage(ctx_stage) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    bool has_tensor_2d() const override {
        return true;
    }

    void write_tensor_2d(size_t size, const std::vector<llama_io_tensor_2d> & parts) override {
        temp_buffer.resize(size);
        llama_io_blocks_get({ { temp_buffer.data(), parts } }, ctx_stage);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    llama_context * ctx_stage;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f, llama_context * ctx_stage = nullptr) : file(f), ctx_stage(ctx_stage) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    bool has_tensor_2d() const override {
        return true;
    }

    void read_tensor_2d(size_t size, const std::vector<llama_io_tensor_2d> & parts) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        llama_io_blocks_set({ { temp_buffer.data(), parts } }, ctx_stage);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    llama_context * ctx_stage;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

// A tensor in a meta buffer is spread over several devices, and a fresh tensor allocated in the meta buffer
// type gets the meta backend's default layout - mirrored - rather than the source's. A snapshot taken there
// can only be filled through host memory (the layouts never line up for a device copy) and holds a full copy
// per device. Snapshot each device's piece in that device's own buffer type instead: the copy stays on the
// device and the storage is the size of the state. A range that is not one contiguous run per device (e.g.
// the transposed V cache) keeps the meta tensor and takes the slow path; write and read make this decision
// from the same inputs, so the per-buffer-type lists line up on both sides.
template <typename T>
static std::vector<T> llama_io_device_expand(const std::vector<T> & infos) {
    std::vector<T> res;
    res.reserve(infos.size());

    for (const auto & info : infos) {
        const size_t n_simple = ggml_backend_meta_tensor_n_simple(info.tensor);
        if (n_simple == 0) {
            res.push_back(info);
            continue;
        }

        std::vector<T> pieces;
        bool ok = true;
        for (size_t j = 0; j < n_simple && ok; ++j) {
            ggml_tensor * simple = nullptr;
            size_t offset_j = 0;
            size_t size_j   = 0;

            ok = ggml_backend_meta_tensor_simple_range(info.tensor, info.offset, info.size, j, &simple, &offset_j, &size_j);
            if (ok && size_j > 0) {
                T piece = info;
                piece.tensor = simple;
                piece.size   = size_j;
                piece.offset = offset_j;
                pieces.push_back(piece);
            }
        }

        if (!ok) {
            res.push_back(info);
            continue;
        }

        res.insert(res.end(), pieces.begin(), pieces.end());
    }

    return res;
}

// a view takes ne0 in elements, but a quantized type sizes one block, not one element
static int64_t llama_io_n_elements(const ggml_tensor * tensor, size_t size) {
    const size_t type_size = ggml_type_size(tensor->type);

    GGML_ASSERT(size % type_size == 0);

    return (int64_t) (size/type_size) * ggml_blck_size(tensor->type);
}

class llama_io_write_device : public llama_io_write_i {
public:
    // with lctx (LLAMA_STATE_SEQ_FLAGS_ASYNC) the caller did not wait for the submitted work
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs, llama_context * lctx = nullptr) : ptr(p), buf_size(len), mbufs(mbufs), lctx(lctx)  {
    }

    // on failure nothing is copied, and mbufs is incomplete
    bool commit() override {
        llama_memory_buffers mbufs_new;

        // the copies go behind the work on the tensors' backends, or they wait for that work
        bool async = lctx != nullptr;
        for (const auto & winfo : winfos) {
            async = async && winfo.backend != nullptr;
        }
        if (lctx != nullptr && !async) {
            lctx->synchronize();
        }

        const auto winfos_dev = llama_io_device_expand(winfos);
        std::map<ggml_backend_buffer_type_t, std::vector<ggml_backend_t>> backends_new;

        for (const auto & winfo : winfos_dev) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos_dev) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            const int64_t n = llama_io_n_elements(winfo.tensor, winfo.size);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
            backends_new[buft].push_back(winfo.backend);
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));
                    if (!mbuf_cur.buf) {
                        LLAMA_LOG_WARN("%s: failed to allocate '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                        return false;
                    }

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }
        }

        // start the copies only when all buffers are there
        for (const auto & [buft, backends_buft] : backends_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (async) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    ggml_backend_tensor_copy_async(backends_buft[i], backends_buft[i], mbuf_cur.org[i], mbuf_cur.cpy[i]);
                }
            } else {
                std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
                std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
            }
        }

        return true;
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for commit()
        winfos.push_back({tensor, ptr, size, offset, lctx != nullptr ? lctx->state_async_backend(tensor) : nullptr});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
        ggml_backend_t backend;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;

    llama_context * lctx;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        const auto rinfos_dev = llama_io_device_expand(rinfos);

        for (const auto & rinfo : rinfos_dev) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos_dev) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            const int64_t n = llama_io_n_elements(rinfo.tensor, rinfo.size);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(src_t->type == dst_t->type);

                const int64_t n_el = llama_io_n_elements(src_t, n_copy);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false, true);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size, nullptr, this);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size, this);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

void llama_context::state_seq_free_dev(llama_seq_id seq_id, uint32_t dev_slot) {
    // the copies of an async save can still be queued
    synchronize();

    mem_storage.erase({ seq_id, dev_slot });
}

ggml_backend_t llama_context::state_async_backend(const ggml_tensor * tensor) const {
    if (tensor->buffer == nullptr || ggml_backend_buffer_is_host(tensor->buffer)) {
        return nullptr;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(tensor->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == ggml_backend_buft_get_device(buft) && ggml_backend_supports_buft(backend.get(), buft)) {
            return backend.get();
        }
    }
    return nullptr;
}

// one thread faults in or copies only ~3-5 GB/s on some hosts: a large state goes over several, one per n_per_thread
// (an 800 MiB SWA checkpoint: fault-in 164 -> 43 ms, copy 126 -> 45 ms with 16 instead of 1 / 4 threads)
template <typename F>
static void llama_state_copy_parallel(size_t n_bytes, F && f, size_t n_per_thread = 16u << 20) {
    const int n_threads = (int) std::min<size_t>(16, n_bytes/n_per_thread + 1);

    std::vector<std::thread> workers;
    for (int ith = 1; ith < n_threads; ++ith) {
        workers.emplace_back([&f, n_bytes, n_threads, ith] { f(n_bytes*ith/n_threads, n_bytes*(ith + 1)/n_threads); });
    }
    f(0, n_bytes/n_threads);
    for (auto & w : workers) {
        w.join();
    }
}

bool llama_context::state_read_buf_reserve(ggml_backend_dev_t dev, size_t n_bytes) {
    const size_t n_cur = state_read_buf ? ggml_backend_buffer_get_size(state_read_buf.get()) : 0;
    if (n_cur >= n_bytes) {
        return true;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
    if (buft == nullptr) {
        return false;
    }
    // pinning costs ~0.3 ms per MiB (more once the OS runs out of zeroed pages): with a state that grows with its
    //   tokens (a prompt cache save), an exact fit would be pinned again for every slightly longer one
    // the alignment has to be a size_t: with 16u << 20 the mask of GGML_PAD cuts the size to 32 bits
    const size_t n_alloc = GGML_PAD(std::max(n_bytes + n_bytes/4, n_cur + n_cur/2), (size_t) 16 << 20);
    // freeing pinned memory waits for the device: the old buffer goes at the next synchronize()
    ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(buft, n_alloc));
    if (!buf) {
        buf.reset(ggml_backend_buft_alloc_buffer(buft, n_bytes));
    }
    if (!buf) {
        return false;
    }
    if (state_read_buf) {
        state_read_buf_old.push_back(std::move(state_read_buf));
    }
    state_read_buf = std::move(buf);
    return true;
}

bool llama_context::state_read_async(const std::vector<state_tensor_read> & reads) {
    std::vector<ggml_backend_t> used;
    size_t n_bytes = 0;
    for (const auto & r : reads) {
        if (r.size == 0) {
            continue;
        }
        ggml_backend_t backend = state_async_backend(r.tensor);
        if (backend == nullptr) {
            return false;
        }
        if (std::find(used.begin(), used.end(), backend) == used.end()) {
            used.push_back(backend);
        }
        n_bytes += GGML_PAD(r.size, 64);
    }
    if (used.empty()) {
        return true;
    }

    std::vector<ggml_backend_event_t> events;
    for (ggml_backend_t backend : used) {
        auto it = std::find_if(state_read_events.begin(), state_read_events.end(), [&](const auto & e) { return e.first == backend; });
        if (it == state_read_events.end()) {
            state_read_events.emplace_back(backend, ggml_backend_event_new(ggml_backend_get_device(backend)));
            it = std::prev(state_read_events.end());
        }
        if (!it->second) {
            return false;
        }
        events.push_back(it->second.get());
    }

    // these reads go behind the queued ones if the staging has room for both, else those are finished first
    size_t offs = 0;
    if (!state_read_copies.empty()) {
        offs = GGML_PAD(state_read_copies.back().offs + state_read_copies.back().size, 64);
        if (offs + n_bytes > ggml_backend_buffer_get_size(state_read_buf.get())) {
            state_read_async_wait();
            offs = 0;
        }
    }

    if (!state_read_buf_reserve(ggml_backend_get_device(used[0]), offs + n_bytes)) {
        return false;
    }

    uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(state_read_buf.get());
    for (const auto & r : reads) {
        if (r.size == 0) {
            continue;
        }
        ggml_backend_tensor_get_async(state_async_backend(r.tensor), r.tensor, base + offs, r.offset, r.size);
        state_read_copies.push_back({ r.dst, offs, r.size });
        offs += GGML_PAD(r.size, 64);
    }
    // an event that the queued reads also wait for is recorded again, behind both
    for (size_t i = 0; i < used.size(); ++i) {
        ggml_backend_event_record(events[i], used[i]);
        if (std::find(state_read_events_used.begin(), state_read_events_used.end(), events[i]) == state_read_events_used.end()) {
            state_read_events_used.push_back(events[i]);
        }
    }

    // fault the destination pages in now, while the devices work: on fresh memory that is a third of the copy
    size_t n_dst = 0;
    for (const auto & r : reads) {
        n_dst += r.size;
    }
    llama_state_copy_parallel(n_dst, [&](size_t lo, size_t hi) {
        size_t pos = 0;
        for (const auto & r : reads) {
            for (size_t i = std::max(lo, pos); i < std::min(hi, pos + r.size); i += 4096) {
                r.dst[i - pos] = 0;
            }
            pos += r.size;
        }
    });

    return true;
}

void llama_context::state_read_async_wait() {
    if (state_read_copies.empty()) {
        return;
    }
    for (ggml_backend_event_t event : state_read_events_used) {
        ggml_backend_event_synchronize(event);
    }

    const uint8_t * base = (const uint8_t *) ggml_backend_buffer_get_base(state_read_buf.get());

    size_t n_bytes = 0;
    for (const auto & c : state_read_copies) {
        n_bytes += c.size;
    }

    llama_state_copy_parallel(n_bytes, [&](size_t lo, size_t hi) {
        size_t pos = 0;
        for (const auto & c : state_read_copies) {
            const size_t a = std::max(lo, pos);
            const size_t b = std::min(hi, pos + c.size);
            if (a < b) {
                memcpy(c.dst + (a - pos), base + c.offs + (a - pos), b - a);
            }
            pos += c.size;
        }
    });

    state_read_copies.clear();
    state_read_events_used.clear();
}

// the staged copies move at most this much per chunk; the staging holds two chunks
static constexpr size_t llama_state_chunk_size = 128u << 20;

bool llama_context::state_copy_staged(const std::vector<state_copy> & copies, bool to_host) {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_STATE_COPY_STAGED");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled) {
        return false;
    }

    // the device parts of a split tensor have no backend in the context: they get one of their own device. Its
    //   stream is not ordered with the compute streams, which the waited copies do not need
    auto copy_backend = [&](const ggml_tensor * tensor) -> ggml_backend_t {
        if (ggml_backend_t backend = state_async_backend(tensor)) {
            return backend;
        }
        if (tensor->buffer == nullptr || ggml_backend_buffer_is_host(tensor->buffer)) {
            return nullptr;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
        for (const auto & b : state_copy_backends) {
            if (ggml_backend_get_device(b.get()) == dev) {
                return b.get();
            }
        }
        ggml_backend_t backend = dev != nullptr ? ggml_backend_dev_init(dev, nullptr) : nullptr;
        if (backend != nullptr) {
            state_copy_backends.emplace_back(backend);
        }
        return backend;
    };

    std::vector<ggml_backend_t> backends_cpy(copies.size(), nullptr);
    std::vector<ggml_backend_t> used;
    for (size_t i = 0; i < copies.size(); ++i) {
        const auto & c = copies[i];
        backends_cpy[i] = c.size*c.n_rows > 0 ? copy_backend(c.tensor) : nullptr;
        if (backends_cpy[i] != nullptr && std::find(used.begin(), used.end(), backends_cpy[i]) == used.end()) {
            used.push_back(backends_cpy[i]);
        }
    }

    // a restore writes the same host rows to each device that holds a copy of a KV head: the first copy stages them,
    //   the others take them from there
    std::vector<size_t> first(copies.size());
    std::vector<std::vector<size_t>> also(copies.size());
    for (size_t i = 0; i < copies.size(); ++i) {
        first[i] = i;
        if (to_host || i == 0 || backends_cpy[i - 1] == nullptr || backends_cpy[i] == nullptr) {
            continue;
        }
        const auto & a = copies[i - 1];
        const auto & b = copies[i];
        if (a.data == b.data && a.size == b.size && a.n_rows == b.n_rows && a.data_stride == b.data_stride) {
            first[i] = first[i - 1];
            also[first[i]].push_back(i);
        }
    }

    size_t n_bytes = 0;
    size_t row_max = 0;
    for (size_t i = 0; i < copies.size(); ++i) {
        const auto & c = copies[i];
        if (backends_cpy[i] != nullptr && first[i] == i) {
            n_bytes += GGML_PAD(c.size*c.n_rows, 256);
            row_max  = std::max(row_max, GGML_PAD(c.size, 256));
        }
    }
    if (n_bytes < (1u << 20)) {
        return false;
    }

    std::vector<ggml_backend_event_t> events[2];
    for (int s = 0; s < 2; ++s) {
        for (ggml_backend_t backend : used) {
            auto it = std::find_if(state_copy_events.begin(), state_copy_events.end(),
                    [&](const auto & e) { return std::get<0>(e) == backend && std::get<1>(e) == s; });
            if (it == state_copy_events.end()) {
                state_copy_events.emplace_back(backend, s, ggml_backend_event_new(ggml_backend_get_device(backend)));
                it = std::prev(state_copy_events.end());
            }
            if (!std::get<2>(*it)) {
                return false;
            }
            events[s].push_back(std::get<2>(*it).get());
        }
    }

    // the staging is shared with the async saves
    state_read_async_wait();
    if (!state_read_buf_reserve(ggml_backend_get_device(used[0]), std::min(std::max(n_bytes, 2*row_max), 2*llama_state_chunk_size))) {
        return false;
    }
    uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(state_read_buf.get());
    const size_t n_slot = std::min(llama_state_chunk_size, ggml_backend_buffer_get_size(state_read_buf.get())/2/256*256);

    // cut the copies into chunks of whole rows; a row larger than a chunk is copied directly
    struct piece {
        size_t i;
        size_t r0;
        size_t n;
        size_t offs;
    };
    std::vector<std::vector<piece>> chunks(1);
    std::vector<size_t> direct;
    size_t n_used = 0;
    for (size_t i = 0; i < copies.size(); ++i) {
        const auto & c = copies[i];
        if (c.size*c.n_rows == 0 || first[i] != i) {
            continue;
        }
        if (backends_cpy[i] == nullptr || c.size > n_slot) {
            direct.push_back(i);
            for (size_t j : also[i]) {
                direct.push_back(j);
            }
            continue;
        }
        for (size_t r = 0; r < c.n_rows;) {
            const size_t offs = GGML_PAD(n_used, 256);
            const size_t n    = offs < n_slot ? std::min(c.n_rows - r, (n_slot - offs)/c.size) : 0;
            if (n == 0) {
                chunks.emplace_back();
                n_used = 0;
                continue;
            }
            chunks.back().push_back({ i, r, n, offs });
            n_used = offs + n*c.size;
            r += n;
        }
    }

    auto transfer_one = [&](size_t i, const piece & p, uint8_t * stage) {
        const auto & c = copies[i];
        uint8_t * buf = stage + p.offs;
        const size_t offset = c.offset + p.r0*c.stride;
        if (p.n == 1 || c.stride == c.size) {
            if (to_host) {
                ggml_backend_tensor_get_async(backends_cpy[i], c.tensor, buf, offset, p.n*c.size);
            } else {
                ggml_backend_tensor_set_async(backends_cpy[i], c.tensor, buf, offset, p.n*c.size);
            }
        } else if (to_host) {
            ggml_backend_tensor_get_2d_async(backends_cpy[i], c.tensor, buf, offset, c.size, p.n, c.stride, c.size);
        } else {
            ggml_backend_tensor_set_2d_async(backends_cpy[i], c.tensor, buf, offset, c.size, p.n, c.stride, c.size);
        }
    };
    auto transfer = [&](const piece & p, uint8_t * stage) {
        transfer_one(p.i, p, stage);
        for (size_t j : also[p.i]) {
            transfer_one(j, p, stage);
        }
    };

    // the rows of a chunk sit back to back in the staging; the host side spreads or gathers them
    auto host_copy = [&](const std::vector<piece> & chunk, uint8_t * stage) {
        size_t n = 0;
        for (const auto & p : chunk) {
            n += p.n*copies[p.i].size;
        }
        llama_state_copy_parallel(n, [&](size_t lo, size_t hi) {
            size_t pos = 0;
            for (const auto & p : chunk) {
                const auto & c = copies[p.i];
                const size_t nb = p.n*c.size;
                if (lo < pos + nb && pos < hi) {
                    const size_t b = std::min(hi, pos + nb) - pos;
                    for (size_t a = std::max(lo, pos) - pos; a < b;) {
                        const size_t len = c.data_stride == c.size ? b - a : std::min(c.size - a % c.size, b - a);
                        uint8_t * h = c.data + (p.r0 + a/c.size)*c.data_stride + a % c.size;
                        if (to_host) {
                            memcpy(h, stage + p.offs + a, len);
                        } else {
                            memcpy(stage + p.offs + a, h, len);
                        }
                        a += len;
                    }
                }
                pos += nb;
            }
        }, 8u << 20);
    };

    auto record_half = [&](int s) {
        for (size_t j = 0; j < used.size(); ++j) {
            ggml_backend_event_record(events[s][j], used[j]);
        }
    };
    auto wait_half = [&](int s) {
        for (ggml_backend_event_t e : events[s]) {
            ggml_backend_event_synchronize(e);
        }
    };

    for (size_t k = 0; k < chunks.size(); ++k) {
        const int s = (int) (k % 2);
        uint8_t * stage = base + s*n_slot;
        if (to_host) {
            for (const auto & p : chunks[k]) {
                transfer(p, stage);
            }
            record_half(s);
            if (k > 0) {
                wait_half(1 - s);
                host_copy(chunks[k - 1], base + (1 - s)*n_slot);
            }
        } else {
            // the transfers of chunk k - 2 read this half
            if (k > 1) {
                wait_half(s);
            }
            host_copy(chunks[k], stage);
            for (const auto & p : chunks[k]) {
                transfer(p, stage);
            }
            record_half(s);
        }
    }
    const int s_last = (int) ((chunks.size() - 1) % 2);
    wait_half(s_last);
    if (to_host) {
        host_copy(chunks.back(), base + s_last*n_slot);
    } else if (chunks.size() > 1) {
        wait_half(1 - s_last);
    }

    for (size_t i : direct) {
        const auto & c = copies[i];
        const bool flat = c.stride == c.size && c.data_stride == c.size;
        if (to_host) {
            ggml_backend_tensor_get_2d(c.tensor, c.data, c.offset, flat ? c.size*c.n_rows : c.size, flat ? 1 : c.n_rows, c.stride, c.data_stride);
        } else {
            ggml_backend_tensor_set_2d(c.tensor, c.data, c.offset, flat ? c.size*c.n_rows : c.size, flat ? 1 : c.n_rows, c.stride, c.data_stride);
        }
    }

    return true;
}

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE, !(flags & (LLAMA_STATE_SEQ_FLAGS_ON_DEVICE | LLAMA_STATE_SEQ_FLAGS_ASYNC)));
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    llama_context * lctx_async = flags & LLAMA_STATE_SEQ_FLAGS_ASYNC ? this : nullptr;

    const bool     on_device = flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
    const uint32_t dev_slot  = flags >> LLAMA_STATE_SEQ_FLAGS_DEV_SLOT_SHIFT;

    std::unique_ptr<llama_io_write_i> io;
    if (on_device) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[{ seq_id, dev_slot }], lctx_async);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size, lctx_async, this);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        const size_t res = state_seq_write_data(*io, seq_id, flags);
        if (io->commit()) {
            return res;
        }
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
    }

    if (on_device) {
        // a restore must not find an incomplete state
        state_seq_free_dev(seq_id, dev_slot);
    }

    return 0;
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    // with ON_DEVICE the host io only reads the magic and the src seq_id, the device io below reads the rest
    std::unique_ptr<llama_io_read_i> io = std::make_unique<llama_io_read_host>(src, size,
            flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE ? nullptr : this);

    try {
        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            // read the magic and the src seq_id with the host io, then switch to the device io
            uint32_t magic_read;
            io->read(&magic_read, sizeof(magic_read));
            if (io_magic != magic_read) {
                throw std::runtime_error("wrong sequence state magic");
            }

            llama_seq_id seq_id_read;
            io->read(&seq_id_read, sizeof(seq_id_read));

            const uint32_t dev_slot = flags >> LLAMA_STATE_SEQ_FLAGS_DEV_SLOT_SHIFT;

            const auto it = mem_storage.find({ seq_id_read, dev_slot });
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("no device state stored for seq_id %d in slot %u", seq_id_read, dev_slot));
            }

            io = std::make_unique<llama_io_read_device>(src, size, it->second);
        }

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io(&file, this);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file, this);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file, this);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file, this);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    std::fill(prefill_cut_end.begin(), prefill_cut_end.end(), -1);

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    // a saved state was exact where it ends (see llama_prefill_is_exact)
    if (seq_id < 0) {
        std::fill(prefill_cut_end.begin(), prefill_cut_end.end(), -1);
    } else if ((size_t) seq_id < prefill_cut_end.size()) {
        prefill_cut_end[seq_id] = -1;
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else if (!sched_child) {
        // the compute buffers shared with the parent context are counted by the parent
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

llama_test_moe_cache_borrow_info llama_context::moe_cache_borrow_info(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_info(dev) : llama_test_moe_cache_borrow_info{};
}

llama_test_moe_cache_host_info llama_context::moe_cache_host_info() const {
    return moe_cache ? moe_cache->host_info() : llama_test_moe_cache_host_info{};
}

size_t llama_context::moe_cache_borrow_size(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_size(dev) : 0;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // training keeps F32 activations, set before the reserve below
    if (cparams.act_type_req != GGML_TYPE_F32) {
        LLAMA_LOG_WARN("%s: act_type = %s is not used, training is not supported - using f32\n", __func__, ggml_type_name(cparams.act_type_req));
        cparams.act_type_req = GGML_TYPE_F32;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + pos_batch;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos_ctx + pos_batch])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            sched_cur = sched.get();
            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            gf_slots_invalidate(false);
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.type_act                    =*/ GGML_TYPE_F32,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.moe_cache_host_size         =*/ 0,
        /*.kv_offload_dir              =*/ nullptr,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (model->is_parked()) {
        LLAMA_LOG_ERROR("%s: the model is parked, unpark it first (llama_model_unpark)\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM_LOOP ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_QWEN4EXP ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.type_act != GGML_TYPE_F32 && params.type_act != GGML_TYPE_BF16) {
        LLAMA_LOG_ERROR("%s: activation type %d is not supported, use f32 or bf16\n", __func__, (int) params.type_act);
        return nullptr;
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

bool llama_uses_kv_rows(const llama_context * ctx) {
    return ctx->uses_kv_rows();
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_embeddings_masked(llama_context * ctx, bool masked) {
    ctx->set_embeddings_masked(masked);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize_outputs();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_raw_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    return ctx->get_raw_logits_ith(i);
}

void llama_set_sampler_raw_logits(llama_context * ctx, llama_seq_id seq_id, bool raw) {
    ctx->set_sampler_raw_logits(seq_id, raw);
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize_outputs();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize_outputs();

    return ctx->get_embeddings_seq(seq_id);
}

uint32_t llama_n_spans_max(const llama_context * ctx) {
    return llm_graph_n_spans_max(ctx->get_cparams());
}

float * llama_get_embeddings_pool_span(llama_context * ctx, int32_t span) {
    ctx->synchronize();

    return ctx->get_embeddings_span(span);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_set_embeddings_layer_inp_attn(llama_context * ctx, bool value) {
    return ctx->set_embeddings_layer_inp_attn(value);
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_embeddings_layer_inp_block(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_block(value);
}

bool llama_set_spec_states_device(llama_context * ctx_tgt, llama_context * ctx_dft) {
    return ctx_tgt->set_spec_states_device(*ctx_dft);
}

// LLAMA_STATE_ASYNC=0 waits for the submitted work as before; the size has to follow, an async save stores other rows
static llama_state_seq_flags llama_state_seq_flags_eff(llama_state_seq_flags flags) {
    static const bool async_ok = [] {
        const char * env = getenv("LLAMA_STATE_ASYNC");
        return env == nullptr || atoi(env) != 0;
    }();
    return async_ok ? flags : flags & ~LLAMA_STATE_SEQ_FLAGS_ASYNC;
}

bool llama_spec_states_ring(llama_context * ctx_tgt, int32_t n_tokens_max) {
    return ctx_tgt->set_spec_states_ring(n_tokens_max);
}

int32_t llama_spec_state_row(llama_context * ctx_tgt, int32_t i) {
    return ctx_tgt->spec_state_row(i);
}

int64_t llama_spec_states_batch(llama_context * ctx_tgt) {
    return ctx_tgt->spec_states_batch();
}

bool llama_spec_states_kept(llama_context * ctx_tgt, int64_t batch) {
    return ctx_tgt->spec_states_kept(batch);
}

bool llama_spec_state_get(llama_context * ctx_tgt, int32_t row, float * dst, llama_state_seq_flags flags) {
    return ctx_tgt->spec_state_get(row, dst, llama_state_seq_flags_eff(flags) & LLAMA_STATE_SEQ_FLAGS_ASYNC);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

void llama_set_prefill_exact(llama_context * ctx, llama_seq_id seq_id, llama_pos pos) {
    ctx->set_prefill_exact(seq_id, pos);
}

bool llama_prefill_is_exact(const llama_context * ctx, llama_seq_id seq_id, llama_pos pos) {
    return ctx->prefill_is_exact(seq_id, pos);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize_outputs();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize_outputs();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_outputs();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_seq_rs_view(
        llama_memory_t mem,
          llama_seq_id seq_id,
               int32_t n_back) {
    if (!mem) {
        return false;
    }

    return mem->seq_rs_view(seq_id, n_back);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, llama_state_seq_flags_eff(flags));
}

void llama_state_seq_free_dev(llama_context * ctx, llama_seq_id seq_id, uint32_t dev_slot) {
    ctx->state_seq_free_dev(seq_id, dev_slot);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    flags = llama_state_seq_flags_eff(flags);

    // an async save waits only when it cannot queue its copies
    if (!(flags & LLAMA_STATE_SEQ_FLAGS_ASYNC)) {
        ctx->synchronize();
    }

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    if (!batch_compat) {
        batch_compat = std::make_unique<llama_batch_ext>(this);
    }
    batch_compat->clear();
    llama_batch_compat::init(*batch_compat, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*batch_compat);
}

int llama_context::decode(const llama_batch & batch_inp) {
    if (!batch_compat) {
        batch_compat = std::make_unique<llama_batch_ext>(this);
    }
    batch_compat->clear();
    llama_batch_compat::init(*batch_compat, batch_inp);
    return decode(*batch_compat);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_info(dev);
}

llama_test_moe_cache_host_info llama_test_get_moe_cache_host_info(const struct llama_context * ctx) {
    return ctx->moe_cache_host_info();
}

size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_size(dev);
}

bool llama_get_compute_shareable(const struct llama_context * ctx) {
    return ctx->sched_shareable();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}
