#include "models.h"

void llama_model_quokka::load_arch_hparams(llama_model_loader & ml) {
    llama_model_qwen35::load_arch_hparams(ml);
    ml.get_key(LLM_KV_RELAY_AFTER_LAYER, relay_after_layer);
    if (relay_after_layer + 1 >= hparams.n_layer()) {
        throw std::runtime_error(format("quokka: relay_after_layer %u out of range for %u layers", relay_after_layer, hparams.n_layer()));
    }
    if (hparams.n_layer() == 96 && hparams.n_embd == 5120) {
        type = LLM_TYPE_40B;
    }
}

void llama_model_quokka::load_arch_tensors(llama_model_loader & ml) {
    llama_model_qwen35::load_arch_tensors(ml);
    LLAMA_LOAD_LOCALS;

    auto & layer = layers[relay_after_layer];
    layer.relay   = create_tensor(tn(LLM_TENSOR_RELAY, "weight"), { n_embd, n_embd }, 0);
    layer.relay_b = create_tensor(tn(LLM_TENSOR_RELAY, "bias"),   { n_embd },         0);
}
