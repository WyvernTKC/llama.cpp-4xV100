#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// TODO: remove this soon when mtmd moves into libllama
// copy n_tokens rows from a contiguous F32 tensor [n_embd, n_rows], starting at offset
// src must be ready to read and can be freed on return. Set positions separately
// returns the first batch index, a llama_batch_ext_add() error code or -4 (allocation failed)
LLAMA_API int32_t llama_batch_ext_add_embd_tensor(
        llama_batch_ext * batch,
        llama_seq_id seq_id,
        const ggml_tensor * src,
        int32_t offset,
        int32_t n_tokens);

// the same for rows that are not computed yet, so that llama_process() can build its graph meanwhile:
// - add the rows (returns the first batch index or an error code) and set their positions
// - fill() is called once by the next llama_process(), after the graph of its first ubatch is built. It writes the rows with
//   llama_batch_ext_set_embd_rows(), first is a batch index. If it returns false, llama_process() fails
LLAMA_API int32_t llama_batch_ext_add_embd_later(
        llama_batch_ext * batch,
        llama_seq_id seq_id,
        int32_t n_tokens);

LLAMA_API bool llama_batch_ext_set_embd_rows(
        llama_batch_ext * batch,
        int32_t first,
        const ggml_tensor * src,
        int32_t offset,
        int32_t n_tokens);

typedef bool (*llama_batch_ext_fill)(void * user_data);

LLAMA_API void llama_batch_ext_set_fill(
        llama_batch_ext * batch,
        llama_batch_ext_fill fill,
        void * user_data);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

LLAMA_API bool llama_uses_kv_rows(const struct llama_context * ctx);

// Make the layer inputs enabled with llama_set_embeddings_layer_inp() read the input of the layer's attention
// instead of the layer input. Returns false if the model has no such tap (only hyper-connection models do).
LLAMA_API bool llama_set_embeddings_layer_inp_attn(struct llama_context * ctx, bool value);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// The type that target_bpw_type() uses for this tensor
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API ggml_type llama_quant_get_fallback_type(const ggml_tensor * tensor, ggml_type type);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
    size_t model_lazy = 0; // part of mb.model that is read on demand from the mapped file and not loaded (host only)
    size_t moe_host_experts = 0; // see llama_model_moe_cache_host_experts_size (host only)
    uint32_t moe_borrow_n_tokens = 0; // see llama_model_moe_cache_borrow_n_tokens (devices only)
    size_t moe_borrow = 0; // see llama_get_moe_cache_borrow_size (devices only)
    bool compute_shareable = false; // see llama_get_compute_shareable
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

// Number of weight layers for device placement, including NextN and excluding extra KV slots.
LLAMA_API uint32_t llama_model_n_layer_offload(const struct llama_model * model);

// bytes of the host tensors that are read on demand from the mapped file (--lazy-mode), whatever the load mode
LLAMA_API size_t llama_model_lazy_size(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// RAM that the system can give without swapping: MemAvailable, or less under a cgroup memory limit, 0 if unknown
LLAMA_API size_t llama_get_memory_available();

// bytes of the host experts that a MoE cache of the model would cache: those of the layers that keep all of their experts in CPU memory
// and are assigned to a GPU, once for layers that share their experts, with their scales
LLAMA_API size_t llama_model_moe_cache_host_experts_size(const struct llama_model * model);

// the ubatches of up to this many tokens leave the compute buffer of dev to the MoE cache of the model, which keeps experts in it until a larger ubatch runs
// 0 if dev does not lend its compute buffer
LLAMA_API uint32_t llama_model_moe_cache_borrow_n_tokens(const struct llama_model * model, ggml_backend_dev_t dev);

// size of the experts that the MoE cache of the context keeps in the compute buffer of dev while only small ubatches run, 0 if none
// for a model that is loaded without allocations: of those that it would keep there
LLAMA_API size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev);

// whether the context and one that is paired with it (llama_context_params::ctx_other) on the same devices use the same compute buffers
// e.g. a draft context and its target; only with LLAMA_SHARE_COMPUTE_BUFFERS=1, and never under split mode tensor, with pipeline
// parallelism, or when the MoE cache or the device expert cache keeps experts in them
LLAMA_API bool llama_get_compute_shareable(const struct llama_context * ctx);

// the MoE cache layers that a device keeps in its compute buffer while only small ubatches run
// Useful for testing purposes.
struct llama_test_moe_cache_borrow_info {
    int32_t  n_layers; // 0 if none
    uint32_t n_tokens; // the ubatches of up to this many tokens keep them
    int64_t  n_fill;   // times they were filled
};

LLAMA_API llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev);

struct llama_test_moe_cache_host_info {
    int64_t n_slots;       // slots of the host tier, 0 if none
    size_t  device_misses; // experts uploaded by the lookups on the host
    size_t  hits;          // of those, served by the host tier
    size_t  misses;        // of those, read into the host tier
    size_t  fallback;      // of those, read without the host tier
    size_t  large_hits;    // expert tensors that large batches uploaded from the host tier
    size_t  large_misses;  // and from the model files
};

LLAMA_API llama_test_moe_cache_host_info llama_test_get_moe_cache_host_info(const struct llama_context * ctx);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// sequence state layout and RoPE settings, independent of the tokens in the context
// callers must also check the model weights and adapters
LLAMA_API uint64_t llama_state_seq_compat_id(const llama_context * ctx);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// span id of an entry, 0 (default) = no span
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span
LLAMA_API bool llama_batch_ext_set_pool_span(struct llama_batch_ext * batch, int32_t idx, int32_t span);

// Add an entry whose embedding row is the concatenation of n_parts rows of n_part floats (e.g. the extract layers of a
// DFlash target), each copied into the batch once. Returns the batch index or the llama_batch_ext_add_embd() errors.
LLAMA_API int32_t llama_batch_ext_add_embd_parts(struct llama_batch_ext * batch, llama_seq_id seq_id,
        const float * const * parts, size_t n_parts, size_t n_part);

// The state of the entry at idx is row `row` of the target states this context reads on the devices (see
//   llama_set_spec_states_device): the MTP hidden state, or the DFlash target features of an entry without token or embd
LLAMA_API bool llama_batch_ext_set_state_row(struct llama_batch_ext * batch, int32_t idx, int32_t row);

// Add an entry with only a state row (no token, no embedding). Returns the batch index or a negative error.
LLAMA_API int32_t llama_batch_ext_add_state_row(struct llama_batch_ext * batch, llama_seq_id seq_id, int32_t row);

// Keep the target states that ctx_dft reads (the extracted layer inputs and the unmasked nextn embeddings) on the devices:
//   the graphs of ctx_tgt write the row of every batch entry, at its batch index, to a buffer on its devices, the graphs
//   of ctx_dft read the rows of llama_batch_ext_set_state_row, and device events order the two. Call after the extraction
//   flags are set. False (the host copies stay) when the devices cannot: not one device per context, no events.
//   LLAMA_SPEC_STATES_DEVICE=0 keeps the host copies.
LLAMA_API bool llama_set_spec_states_device(struct llama_context * ctx_tgt, struct llama_context * ctx_dft);

// With the target states on the devices: batches of ctx_tgt with at most n_tokens_max entries (0: none) write their rows
//   to a ring after the batch rows instead of at their batch indexes, so a reader can name them several batches later
//   (llama_spec_state_row). The ring holds 256 rows: name them before they are overwritten. False without device states.
LLAMA_API bool llama_spec_states_ring(struct llama_context * ctx_tgt, int32_t n_tokens_max);

// The target states row entry i of the last batch of ctx_tgt was written to, -1 if none
LLAMA_API int32_t llama_spec_state_row(struct llama_context * ctx_tgt, int32_t i);

// The number of the last batch of ctx_tgt that wrote target states, -1 without device states
LLAMA_API int64_t llama_spec_states_batch(struct llama_context * ctx_tgt);

// Whether the rows of that batch are still there (not for ring rows). With only nextn embeddings they stay until the
//   second batch after it, with layer inputs until the next one
LLAMA_API bool llama_spec_states_kept(struct llama_context * ctx_tgt, int64_t batch);

// Read the nextn embedding in a target states row to the host (n_embd_nextn floats). Waits for ctx_tgt, except with
//   LLAMA_STATE_SEQ_FLAGS_ASYNC: then dst is complete when llama_state_seq_get_data_ext with that flag says
LLAMA_API bool llama_spec_state_get(struct llama_context * ctx_tgt, int32_t row, float * dst, llama_state_seq_flags flags);

// role of a span, read by a decision head (clef, vllm-decision2)
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// An option belongs to the last question before it
enum llama_pool_span_type {
    LLAMA_POOL_SPAN_TYPE_DEFAULT                  = 0, // pooled with the context pooling type
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL   = 1, // text of a question
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE  = 3,
    LLAMA_POOL_SPAN_TYPE_DECISION_OPTION          = 4, // text of an option
};
LLAMA_API bool llama_batch_ext_set_pool_span_type(struct llama_batch_ext * batch, int32_t span, enum llama_pool_span_type type);

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head
LLAMA_API float * llama_get_embeddings_pool_span(struct llama_context * ctx, int32_t span);

// max spans accepted in one ubatch: 64 when pooling, 1024 for decision heads
LLAMA_API uint32_t llama_n_spans_max(const struct llama_context * ctx);

// max number of spans pooled in one batch
#define LLAMA_MAX_POOL_SPANS 64

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers
LLAMA_API bool llama_batch_ext_set_attn_scope(struct llama_batch_ext * batch, int32_t idx, int32_t scope);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// With a sampler attached to seq_id (llama_set_sampler), also copy the raw logits of its outputs to the host, as
//   without one. The sampling graph stays the same: a backend top-k ahead of a CPU chain keeps its cut, and the
//   CPU chain can read the whole vocab when it needs it (a lazy grammar that has triggered).
LLAMA_API void llama_set_sampler_raw_logits(struct llama_context * ctx, llama_seq_id seq_id, bool raw);

// The raw logits of output i (as llama_get_logits_ith without a sampler), NULL when the last decode did not copy
//   them: a sampler attached to its sequence and no llama_set_sampler_raw_logits.
LLAMA_API float * llama_get_raw_logits_ith(struct llama_context * ctx, int32_t i);

// Whether a grammar sampler (llama_sampler_init_grammar*) constrains the next token: false while a lazy grammar
//   waits for its trigger or the grammar is empty, true otherwise and for any sampler that is not a grammar.
LLAMA_API bool llama_sampler_grammar_constrains(const struct llama_sampler * smpl);

// Calibration table of a decision model ("<arch>.decision.calibration.<name>"): raw, calibrated, raw, calibrated, ...; empty if none
LLAMA_API std::vector<float> llama_model_decision_calibration(const struct llama_model * model, const char * name);

//
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// weights of the loaded model with this name, writing to them changes the model
// can be more than one, e.g. tied embeddings loaded in 2 buffers
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API std::vector<ggml_tensor *> llama_quant_get_tensors(const llama_model * model, const char * name);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);
