#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <map>
#include <set>
#include <tuple>
#include <vector>

struct llama_model;
class llama_batch_allocr;
class llama_moe_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

// The target states a speculative draft context reads on the devices, shared by the two contexts (see
//   llama_set_spec_states_device): the graphs of the target write them, the graphs of the draft read them.
struct llama_spec_states {
    llama_spec_states_tensors t;

    // rows after the batch rows that small batches of the target can write to (llama_spec_states_ring)
    llama_spec_ring ring;

    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;

    // recorded after the target graphs that write the states, and after the draft graphs that read them
    ggml_backend_event_ptr written;
    ggml_backend_event_ptr read;

    // a draft graph read the states since the target last waited for it: the next write waits for read
    bool read_pending = false;
};

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    // what the output getters call: the last decode's outputs are complete once any synchronize() after it
    //   returned, so only the first getter after a decode has to wait
    void synchronize_outputs();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    bool uses_kv_rows() const { return kv_rows_active; }

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);
    float * get_raw_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);
    float * get_embeddings_span(int32_t span);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_masked(bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_block(bool enable);
    bool set_embeddings_layer_inp_attn(bool value);
    void set_nextn_layer_offset(int32_t offset);

    // see llama_set_prefill_exact and llama_prefill_is_exact
    void set_prefill_exact(llama_seq_id seq_id, llama_pos pos);
    bool prefill_is_exact(llama_seq_id seq_id, llama_pos pos) const;

    // see llama_set_spec_states_device
    bool set_spec_states_device(llama_context & dft);

    // see llama_spec_states_ring and llama_spec_state_row
    bool    set_spec_states_ring(int32_t n_tokens_max);
    int32_t spec_state_row(int32_t i) const;

    // see llama_spec_states_batch, llama_spec_states_kept and llama_spec_state_get
    int64_t spec_states_batch() const;
    bool    spec_states_kept(int64_t batch) const;
    bool    spec_state_get(int32_t row, float * dst, bool async);

    void set_causal_attn(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    // release the device buffers held for (seq_id, dev_slot) - see LLAMA_STATE_SEQ_FLAGS_DEV_SLOT
    void state_seq_free_dev(llama_seq_id seq_id, uint32_t dev_slot);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    // LLAMA_STATE_SEQ_FLAGS_ASYNC: the backend whose stream does the work on this tensor, nullptr for host memory
    ggml_backend_t state_async_backend(const ggml_tensor * tensor) const;

    struct state_tensor_read {
        ggml_tensor * tensor;
        uint8_t     * dst;
        size_t        offset;
        size_t        size;
    };

    // queue the reads behind the submitted work, into pinned staging, together with the ones already queued if they fit;
    //   false if a read cannot be queued
    bool state_read_async(const std::vector<state_tensor_read> & reads);

    // wait for the queued reads and copy them to their destinations
    void state_read_async_wait();

    // grow the pinned staging of the state copies to at least n_bytes, from the host buffer type of dev
    bool state_read_buf_reserve(ggml_backend_dev_t dev, size_t n_bytes);

    // a waited copy between a tensor and host memory: n_rows rows of size bytes, at offset + i*stride in the tensor
    //   and at data + i*data_stride in host memory
    struct state_copy {
        ggml_tensor * tensor;
        size_t        offset;
        size_t        size;
        size_t        n_rows;
        size_t        stride;
        uint8_t     * data;
        size_t        data_stride;
    };

    // run the copies through the pinned staging in chunks: the transfers of one chunk run while the host copies the
    //   chunk before it. false if they cannot, nothing is copied then
    bool state_copy_staged(const std::vector<state_copy> & copies, bool to_host);

    // pinned host memory for the 2-D state copies to and from buft (llama_io_tensor_2d), nullptr if there is none
    uint8_t * state_stage(ggml_backend_buffer_type_t buft);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    llama_test_moe_cache_borrow_info moe_cache_borrow_info(ggml_backend_dev_t dev) const;
    llama_test_moe_cache_host_info   moe_cache_host_info() const;

    size_t moe_cache_borrow_size(ggml_backend_dev_t dev) const;

    // whether this context allows sched_shared_parent, as the parent or as the child
    bool sched_shareable() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch_ext                & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs, bool sampled_ids = false, bool sampled_probs = false);

    void output_reorder();

    // copy t_embd_span rows to embd_span, see llama_ubatch_get_spans()
    void output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span);

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    // the input of layer il goes to the target states on the devices instead of the host
    bool spec_layer_on_device(uint32_t il) const;

    // the backend of the one device of this context, nullptr if it has several (see llama_set_spec_states_device)
    ggml_backend_t spec_device_backend() const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes() const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

    void set_sampler_raw_logits(llama_seq_id seq_id, bool raw);

private:
    llm_graph_result * get_gf_res_prev();

    // shrink or grow the n_kv dims of a graph in place to the n_kv of the ubatch applied last, see
    //   llama_graph_reshape_group: 1 the graph can run, -1 it must be built again
    int  graph_reshape(llm_graph_result * res);
    void graph_reshape_check(llm_graph_result * res);

    struct graph_slot;
    // the part of process_ubatch after the memory: with the graph of a slot, or the main one (nullptr)
    // no_buffer: the compute buffer of the graph could not be allocated, and nothing ran
    llm_graph_result * process_ubatch_graph(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx,
            graph_slot * slot, bool slot_reusable, bool & no_buffer, ggml_status & ret);

    // reusable: the graph of the returned slot can run this ubatch (checked while picking among the slot's variants)
    graph_slot * get_gf_slot(const llama_ubatch & ubatch, const llama_memory_context_i * mctx, llm_graph_type gtype, bool & reusable);
    void gf_slots_invalidate(bool free_slots);

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    // the layer after which this ubatch may stop (its rows reach no exact position through the later layers), or -1
    int32_t prefill_cut_of(const llama_ubatch & ubatch, bool can_cut) const;

    llm_graph_cb graph_get_cb() const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler grows to fit larger graphs, max_nodes only sizes a new one
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // reserve a small ubatch graph on a new scheduler, returns the compute buffer size it needs on each device that can lend it to the MoE cache
    std::vector<std::pair<ggml_backend_t, size_t>> moe_cache_borrow_reserve(const llama_memory_context_i * mctx);

    // ctx_parent if the scheduler can allocate its graphs in the compute buffers of the parent, see ggml_backend_sched_new_child
    llama_context * sched_shared_parent() const;

    // wait until the parent and the other children, which share the compute buffers, are done with them
    void sched_sync_family();

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    // returns true if auto flash attention was resolved to disabled
    bool resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // build the graph of a dummy ubatch of the specified size, without passing it to the scheduler
    ggml_cgraph * graph_build_reserve(uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx);

    // use the requested activation type (BF16) if the model, its devices and every op of the reserve graphs support it, else F32
    void resolve_act_type(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;
    bool kv_rows_active = false;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    llama_memory_params params_mem = {}; // kept to recreate the memory if auto flash attention resolves to disabled
    llama_moe_cache_ptr moe_cache;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // the output rows of the last decode whose logits were not copied (a sampler attached, see needs_raw_logits)
    std::vector<uint8_t> logits_skipped;

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        bool outputs_ready = false;
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        // sequences with a sampler whose raw logits are copied too (llama_set_sampler_raw_logits)
        std::set<llama_seq_id> raw_logits;

        // the graph the samplers were applied to last, see llm_graph_params::res_sampling
        const llm_graph_result * res = nullptr;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // span embeddings output, see llama_get_embeddings_pool_span()
    std::map<int32_t, std::vector<float>> embd_span;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    // the llama_batch_ext the llama_batch compat wrappers fill, kept so its embd buffer is not faulted in again on
    //   every call (4096 MTP hook rows are 80 MiB)
    std::unique_ptr<llama_batch_ext> batch_compat;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    // the scheduler of the graph being built or last computed: sched, or the one of a graph slot
    ggml_backend_sched_t sched_cur = nullptr;

    // the context passed as llama_context_params::ctx_other, e.g. the target of a draft context, it must outlive this context
    llama_context * ctx_parent = nullptr;

    // the scheduler is a child of the scheduler of ctx_parent and allocates its graphs in the compute buffers of the parent
    bool sched_child = false;

    // the contexts whose scheduler is a child of the scheduler of this context
    std::vector<llama_context *> ctx_children;

    sched_params sched_params_cur;

    bool sched_need_reserve = true;

    // a backend sampler was set or cleared: rebuild the graphs, reserve only when they may outgrow the last reserve
    void samplers_changed();

    // the last result of resolve_act_type(), it is logged again only when it changes
    std::string act_type_msg;

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;

    // An MTP draft context alternates between small graphs of different sizes - the one-token draft step and
    //   the catch-up over the accepted tokens - and a scheduler holds the split state of one graph, so every
    //   switch rebuilt and re-split the graph (~2.4 ms against ~0.4 ms reused, twice per step). A slot per
    //   small token count keeps each of them: its own scheduler, with a compute buffer sized to that graph.
    struct graph_slot {
        ggml_backend_sched_ptr sched;
        llm_graph_result_ptr   res;
        bool                   active = false;
        uint64_t               t_used = 0; // gf_slots_clock when a ubatch last ran it
    };
    // A token count keeps up to LLAMA_GRAPH_SLOT_VARIANTS (default 2) graphs, a ubatch runs the one it can reuse and
    //   else builds again the variant used least recently. A graph that has no headroom for the n_kv (graph reshape
    //   off, Qwen4's indexer cache) is built for the n_kv bucket of its ubatch: a request after one in another bucket
    //   (a short chat after a long document) built every slot it used again, and the next long one did too - under -sm
    //   tensor 60-100 ms each with the CUDA graph captures, 0.5 s per request for a drafter whose verify batches
    //   come in all 8 sizes. A DFlash draft context also decodes its 8-token noise block and 8-row injections in turn,
    //   one with token and one with embedding input. Each variant has its own scheduler and compute buffer.
    static constexpr uint32_t GF_SLOT_VARIANTS_MAX = 4;
    using graph_slot_set = std::array<graph_slot, GF_SLOT_VARIANTS_MAX>;
    std::array<graph_slot_set, 8> gf_slots; // [n_tokens - 1]
    // the same for ubatches without an output (the small chunks of a prompt), whose graph has no LM head
    std::array<graph_slot_set, 8> gf_slots_noout;
    // and for those that output some of their tokens only: the server decodes the last 4 tokens of a prompt on their
    //   own for the context checkpoint before them, with one output, between the 4-token MTP verify steps of the
    //   previous reply and the next one, which output all 4 - in one slot each request rebuilt it twice (~85 ms)
    std::array<graph_slot_set, 8> gf_slots_part;
    uint32_t gf_slots_max = 0; // the token counts up to this one take a slot
    uint32_t gf_slots_noout_max = 0;
    uint32_t gf_slots_part_max = 0;
    uint32_t gf_slots_variants = 1; // variants per token count, <= GF_SLOT_VARIANTS_MAX
    uint64_t gf_slots_clock = 0;
    int64_t  gf_slots_retry_us = 0; // a slot got no memory for its compute buffer: no new ones before this time
    bool     gf_slots_host_experts = false; // some expert weights are in host memory

    // While only slots run, the main compute buffer and the staging slots are lent to the device expert cache
    //   (ggml_backend_meta_expert_lend_init); a main graph takes them back first. A give waits for lend_delay slot graphs
    //   in a row, which doubles when the main graph comes back soon after a give (-np > 1, wide draft batches).
    ggml_backend_buffer_type_t expert_lend_buft    = nullptr; // the main scheduler's in place of the meta backend's
    ggml_backend_t             expert_lend_backend = nullptr;
    int32_t                    expert_lend_delay   = 1;
    int32_t                    expert_lend_slots   = 0; // slot graphs since the last main graph
    int32_t                    expert_lend_lent    = 0; // slot graphs since the last give
    void expert_lend_step(bool main_graph);

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // the target states on the devices (llama_set_spec_states_device): written by this context if spec_owner, else read
    std::shared_ptr<llama_spec_states> spec_states;
    bool           spec_owner   = false;
    ggml_backend_t spec_backend = nullptr; // where the events of this context are recorded and waited for

    // keep copies of the per-sequence memory on the device
    // keyed by (seq_id, dev_slot) so several states of one sequence can be resident at once
    // - see LLAMA_STATE_SEQ_FLAGS_DEV_SLOT
    std::map<std::pair<llama_seq_id, uint32_t>, llama_memory_buffers> mem_storage;

    // the reads of an async state save: pinned staging, an event per backend, the copies still to do
    struct state_read_pending {
        uint8_t * dst;
        size_t    offs;
        size_t    size;
    };
    ggml_backend_buffer_ptr state_read_buf;
    std::vector<ggml_backend_buffer_ptr> state_read_buf_old; // replaced by a larger one, freed at synchronize()
    std::vector<std::pair<ggml_backend_t, ggml_backend_event_ptr>> state_read_events;
    std::vector<ggml_backend_event_t> state_read_events_used;
    std::vector<state_read_pending>   state_read_copies;

    // pinned staging of the 2-D state copies, one per buffer type, see state_stage()
    std::vector<std::pair<ggml_backend_buffer_type_t, ggml_backend_buffer_ptr>> state_stage_bufs;

    // state_copy_staged: backends for the device parts of split tensors, an event per backend and staging half
    std::vector<ggml_backend_ptr> state_copy_backends;
    std::vector<std::tuple<ggml_backend_t, int, ggml_backend_event_ptr>> state_copy_events;


    bool has_evaluated_once = false;

    bool outputs_synced = true; // no decode/encode since the last synchronize()

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // prefill skip (env: LLAMA_PREFILL_SKIP=1, models that set hparams.prefill_cut)
    bool prefill_skip = false;
    // per sequence: the position the state must be exact from, for the next decode only (-1: none)
    std::vector<llama_pos> prefill_exact;
    // per sequence: the end of the rows that ran only up to the cut (-1: none), see prefill_is_exact()
    std::vector<llama_pos> prefill_cut_end;
    // the cut of the ubatch being built, -1 for a whole graph
    int32_t ubatch_cut = -1;
    uint64_t n_prefill_cut      = 0; // ubatches that stopped at the cut
    uint32_t n_prefill_cut_rows = 0; // rows of the cut ubatches since the last whole one, for the log

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused

    // set during a decode() until the first graph is built, see llama_batch_ext_set_fill()
    bool (*embd_fill)(void * user_data) = nullptr;
    void * embd_fill_data = nullptr;
};
