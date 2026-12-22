#pragma once

#include "llama-memory-hybrid.h"

#include <array>
#include <limits>
#include <memory>
#include <vector>

//
// llama_memory_hybrid_idx
//

// llama_memory_hybrid plus a third cache with one indexer key per token, for block-sparse attention (qwen4exp QSA)
// the indexer is a side buffer over the attention cells: same size, padding, streams and slots, so cell j is one token in both

class llama_memory_hybrid_idx : public llama_memory_hybrid {
public:
    llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
                            /* the indexer cache exists only if this is given */
    const layer_filter_cb & filter_idx,
                            /* K/V of the sparse attention layers in a mapped file in this dir */
               const char * attn_mmap_dir = nullptr,
    const layer_filter_cb & filter_attn_mmap = nullptr);

    // Defined out of line because kpool_layout is incomplete here.
    ~llama_memory_hybrid_idx();

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    void set_graph_reshape(bool enable) override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    //
    // llama_memory_hybrid_idx specific API
    //

    llama_kv_cache * get_mem_idx() const;   // nullptr when the model carries no indexer

    // block-compressed sparse attention (qwen4exp QSA) over the cells of the indexer cache.
    // Blocks cut the position line, not the cell array, so no caller assumes a contiguous layout:
    //   cell_blk  I32 [n_kv, ns]           block each cell belongs to
    //   blk_cells I32 [ratio*n_blocks, ns] cells making up each block
    //   blk_pos   I32 [4*n_blocks*ns]      mrope position rows of each block's first token
    //   bias      F32 [n_kv, n_tokens/ns, ns] -inf where invisible, large where always visible
    // blk_bias asks for the bias per block instead: [n_blocks, n_tokens/ns, ns]
    // the caller then adds the attention mask, the only part of the bias that varies within a block
    // with bias_blk and bias_q instead of bias, the inputs of ggml_kq_block_bias: I32 [n_blocks, ns] and [n_tokens/ns, ns]
    // causal_attn selects the rule: causal forces the query's own block on, non-causal lets every visible block compete on score
    // pool_write: the graph stores the pooled key of every block in the kept pool, see get_qsa_pool
    void set_input_qsa(ggml_tensor * cell_blk, ggml_tensor * blk_cells, ggml_tensor * blk_pos,
                       ggml_tensor * bias, ggml_tensor * bias_blk, ggml_tensor * bias_q, const llama_ubatch * ubatch,
                       uint32_t ratio, bool blk_bias, bool causal_attn, bool pool_write);

    // qwen4exp QSA keeps the scored key of each full block (pooled, normed, rotated, F32) across ubatches. A short ubatch
    //   of the one sequence of a single stream whose cell j holds position j (the identity layout) then pools only the
    //   blocks it completes, and needs no per-cell inputs: block b is cells [b*ratio, (b + 1)*ratio) and the block bias is
    //   ggml_kq_block_bias over get_qsa_pool_ramp, so the host work does not grow with the context.
    bool qsa_pool_on() const;
    ggml_tensor * get_qsa_pool(int32_t il) const;
    ggml_tensor * get_qsa_pool_ramp(int32_t il) const; // I32 b*ratio for each block b

    // pool rows a short ubatch rewrites (its blocks, the spare block, padding), fixed by the ubatch size; 0 when it must use the full lists
    uint32_t qsa_pool_n_new(const llama_ubatch & ubatch, uint32_t ratio) const;

    // whether the ubatch takes the pool rows instead of the full lists, on a graph built for n_kv that runs at n_kv_used
    bool qsa_pool_short(const llama_ubatch & ubatch, uint32_t n_kv, uint32_t n_kv_used) const;

    // the inputs of such a ubatch: pool_cells I32 [ratio*n_new], pool_pos I32 [4*n_new], pool_rows I64 [n_new], bias_q I32 [n_tokens]
    void set_input_qsa_pool(ggml_tensor * pool_cells, ggml_tensor * pool_pos, ggml_tensor * pool_rows, ggml_tensor * bias_q,
                            const llama_ubatch * ubatch, uint32_t ratio, int64_t n_kv);

    // a ubatch longer than this pools every block
    static constexpr uint32_t QSA_POOL_MAX_TOKENS = 64;

    // The model's indexer pool size.
    uint32_t get_kpool() const { return hparams_idx.indexer_kpool; }

    // Whether pools are kpool consecutive cells in sequence order (qwen4exp) instead of kpool consecutive positions.
    bool get_kpool_by_order() const { return hparams_idx.indexer_kpool_by_order; }

    // glm5-next decode in the identity layout (the one sequence of a single stream, position j in cell j): pool b is the
    //   cells [b*kpool, (b + 1)*kpool), so the graph reads its members and the cell of its pooled key from these ramps
    //   instead of per-pool host inputs, and the host work does not grow with the context.
    //   cells I32 [kpool*n] holds i, reps I32 [n] the last cell of each pool clamped to the cache, n covers every padded
    //   pool count. Null when not kept (LLAMA_KPOOL_IDENT=0).
    ggml_tensor * get_kpool_ramp_cells() const { return kpool_ramp_cells; }
    ggml_tensor * get_kpool_ramp_reps () const { return kpool_ramp_reps; }

    // Which cells of a sequence make up which pool of kpool consecutive positions (or cells, in order mode).
    // It is kept here because it outlives the batch: pools are fixed by the positions relative to the
    // sequence's first one, so a ubatch only ever appends to it. A sequence edit drops it from the stale
    // position on, or all of it for an edit at or before the first position, see mem_idx_stale.
    struct kpool_layout;

    const kpool_layout & kpool_layout_update();
    const kpool_layout & kpool_layout_get() const;

    // Most pools the layout can hold, the graph reserve is made for it.
    // A stream of N cells gives N / kpool pools while each cell has one sequence. Sequences that share cells
    // (seq_cp in a unified cache, tokens of several sequences) each list the shared pools: then it is per sequence.
    uint32_t kpool_n_max() const;

    // Set when kpool_n_max() grew: the context must reserve its worst-case graph again.
    bool kpool_reserve_stale() const { return kpool_stale; }
    void kpool_reserve_done() { kpool_stale = false; }

    // The pooled keys persist in the idx cache across batches. A sequence edit can regroup the pools
    // from some position on, which stales every pooled key at or after it. POS_CLEAN means none.
    using stale_pos_t = std::array<llama_pos, LLAMA_MAX_SEQ>;

    static constexpr llama_pos POS_CLEAN = std::numeric_limits<llama_pos>::max();

    static stale_pos_t stale_pos_clean() {
        stale_pos_t res;
        res.fill(POS_CLEAN);
        return res;
    }

    const stale_pos_t & mem_idx_stale_get() const { return mem_idx_stale; }
    void mem_idx_stale_clear() { mem_idx_stale.fill(POS_CLEAN); }

private:
    // forget seq_id (all of it if seq_id < 0) in every cache at once, so a failed restore cannot leave the caches out of step
    // seq_id < 0 drops the whole context, as the caches themselves do on a failed restore
    void state_drop(llama_seq_id seq_id);

    // the indexer cache holds one key head per layer, so it needs its own hparams:
    // llama_kv_cache keeps a reference to what it is given
    llama_hparams hparams_idx;

    const std::unique_ptr<llama_kv_cache> mem_idx;

    // the model has indexer weights, though mem_idx is null when no layer uses them
    const bool has_indexer;

    // unique_ptr because kpool_layout is incomplete here
    std::unique_ptr<kpool_layout> kpool_lay;

    // seq_id < 0 stales every sequence, p0 < 0 stales the sequence from its first position
    void mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0);

    // the position an edit at p0 stales the sequence from
    llama_pos mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const;

    stale_pos_t mem_idx_stale = stale_pos_clean();

    // see get_qsa_pool. Each tensor has a row per block of the cache plus spare rows for the padding of the rewrite list.
    llama_memory_bufs qsa_pool_ctxs_bufs;
    std::map<int32_t, ggml_tensor *> qsa_pool;
    std::map<int32_t, ggml_tensor *> qsa_pool_ramp; // one per buffer, shared by its layers
    uint32_t qsa_pool_ratio = 0;
    uint32_t qsa_pool_rows  = 0; // rows of blocks, the spare rows follow

    // the pool rows hold the blocks of this sequence, current below this position. -1: none
    llama_seq_id qsa_pool_seq   = -1;
    llama_pos    qsa_pool_valid = 0;

    // the sequence's cells form the identity layout: positions 0..n-1 in cells 0..n-1
    bool qsa_pool_ident = false;

    // see get_kpool_ramp_cells
    llama_memory_bufs kpool_ramp_ctxs_bufs;
    ggml_tensor * kpool_ramp_cells = nullptr;
    ggml_tensor * kpool_ramp_reps  = nullptr;

    // true when the sequences pass the pool bound of unshared cells with these ubatches, kpool_n_max() grows then
    bool kpool_shared_update(const std::vector<llama_ubatch> & ubatches);

    bool kpool_shared = false; // kpool_n_max() is per sequence
    bool kpool_stale  = false;
};

class llama_memory_hybrid_idx_context : public llama_memory_hybrid_context {
public:
    class kpool_access {
    public:
        ggml_tensor * gather_key_gate(ggml_tensor * idxs) const;
        ggml_tensor * scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const;
        ggml_tensor * gather_pooled(ggml_tensor * idxs) const;

    private:
        friend class llama_memory_hybrid_idx_context;

        kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd);

        ggml_context * ctx;
        ggml_tensor  * key_gate;
        ggml_tensor  * pooled;
    };

    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    explicit llama_memory_hybrid_idx_context(llama_memory_status status);

    // used to create a full-cache context
    explicit llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem);

    // used to create an update context
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                      llama_context * lctx,
                               bool   optimize);

    // used to create a batch processing context from a batch
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                    slot_info_vec_t   sinfos_attn,
                    slot_info_vec_t   sinfos_idx,
          std::vector<llama_ubatch>   ubatches);

    ~llama_memory_hybrid_idx_context(); // Defined out of line because kpool_state is incomplete here.

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    // the roots of both caches: the indexer cache adds its keys and the QSA block rows
    void take_graph_reshape(std::vector<llama_graph_reshape_group> & groups) const override;

    llama_memory_status get_status() const override;

    //
    // llama_memory_hybrid_idx_context specific API
    //

    // nullptr with no indexer
    const llama_kv_cache_context * get_idx() const;

    // streams in the current slot info, the `ns` of get_k/get_v; 1 if unified
    uint32_t get_n_stream() const;

    void set_input_qsa(ggml_tensor * cell_blk, ggml_tensor * blk_cells, ggml_tensor * blk_pos,
                       ggml_tensor * bias, ggml_tensor * bias_blk, ggml_tensor * bias_q, const llama_ubatch * ubatch,
                       uint32_t ratio, bool blk_bias, bool causal_attn, bool pool_write) const;

    bool qsa_pool_on() const;
    ggml_tensor * get_qsa_pool(int32_t il) const;
    ggml_tensor * get_qsa_pool_ramp(int32_t il) const;
    ggml_tensor * get_kpool_ramp_cells() const { return mem != nullptr ? mem->get_kpool_ramp_cells() : nullptr; }
    ggml_tensor * get_kpool_ramp_reps () const { return mem != nullptr ? mem->get_kpool_ramp_reps()  : nullptr; }
    uint32_t qsa_pool_n_new(const llama_ubatch & ubatch, uint32_t ratio) const;
    void set_input_qsa_pool(ggml_tensor * pool_cells, ggml_tensor * pool_pos, ggml_tensor * pool_rows, ggml_tensor * bias_q,
                            const llama_ubatch * ubatch, uint32_t ratio) const;

    // glm5-next and qwen4exp, complete pools of kpool cells per sequence, scored as whole pools.
    uint32_t get_n_kpool    () const; // Padded pool count, where the last pool is always unused.
    uint32_t get_n_kpool_new() const; // Pools to re-pool this ubatch, padded to a stable bound, never below 1.
    // Complete pools visible to token i of the ubatch (those of its sequence ending at or before it), 0 in order mode.
    uint32_t get_n_kpool_visible(const llama_ubatch & ubatch, uint32_t i) const;
    kpool_access get_kpool_access(ggml_context * ctx, int32_t il, int64_t n_embd) const;
    // sel_mask (F32 [n_sel, 1, 1, n_tokens], can be null): 0 for the live selection slots, -inf for the dead ones
    // tail_idxs (I32 [>= kpool - 1, n_tokens]): the first kpool - 1 of each row are filled
    // new_pool_pos (I32 [4*n_new]): M-RoPE position of each new pool's first member, for pooled keys rotated at pooling time
    void set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                         ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                         const llama_ubatch * ubatch, ggml_tensor * new_pool_pos = nullptr) const;

    // a one-token ubatch of the identity layout, whose pools the graph takes from the ramps (see get_kpool_ramp_cells)
    bool kpool_ident(const llama_ubatch & ubatch) const;
    // its inputs, filled as set_input_kpool would: vis (I32 [2, 1]) the ggml_kq_mask_prefix row of the visible pools,
    //   tail_idxs, new_pool_idxs and new_pool_rep, with no work that grows with the pool count
    void set_input_kpool_ident(ggml_tensor * vis, ggml_tensor * tail_idxs, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                               const llama_ubatch * ubatch) const;

private:
    llama_memory_hybrid_idx * mem = nullptr;

    // streams per ubatch, read from the slot infos before ctx_idx takes them
    // declared first, so it is initialised while sinfos_idx is still intact
    const std::vector<uint32_t> ns_ubatch;

    // the indexer cells of each ubatch, kept for pools in cache order (qwen4exp): token s*n + i of ubatch u
    // sits in cell idxs[s][i] of stream strm[s] of sinfos_kpool[u], and several cells can share a position
    const slot_info_vec_t sinfos_kpool;

    // null unless the model has an indexer
    const llama_memory_context_ptr ctx_idx;

    // update context only: the pool bound grew, see llama_memory_hybrid_idx::kpool_reserve_stale
    const bool reserve_stale = false;

    // mirrors the base class's ubatch cursor, which is private there
    size_t i_cur = 0;

    // Which pools of the layout this ubatch must re-pool. The layout itself belongs to the memory.
    struct kpool_state;
    kpool_state kpool_build_sizes() const;
    void kpool_build_state(const llama_ubatch & ubatch);
    const kpool_state & kpool_cur() const;

    // unique_ptr because kpool_state is incomplete here.
    std::unique_ptr<kpool_state> kpool_st;

    // The ubatch kpool_st was built for, guards against reads before apply.
    size_t i_kpool = SIZE_MAX;

    // Whether this context tracks k-pool states.
    bool kpool_track() const;

    // Positions each sequence must re-pool from, cleared only after the first ubatch succeeds
    llama_memory_hybrid_idx::stale_pos_t mem_idx_stale_batch = llama_memory_hybrid_idx::stale_pos_clean();
};
