#include "common-context.cuh"

#define CUDA_ROPE_BLOCK_SIZE 256

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * set_rows);

// rms_norm (with mul) or rope may be null; rot is a Hadamard MUL_MAT of their result (or of its own src[1] when both are
//   null), set_rows the store of the result into a cache; rows gives the row shape when there is no rope
void ggml_cuda_op_rms_norm_mul_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * set_rows,
    ggml_tensor * rot = nullptr, const ggml_tensor * rows = nullptr);

// whether the fused kernel above can store into a SET_ROWS destination of this type
bool ggml_cuda_rms_norm_mul_rope_fused_dst_supported(ggml_type type);

// two or three fusions of ggml_cuda_op_rms_norm_mul_rope_fused of one token (the Q, K and V of an attention layer),
//   nodes[s] = { rms_norm, mul, rope, set_rows } (after the first also a set_rows alone), in one launch; false (nothing
//   launched) where that does not apply
bool ggml_cuda_op_rms_norm_mul_rope_multi(ggml_backend_cuda_context & ctx, ggml_tensor * nodes[][4], int n);

void ggml_cuda_op_get_rows_mean_norm_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * get_rows_mean, ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope);

// the pooled keys of an indexer from the key | gate rows of its cache: for pool p and column d the sum over its members k
//   of softmax_k(gate_k + ape_k)*key_k, then optionally RMS_NORM and MUL by weight, then optionally the multi-section ROPE
//   of the last columns, whose interleaved pairs are stored as two halves; in one launch
bool ggml_cuda_kpool_keys_supported(int64_t n_embd, int64_t kpool);
void ggml_cuda_op_kpool_keys(ggml_backend_cuda_context & ctx, const ggml_tensor * cache, const ggml_tensor * members,
    const ggml_tensor * ape, const ggml_tensor * rms_norm, const ggml_tensor * weight, const ggml_tensor * rope, ggml_tensor * dst);

// The same keys, normed and rotated, and the LIGHTNING_INDEXER score of one token that is their only reader, in one launch: the keys
//   are not stored. Its rounding is not that of the matrix product that runs it apart.
bool ggml_cuda_kpool_scores_supported(const ggml_tensor * score, int64_t n_embd, int64_t n_pool);
// key_rows: the SET_ROWS that puts the key (of one pool then) with those of the other pools, which are read there, or nullptr
void ggml_cuda_op_kpool_scores(ggml_backend_cuda_context & ctx, const ggml_tensor * key_rows, const ggml_tensor * cache, const ggml_tensor * members,
    const ggml_tensor * ape, const ggml_tensor * rms_norm, const ggml_tensor * weight, const ggml_tensor * rope, ggml_tensor * score);

// MLA (build_attn with v_mla): whether a ROPE rotates whole rows of plain or neox pairs, one position per token, or of
//   multi-section ones
bool ggml_cuda_mla_rope_supported(const ggml_tensor * rope);

// the rows of interleaved pairs whose copy with the pairs as two halves is the source of a ROPE (hy_v4_flash), or null
const ggml_tensor * ggml_cuda_rope_pairs_src(const ggml_tensor * rope);

// MLA: RMS_NORM of the latent, MUL by its weight, an optional SCALE (may be null), ROPE of the rope part, their CONCAT
//   and its SET_ROWS into the cache, in one launch. rope_src: the source of the ROPE, or the interleaved pairs behind it
struct ggml_cuda_mla_kv_row {
    const ggml_tensor * norm     = nullptr;
    const ggml_tensor * mul      = nullptr;
    const ggml_tensor * scale    = nullptr;
    const ggml_tensor * rope     = nullptr;
    const ggml_tensor * rope_src = nullptr;
    ggml_tensor *       set_rows = nullptr;
};
void ggml_cuda_op_mla_kv_row(ggml_backend_cuda_context & ctx, const ggml_cuda_mla_kv_row & kv);

// MLA: CONCAT of the absorbed nope part and the ROPE of the rope part, and an optional SCALE (may be null), in one launch.
//   kv (one token, both ropes of one kind; may be null): the launch also writes this cache row
void ggml_cuda_op_mla_q(ggml_backend_cuda_context & ctx, const ggml_tensor * nope, const ggml_tensor * rope,
    const ggml_tensor * rope_src, const ggml_tensor * concat, const ggml_tensor * scale, const ggml_cuda_mla_kv_row * kv);
