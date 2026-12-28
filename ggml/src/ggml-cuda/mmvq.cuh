#include "common-context.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// whether the shared expert can run as one more channel of a routed MUL_MAT_ID launch
bool ggml_cuda_mmvq_shared_expert_supported(int cc);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int ggml_cuda_mmvq_get_mmid_max_batch(ggml_type type, int cc);

// Whether the gate of a one-token GLU can go into the mmvq kernel of its up projection without a loss. For a
// MUL_MAT_ID nchannels_dst are the experts used by the token.
bool ggml_cuda_should_fuse_mmvq_gate(enum ggml_type type, int cc, int64_t nrows_x, int64_t nchannels_dst, int64_t nsamples_dst,
    bool mul_mat_id);

// whether a convolution in the epilogue of a one-token mmvq of this type (fusion conv_*) costs the kernel no occupancy
bool ggml_cuda_mmvq_conv_epilogue_pays(enum ggml_type type, int cc);

// the experts of a one-token MoE down projection whose sum the launch can push as the all-reduce (see
//   mul_mat_vec_q_short_ar_moe)
#define MMVQ_SHORT_AR_MAX_EXPERTS 10
// and the tokens (a draft's verify batch)
#define MMVQ_SHORT_AR_MAX_TOKENS 8

// whether the one-token short q8_0 kernel takes this MUL_MAT_ID with a sibling of one more channel, sib*sib_y
bool ggml_cuda_mul_mat_vec_q_short_sibling(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * sib, const ggml_tensor * sib_y);

// the same through the plain q8_0 kernel, where it does not: sib_y's q8_1 row goes after the experts' rows
bool ggml_cuda_mul_mat_vec_q_moe_sibling(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * sib, const ggml_tensor * sib_y);

// whether a one-token gated MUL_MAT_ID of x can take sib (and its gate) as the sibling pair past the used experts: the
//   same type and rows, or q8_0 beside q4_0 / q4_1 experts on Volta
bool ggml_cuda_mul_mat_vec_q_glu_sibling(const ggml_tensor * x, const ggml_tensor * sib);
// and whether several tokens of experts of this type can take it (mul_mat_vec_q_moe)
bool ggml_cuda_mul_mat_vec_q_moe_glu_sibling(ggml_type type);

// whether the launch of a MUL_MAT with nothing fused reads src1 as f32 (the short q8_0 kernel quantizes its own part of
//   it); else it reads only the q8_1 copy, made or found before the launch, so dst may lie over src1
bool ggml_cuda_mul_mat_vec_q_reads_f32_src1(const ggml_tensor * src0, const ggml_tensor * dst);

// whether the MUL_MAT w*y of a verify batch runs as mul_mat_vec_q8_0_ring (mmvq-ring.cu), alone or with sibling rows: it reads y as f32
bool ggml_cuda_mul_mat_vec_q_ring(const ggml_tensor * w, const ggml_tensor * y);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// the products dsts of one row src1 with n matrices of different types in one launch (mmvq-group.cu), false if it does not take
//   them; dry: only the answer
struct ggml_cuda_mmvq_group_wait;
struct ggml_cuda_mmvq_group_topk;
bool ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n,
    const ggml_cuda_mmvq_group_wait * waits, int n_waits, const ggml_cuda_mmvq_group_topk * topk, bool dry);

// add = a + b of two products with a one-row input each in one launch (mmvq-group.cu), which also takes an all-reduce of the
//   sum; false if it does not take them. It reads only the q8_1 copies of the inputs, so add may sit on them
bool ggml_cuda_mul_mat_vec_q_sum2(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b, ggml_tensor * add);

// a latent MoE at one token (mmvq-chain.cu): four products of the same input (the router, the experts' input, the gate and up of the
//   shared expert), the experts' products that read the second one, and the sum add of the two output products, that of the
//   experts' weighted sum and that of the shared expert's GLU
struct ggml_cuda_mm_moe_chain {
    const ggml_tensor * router     = nullptr;
    const ggml_tensor * latent     = nullptr;
    const ggml_tensor * shexp_gate = nullptr;
    const ggml_tensor * shexp_up   = nullptr;
    const ggml_tensor * gate       = nullptr;
    const ggml_tensor * up         = nullptr;
    const ggml_tensor * glu        = nullptr;
    const ggml_tensor * down       = nullptr;
    const ggml_tensor * out_moe    = nullptr;
    const ggml_tensor * out_shexp  = nullptr;
    ggml_tensor       * add        = nullptr;
};
// in one launch, which writes only add, or the lines of its all-reduce; false if it does not take them
bool ggml_cuda_mul_mat_vec_q_moe_chain(ggml_backend_cuda_context & ctx, const ggml_cuda_mm_moe_chain & m, const ggml_cuda_mmvq_group_topk & topk);

// out = w*u of the values u of an attention at one token (mm: a matvec per head), times sigmoid(gate) if there is one, in one launch
//   (mmvq-chain.cu) that writes only out, or the lines of its all-reduce; false if it does not take them
bool ggml_cuda_mul_mat_vec_q_value_out(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const ggml_tensor * gate, ggml_tensor * out);

// the start of an attention of MLA at one token (ggml_cuda_mmvq_mla_front) with the input y. query_norm: the normed query if other nodes
//   read it, else nullptr. false: not launched
struct ggml_cuda_mmvq_mla_front_args;
struct ggml_cuda_mmvq_index_args;
bool ggml_cuda_mul_mat_vec_q_mla_front(ggml_backend_cuda_context & ctx, const ggml_cuda_mmvq_mla_front_args & f, const ggml_tensor * y, const ggml_tensor * query_norm);

// ggml_cuda_mmvq_index_rows with the q8_1 copies of the input y and of the normed query. false: it does not take these
bool ggml_cuda_mul_mat_vec_q_index_rows(ggml_backend_cuda_context & ctx, const ggml_cuda_mmvq_index_args & f, const ggml_tensor * y, const ggml_tensor * query_norm);

// ggml_cuda_mul_mat_vec_q of the Walsh-Hadamard transform of each src1_rot consecutive values of src1
void ggml_cuda_mul_mat_vec_q_rot(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, int src1_rot);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);
