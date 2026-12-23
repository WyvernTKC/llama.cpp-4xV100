#include "common-context.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// whether the shared expert can run as one more channel of a routed MUL_MAT_ID launch
bool ggml_cuda_mmvq_shared_expert_supported(int cc);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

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

// ggml_cuda_mul_mat_vec_q of the Walsh-Hadamard transform of each src1_rot consecutive values of src1
void ggml_cuda_mul_mat_vec_q_rot(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, int src1_rot);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);
