#include "common.cuh"

#define CUDA_KQ_MASK_BLOCK_SIZE 256

void ggml_cuda_op_kq_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// the F16 mask [n_kv, n_q, 1, n_s] of ggml_kq_mask(kv_pos, q_pos, swa_type, n_swa) into dst, contiguous
void ggml_cuda_kq_mask_f16(const int32_t * kv_pos, const int32_t * q_pos, half * dst, int64_t n_kv, int64_t n_q, int64_t n_s,
        int swa_type, int n_swa, cudaStream_t stream);

bool ggml_cuda_kq_mask_supported(const ggml_tensor * op);
