#include "common-context.cuh"

#define CUDA_SOFTCAP_BLOCK_SIZE 256

void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src);

// dst = relu(tanh(x * scale) * softcap)^2 from the first SCALE, the second one and the SQR (NemoChonk's experts), with the
//   q8_1 copy of dst for the matmul that reads it, see ggml_cuda_q8_1_request
void ggml_cuda_op_softcap_relu_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * scale, ggml_tensor * scale2, ggml_tensor * sqr);
