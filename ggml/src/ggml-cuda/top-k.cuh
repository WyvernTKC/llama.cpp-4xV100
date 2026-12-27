#include "common-context.cuh"

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// One row of picks, stored to dst as their rows of list (I32) and then the values of tail: the CONCAT of a GET_ROWS of list by the
//   top-k and of tail, in the launch of the top-k. false: not a size it takes, nothing was launched
bool ggml_cuda_op_top_k_list(ggml_backend_cuda_context & ctx, const ggml_tensor * top_k, const ggml_tensor * list, const ggml_tensor * tail, ggml_tensor * dst);
