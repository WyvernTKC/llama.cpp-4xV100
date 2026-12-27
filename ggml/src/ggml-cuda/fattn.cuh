#include "common-context.cuh"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst);

// The attention of one token over rows of a cache that a GET_ROWS picks: fa, whose K and V are views of get_rows, reads the rows in the
//   cache through their list. false: not a case of the kernel that can, nothing was launched
bool ggml_cuda_flash_attn_ext_mla_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * fa, const ggml_tensor * get_rows);

// whether the graph that runs has nodes on more than one stream (the stream context is complete in ggml-cuda.cu only)
bool ggml_cuda_has_concurrent_events(ggml_backend_cuda_context & ctx);
