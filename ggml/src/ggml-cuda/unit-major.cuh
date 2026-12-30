#pragma once

#include "common.cuh"

// Puts this device's blocks of experts [e0, e0 + n_e) of t from the unit-major layout of the host (ggml-unit-major.h) into rows,
//   in place and in the order of the backend's stream.
void ggml_cuda_unit_major_to_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * t, int64_t e0, int64_t n_e);
