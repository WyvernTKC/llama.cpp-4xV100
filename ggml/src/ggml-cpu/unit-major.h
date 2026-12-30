#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_compute_params;

// MUL_MAT_ID with a weight laid out by input unit, which skips the units that are 0 (ggml-unit-major.h)
size_t ggml_unit_major_wsize(const struct ggml_tensor * dst);
void   ggml_compute_forward_mul_mat_id_unit_major(const struct ggml_compute_params * params, struct ggml_tensor * dst);

// false if this CPU has no code for the layout or w does not qualify
bool ggml_backend_cpu_unit_major_apply(const struct ggml_tensor * w);

#ifdef __cplusplus
}
#endif
