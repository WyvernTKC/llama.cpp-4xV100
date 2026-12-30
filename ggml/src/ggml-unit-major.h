#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// Unit-major layout of a Q5_1 expert weight in host memory
//   The input units of a down projection behind a ReLU are mostly 0, but in rows their weights are interleaved, so none
//   can be skipped. Here the weights of one input unit are contiguous. An expert has the same size, block of 32 units by
//   block: the scales d and then m of all rows, then for each unit its 4-bit codes and then their 5th bits. Within 64
//   rows the codes are in the order that the byte unpack of AVX-512 undoes.
//   The CPU backend reads this layout in MUL_MAT_ID, the meta backend turns it back into rows on the devices.

struct ggml_unit_major {
    const char * base;         // of the weight
    size_t       expert_bytes;
    int64_t      n_expert;
    int64_t      n_rows;       // outputs of an expert
    int64_t      n_blocks;     // blocks of 32 input units
};

// lay out w by unit and register its address; false if it does not qualify. Nothing may read w meanwhile
GGML_API bool ggml_unit_major_apply(const struct ggml_tensor * w);

// the unit-major weight that p points into, if any; res may be NULL
GGML_API bool ggml_unit_major_find(const void * p, struct ggml_unit_major * res);

// one expert, or a whole number of its blocks, back into rows
GGML_API void ggml_unit_major_to_rows(const void * src, void * dst, int64_t n_rows, int64_t n_blocks);

// the bytes of the weights in this buffer are going away
GGML_API void ggml_unit_major_buffer_freed(ggml_backend_buffer_t buffer);

// the place of the code of row r (of 64)
static inline int ggml_unit_major_pos(int r) {
    return 16*((r % 32)/8) + r % 8 + (r < 32 ? 0 : 8);
}

#ifdef __cplusplus
}
#endif
