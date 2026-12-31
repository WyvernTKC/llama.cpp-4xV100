#pragma once

// what ggml-backend.cpp needs of ggml-alloc.c besides ggml-alloc.h

#include "ggml-alloc.h"

#ifdef __cplusplus
extern "C" {
#endif

// ggml_gallocr_alloc_graph for the graph that ggml_gallocr_reserve_n just planned: the plan needs no check
bool ggml_gallocr_alloc_graph_reserved(ggml_gallocr_t galloc, struct ggml_cgraph * graph);

#ifdef __cplusplus
}
#endif
