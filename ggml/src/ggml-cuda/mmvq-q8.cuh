#pragma once

#include "common-context.cuh"
#include "quantize.cuh"
#include "spin.cuh"

// The slots of the q8_1 copy that a matvec writes of its output (ggml_cuda_mmvq_q8_args)

// They are read and written by blocks of one launch, so at GPU scope: with volatile (system scope)
//   loads and stores LongCat-Next's dense GLU took 0.7 us more
static __device__ __forceinline__ void mmvq_q8_1_slot_store(unsigned long long * p, const unsigned long long v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
    *(volatile unsigned long long *) p = v;
#endif
}

static __device__ __forceinline__ unsigned long long mmvq_q8_1_slot_load(const unsigned long long * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    unsigned long long v;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
#else
    return *(const volatile unsigned long long *) p;
#endif
}

// a row in its slot: the tag in the high half, 0 = empty
#define MMVQ_Q8_1_SLOT_TAG (1ull << 32)

// A waiting block of the q8_1 copy (one warp, ggml_cuda_mmvq_q8_args): once the 32 slots of group g hold a row, it
//   quantizes them and empties the slots
static __device__ __forceinline__ void mul_mat_vec_q_q8_1_wait(const ggml_cuda_mmvq_q8_args & q8, const uint32_t g, const int lane) {
    unsigned long long * slot = q8.slots + g*QK8_1 + lane;
    unsigned long long v = 0;
    if (!ggml_cuda_spin_until([&]() {
            v = mmvq_q8_1_slot_load(slot);
            return __all_sync(0xFFFFFFFF, v >= MMVQ_Q8_1_SLOT_TAG);
        })) {
        ggml_cuda_spin_trap(GGML_CUDA_SPIN_SITE_MMVQ_Q8, -1, GGML_CUDA_SPIN_PEER_BLOCKS);
    }
    quantize_q8_1_lane(__uint_as_float((unsigned int) v), q8.dst + g, lane);
    mmvq_q8_1_slot_store(slot, 0);
}
