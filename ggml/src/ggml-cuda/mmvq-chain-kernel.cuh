#pragma once

// The device code of the launches whose blocks wait for each other through slots and flags (mmvq-chain.cu, mmvq-mla.cu)

#include "mmvq-group-kernel.cuh"

static __device__ __forceinline__ unsigned int mmvq_chain_flag_load(const unsigned int * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    unsigned int v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *(const volatile unsigned int *) p;
#endif
}

static __device__ __forceinline__ unsigned long long mmvq_chain_slot_wait(const unsigned long long * slot, const unsigned long long tag) {
    unsigned long long v = 0;
    // a value that is there is final: most blocks find it in the L1 cache
    asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(slot));
    if (v >= tag) {
        return v;
    }
    if (!ggml_cuda_spin_until([&]() { v = mmvq_q8_1_slot_load(slot); return v >= tag; })) {
        ggml_cuda_spin_trap(GGML_CUDA_SPIN_SITE_MMVQ_CHAIN, -1, GGML_CUDA_SPIN_PEER_BLOCKS);
    }
    return v;
}

// this thread waits until n units of the flag at p are done
static __device__ __forceinline__ void mmvq_chain_flag_poll(const unsigned int * p, const unsigned int n) {
    {
        unsigned int v;
        asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
        if (v >= n) {
            return;
        }
    }
    if (!ggml_cuda_spin_until([&]() { return mmvq_chain_flag_load(p) >= n; })) {
        ggml_cuda_spin_trap(GGML_CUDA_SPIN_SITE_MMVQ_CHAIN, -1, GGML_CUDA_SPIN_PEER_BLOCKS);
    }
    __threadfence();
}

// a unit (warp) of the flag at p is done
static __device__ __forceinline__ void mmvq_chain_flag_add(unsigned int * p) {
    __threadfence();
    __syncwarp();
    if (threadIdx.x == 0) {
        atomicAdd(p, 1u);
    }
}

// a warp waits for 32 rows, or those of the two of a SWIGLU, and makes their q8_1 block
static __device__ __forceinline__ void mmvq_chain_q8(unsigned long long * slot_a, unsigned long long * slot_b,
        block_q8_1 * q8, const unsigned long long tag = MMVQ_Q8_1_SLOT_TAG) {
    unsigned long long va = 0;
    unsigned long long vb = tag;
    if (!ggml_cuda_spin_until([&]() {
            va = mmvq_q8_1_slot_load(slot_a);
            if (slot_b != nullptr) {
                vb = mmvq_q8_1_slot_load(slot_b);
            }
            return __all_sync(0xFFFFFFFF, va >= tag && vb >= tag);
        })) {
        ggml_cuda_spin_trap(GGML_CUDA_SPIN_SITE_MMVQ_CHAIN, -1, GGML_CUDA_SPIN_PEER_BLOCKS);
    }
    float v = __uint_as_float((unsigned int) va);
    mmvq_q8_1_slot_store(slot_a, 0);
    if (slot_b != nullptr) {
        v = ggml_cuda_op_silu_single(v) * __uint_as_float((unsigned int) vb);
        mmvq_q8_1_slot_store(slot_b, 0);
    }
    quantize_q8_1_lane(v, q8, threadIdx.x);
}

// part (tid) of the sums of rows x0 + i*stride and x1 + i*stride of two matrices with the same y, as mmvq_group_sum
template <ggml_type type, bool wide>
static __device__ __forceinline__ float mmvq_chain_dot(const void * x, const block_q8_1 * y, const int k, const int kqs) {
    if constexpr (type == GGML_TYPE_Q8_0) {
        return wide ? vec_dot_q8_0_q8_1_wide(x, y, k, kqs) : vec_dot_q8_0_q8_1(x, y, k, kqs);
    } else if constexpr (type == GGML_TYPE_Q4_1) {
        return vec_dot_q4_1_q8_1(x, y, k, kqs);
    } else {
        return vec_dot_q5_1_q8_1(x, y, k, kqs);
    }
}

// The part of a block of x that a thread takes, loaded before the thread waits for y: raw words, as any use of them would wait
//   for the load. The asm keeps the compiler from moving the loads behind the wait.
#define MMVQ_CHAIN_X_INTS 6

static __device__ __forceinline__ int mmvq_chain_ld(const void * p) {
    int v;
    asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

template <ggml_type type, bool wide>
static __device__ __forceinline__ void mmvq_chain_x_load(int * w, const void * x, const int k, const int kqs) {
    if constexpr (type == GGML_TYPE_Q8_0) {
        constexpr int n = wide ? VDR_Q8_0_Q8_1_MMVQ_WIDE : VDR_Q8_0_Q8_1_MMVQ;
        const block_q8_0 * b    = (const block_q8_0 *) x + k;
        const uintptr_t    addr = (uintptr_t) (b->qs + 4*kqs);
        const int        * p    = (const int *) (addr & ~(uintptr_t) 3);
#pragma unroll
        for (int l = 0; l < n; ++l) {
            w[l] = mmvq_chain_ld(p + l);
        }
        w[n] = mmvq_chain_ld(p + (addr & 2 ? n : n - 1));
        asm volatile("ld.global.u16 %0, [%1];" : "=r"(w[n + 1]) : "l"(&b->d));
    } else if constexpr (type == GGML_TYPE_Q4_1) {
        const block_q4_1 * b = (const block_q4_1 *) x + k;
        w[0] = mmvq_chain_ld((const int *) b->qs + kqs);
        w[1] = mmvq_chain_ld((const int *) b->qs + kqs + 1);
        w[2] = mmvq_chain_ld(&b->dm);
    } else {
        const block_q5_1 * b = (const block_q5_1 *) x + k;
        w[0] = mmvq_chain_ld((const int *) b->qs + kqs);
        w[1] = mmvq_chain_ld((const int *) b->qs + kqs + 1);
        w[2] = mmvq_chain_ld(&b->dm);
        w[3] = mmvq_chain_ld(b->qh);
    }
}

// mmvq_chain_dot of it
template <ggml_type type, bool wide>
static __device__ __forceinline__ float mmvq_chain_x_dot(const int * w, const void * x, const block_q8_1 * y, const int k, const int kqs) {
    if constexpr (type == GGML_TYPE_Q8_0) {
        constexpr int n = wide ? VDR_Q8_0_Q8_1_MMVQ_WIDE : VDR_Q8_0_Q8_1_MMVQ;
        const int shift = 8*((uintptr_t) (((const block_q8_0 *) x + k)->qs + 4*kqs) & 3);
        int v[n];
        int u[n];
#pragma unroll
        for (int l = 0; l < n; ++l) {
            v[l] = (int) __funnelshift_r((unsigned int) w[l], (unsigned int) w[l + 1], shift);
            u[l] = get_int_b4(y->qs, kqs + l);
        }
        const unsigned short d = w[n + 1];
        return vec_dot_q8_0_q8_1_impl<float, n>(v, u, *(const ggml_half *) &d, __low2half(y->ds));
    } else {
        int vh[2];
        int u[4];
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            vh[l]      = w[3] >> (4*(kqs + l));
            u[2*l + 0] = get_int_b4(y->qs, kqs + l);
            u[2*l + 1] = get_int_b4(y->qs, kqs + l + 4);
        }
        if constexpr (type == GGML_TYPE_Q4_1) {
            return vec_dot_q4_1_q8_1_impl<2>(w, u, *(const half2 *) (w + 2), y->ds);
        } else {
            return vec_dot_q5_1_q8_1_impl<2>(w, vh, u, *(const half2 *) (w + 2), y->ds);
        }
    }
}

template <ggml_type type, bool wide> static constexpr __device__ int mmvq_chain_vdr() {
    return type == GGML_TYPE_Q8_0 ? (wide ? VDR_Q8_0_Q8_1_MMVQ_WIDE : VDR_Q8_0_Q8_1_MMVQ) : type == GGML_TYPE_Q4_1 ? VDR_Q4_1_Q8_1_MMVQ : VDR_Q5_1_Q8_1_MMVQ;
}

// mmvq_group_sum with y known late: the first blocks of the rows ahead of the wait (sum = false), and the sums (sum = true)
template <ggml_type type, bool wide, int rows, bool sum>
static __device__ __forceinline__ void mmvq_chain_ahead(int (*w)[MMVQ_CHAIN_X_INTS], const void * x, const block_q8_1 * y, const int nb,
        const int k0, const int stride, float * t) {
    constexpr int per_block = ggml_cuda_type_traits<type>::qi/mmvq_chain_vdr<type, wide>();
    const int tid = WARP_SIZE*threadIdx.y + threadIdx.x;
    const int kqs = mmvq_chain_vdr<type, wide>()*(tid % per_block);
    int       kb  = tid/per_block;
    if (kb < nb) {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            if constexpr (sum) {
                t[i] += mmvq_chain_x_dot<type, wide>(w[i], x, y + kb, k0 + i*stride + kb, kqs);
            } else {
                mmvq_chain_x_load<type, wide>(w[i], x, k0 + i*stride + kb, kqs);
            }
        }
    }
    if constexpr (sum) {
        for (kb += MMVQ_GROUP_NWARPS*WARP_SIZE/per_block; kb < nb; kb += MMVQ_GROUP_NWARPS*WARP_SIZE/per_block) {
#pragma unroll
            for (int i = 0; i < rows; ++i) {
                t[i] += mmvq_chain_dot<type, wide>(x, y + kb, k0 + i*stride + kb, kqs);
            }
        }
    }
}

// The loads of mmvq_chain_ahead, a row only once the first word of the one before is there. All rows of all blocks at once are
//   megabytes that wait at the memory, and every load of the stages before queues behind them for microseconds. zero: 0, but the
//   compiler must not know
template <ggml_type type, bool wide, int rows>
static __device__ __forceinline__ void mmvq_chain_ahead_paced(int (*w)[MMVQ_CHAIN_X_INTS], const void * x, const int nb, const int k0,
        const int stride, const int zero) {
    constexpr int per_block = ggml_cuda_type_traits<type>::qi/mmvq_chain_vdr<type, wide>();
    const int tid = WARP_SIZE*threadIdx.y + threadIdx.x;
    const int kqs = mmvq_chain_vdr<type, wide>()*(tid % per_block);
    const int kb  = tid/per_block;
    if (kb < nb) {
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            mmvq_chain_x_load<type, wide>(w[i], x, k0 + i*stride + kb + (i > 0 ? w[i - 1][0] & zero : 0), kqs);
        }
    }
}

template <int rows>
static __device__ __forceinline__ void mmvq_chain_ahead_paced(const int type, const bool wide, int (*w)[MMVQ_CHAIN_X_INTS], const void * x,
        const int nb, const int k0, const int stride, const int zero) {
    if (type == GGML_TYPE_Q8_0 && wide) {
        mmvq_chain_ahead_paced<GGML_TYPE_Q8_0, true, rows>(w, x, nb, k0, stride, zero);
    } else if (type == GGML_TYPE_Q8_0) {
        mmvq_chain_ahead_paced<GGML_TYPE_Q8_0, false, rows>(w, x, nb, k0, stride, zero);
    } else if (type == GGML_TYPE_Q4_1) {
        mmvq_chain_ahead_paced<GGML_TYPE_Q4_1, false, rows>(w, x, nb, k0, stride, zero);
    } else {
        mmvq_chain_ahead_paced<GGML_TYPE_Q5_1, false, rows>(w, x, nb, k0, stride, zero);
    }
}

template <int rows, bool sum>
static __device__ __forceinline__ void mmvq_chain_ahead(const int type, const bool wide, int (*w)[MMVQ_CHAIN_X_INTS], const void * x,
        const block_q8_1 * y, const int nb, const int k0, const int stride, float * t) {
    if (type == GGML_TYPE_Q8_0 && wide) {
        mmvq_chain_ahead<GGML_TYPE_Q8_0, true, rows, sum>(w, x, y, nb, k0, stride, t);
    } else if (type == GGML_TYPE_Q8_0) {
        mmvq_chain_ahead<GGML_TYPE_Q8_0, false, rows, sum>(w, x, y, nb, k0, stride, t);
    } else if (type == GGML_TYPE_Q4_1) {
        mmvq_chain_ahead<GGML_TYPE_Q4_1, false, rows, sum>(w, x, y, nb, k0, stride, t);
    } else {
        mmvq_chain_ahead<GGML_TYPE_Q5_1, false, rows, sum>(w, x, y, nb, k0, stride, t);
    }
}

static size_t mmvq_chain_q8_bytes(const int64_t n) {
    return GGML_PAD(n/QK8_1*sizeof(block_q8_1), 128);
}

// The distance (blocks) of parts of n blocks that are waited for one by one: whole cache lines. A block that reads a part takes the
//   lines it is in to the L1 cache of its SM, which does not see later writes, so no line may also hold values still to come.
static int mmvq_chain_q8_stride(const int n) {
    static_assert(32*sizeof(block_q8_1) % 128 == 0, "whole lines");
    return GGML_PAD(n, 32);
}
