#pragma once

#include "common.cuh"
#include "expert-cpu.cuh"
#include "ggml-backend-impl.h"

// Expert cache in device memory for MoE weights that stay in host memory.
//
// The pool tensor holds cap experts of this device's slice of the weight. MUL_MAT_ID finds the cache
// through the pool tensor's extra and, before the matmul, runs two kernels on the compute stream: one
// block walks the routed ids against a device-resident LRU and lists the misses, then a grid copies
// the missing experts straight from pinned host memory into their pool slots and the matmul reads the
// pool through the remapped ids. No host round trip, so the whole layer can stay in one CUDA graph.
// The LRU is deterministic, so every device of a tensor-parallel group assigns the same slots.

struct ggml_cuda_expert_cache;

// host_buf/host_buf_size: the ggml buffer holding the weight, registered with CUDA once (page-locked, mapped).
// host_ptr: the weight's data. chunk_full/chunk_dev/offset_dev/n_chunks describe this device's slice of one
// expert, see ggml_backend_meta_set_tensor_async_dev. Returns nullptr when the memory cannot be registered.
// slot_stride: bytes between pool slots, 0 = one slot. cap_now (optional): device memory with the slots in use now, see
// ggml_cuda_expert_cache_lend.
void * ggml_cuda_expert_cache_create(int device, const void * host_buf, size_t host_buf_size,
    const void * host_ptr, int64_t n_expert, int cap, size_t expert_bytes, size_t chunk_full, size_t chunk_dev,
    size_t offset_dev, int64_t n_chunks, int max_ids, size_t slot_stride, int32_t * cap_now);
void ggml_cuda_expert_cache_free(void * cache);

// Lending part of the pools: every cache of ctx's device created with cap_now loses the experts of its slots at and past
//   cap, and *cap_now = cap, so the plans only use the slots below it; cap = the full capacity gives them back. zero
//   (optional) is cleared first. Waits for every stream of the device before and for the stream of ctx after.
bool ggml_cuda_expert_cache_lend(ggml_backend_cuda_context & ctx, int32_t * cap_now, int cap, void * zero, size_t zero_size);

bool ggml_cuda_expert_cache_is(const ggml_tensor * pool);

// Gathers the experts routed by ids into pool (src0 of the MUL_MAT_ID) and fills ids_remap with a tensor
// like ids whose values are pool slots.
void ggml_cuda_expert_cache_gather(ggml_backend_cuda_context & ctx, const ggml_tensor * pool, const ggml_tensor * ids, ggml_tensor * ids_remap);

// The same for up to 3 pools routed by the same ids (the experts of one MoE layer) in two launches; ids_remap[n].
//   cpu (optional): the plan sends some misses of a one-token layer to the CPU, see expert-cpu.cuh.
void ggml_cuda_expert_cache_gather_group(ggml_backend_cuda_context & ctx, const ggml_tensor * const * pools, int n,
    const ggml_tensor * ids, ggml_tensor * ids_remap, const ggml_cuda_expert_cpu_args * cpu = nullptr);

// GGML_CUDA_EXPERT_CPU_DEFER: fork starts the copy of the experts that the last gather left to the CPU, on a side stream; the
//   layer that gathered them must be queued. join starts it too, and the stream of ctx waits for all of these copies:
//   before a graph capture ends and at the end of a graph.
void ggml_cuda_expert_cache_fork(ggml_backend_cuda_context & ctx);
void ggml_cuda_expert_cache_join(ggml_backend_cuda_context & ctx);

// Pins [base, base + size) for access from every device; true if it is already pinned.
bool ggml_cuda_expert_cache_register_host(const void * base, size_t size);

// Host memory in [base, base + size) that ggml_cuda_expert_cache_create registered for device access: unregistered and
//   forgotten (its buffer is going away). False if it registered none.
bool ggml_cuda_expert_cache_unregister_host(const void * base, size_t size);

// Copies the experts the pool holds from pool_data into dst, a whole staged copy of this device's slice of the
// weight laid out with one slot-sized stride per expert, on the stream of ctx. The caller copies the others.
// Returns false when the cache does not belong to ctx's device or an address is not aligned for the copy.
bool ggml_cuda_expert_cache_fill(ggml_backend_cuda_context & ctx, void * cache, const void * pool_data, void * dst);

// Reads the pool slot of every expert (-1 when absent) into slot_of[n_expert]. Synchronous; the caller makes
// sure no gather that could change it is still queued.
bool ggml_cuda_expert_cache_read_slots(void * cache, int32_t * slot_of);

// Warming the pool from a wide ubatch. The meta backend puts ggml_cuda_expert_cache_warm_tag(cache, pool, n_evict) into the
//   extra of the whole staged copy of the weight (this device's slice of every expert, one slot-sized stride per expert);
//   the MUL_MAT_ID that reads it calls ggml_cuda_expert_cache_warm, which brings the experts the ubatch routed to most into
//   the pool's empty slots and in place of its n_evict least recently used residents, copied from the staged copy on the
//   compute stream. The tag lives as long as the cache.
void * ggml_cuda_expert_cache_warm_tag(void * cache, void * pool_data, int n_evict);
bool   ggml_cuda_expert_cache_is_warm(const ggml_tensor * staged);
void   ggml_cuda_expert_cache_warm(ggml_backend_cuda_context & ctx, const ggml_tensor * staged, const ggml_tensor * ids);
