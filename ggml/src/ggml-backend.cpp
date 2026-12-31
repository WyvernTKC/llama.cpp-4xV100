// Note: porting this file to C++ is a work in progress

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-unit-major.h"
#include "ggml-alloc.h"
#include "ggml-alloc-impl.h"
#include "ggml-impl.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <atomic>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#endif


// backend buffer type

const char * ggml_backend_buft_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_name(buft);
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_ASSERT(buft);
    if (size == 0) {
        // return a dummy buffer for zero-sized allocations
        return ggml_backend_buffer_init(buft, {}, NULL, 0);
    }
    return buft->iface.alloc_buffer(buft, size);
}

// shared planning logic for allocating a list of tensors into one or more buffers of the given type
struct ggml_backend_buft_alloc_buffer_n_plan_item {
    size_t size;  // total bytes for this buffer
    int    first; // first tensor index (inclusive)
    int    last;  // last tensor index (exclusive)
};

using ggml_backend_buft_alloc_buffer_n_plan_t = std::vector<ggml_backend_buft_alloc_buffer_n_plan_item>;

static ggml_backend_buft_alloc_buffer_n_plan_t ggml_backend_buft_alloc_buffer_n_plan(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    ggml_backend_buft_alloc_buffer_n_plan_t plan;

    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t max_size  = ggml_backend_buft_get_max_size(buft);

    size_t cur_buf_size = 0;
    int    first        = 0;

    for (int i = 0; i < n_tensors; i++) {
        size_t this_size = 0;
        struct ggml_tensor * t = tensors[i];
        if (t->data == NULL && t->view_src == NULL) {
            this_size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        }

        // flush the current buffer if adding this tensor would exceed max_size
        if (this_size > 0 && cur_buf_size > 0 && (cur_buf_size + this_size) > max_size) {
            plan.push_back({ cur_buf_size, first, i });
            cur_buf_size = this_size;
            first        = i;
        } else {
            cur_buf_size += this_size;
        }
    }

    if (cur_buf_size > 0) {
        plan.push_back({ cur_buf_size, first, n_tensors });
    }

    return plan;
}

// default implementation of alloc_buffer_n
// allocates tensors from a list into one or more buffers of the given type
static ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n_default(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_buft_alloc_buffer_n_plan_t plan = ggml_backend_buft_alloc_buffer_n_plan(buft, tensors, n_tensors);

    std::vector<ggml_backend_buffer_t> buffers;
    buffers.reserve(plan.size());

    for (const ggml_backend_buft_alloc_buffer_n_plan_item & item : plan) {
        ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, item.size);
        if (buffer == NULL) {
            GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(buft), item.size);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            return NULL;
        }

        struct ggml_tallocr tallocr = ggml_tallocr_new(buffer);

        // allocate tensors in the current buffer
        struct ggml_tensor * t_failed = NULL;
        for (int j = item.first; j < item.last; j++) {
            struct ggml_tensor * t = tensors[j];
            if (t->data == NULL) {
                if (t->view_src == NULL) {
                    if (ggml_tallocr_alloc(&tallocr, t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                } else if (t->buffer == NULL) {
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            } else {
                if (t->view_src != NULL && t->buffer == NULL) {
                    // view of a pre-allocated tensor
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            }
        }
        if (t_failed != NULL) {
            GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t_failed->name);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            ggml_backend_buffer_free(buffer);
            return NULL;
        }

        buffers.push_back(buffer);
    }

    if (buffers.empty()) {
        return NULL;
    }

    if (buffers.size() == 1) {
        return buffers[0];
    }

    return ggml_backend_multi_buffer_alloc_buffer(buffers.data(), buffers.size());
}

// default implementation of get_alloc_size_n
// returns the total size that alloc_buffer_n_default would allocate for the given tensors
static size_t ggml_backend_buft_get_alloc_size_n_default(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_buft_alloc_buffer_n_plan_t plan = ggml_backend_buft_alloc_buffer_n_plan(buft, tensors, n_tensors);

    size_t total = 0;
    for (const ggml_backend_buft_alloc_buffer_n_plan_item & item : plan) {
        total += item.size;
    }
    return total;
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    GGML_ASSERT(buft);
    if (buft->iface.alloc_buffer_n) {
        return buft->iface.alloc_buffer_n(buft, tensors, n_tensors);
    }
    return ggml_backend_buft_alloc_buffer_n_default(buft, tensors, n_tensors);
}

size_t ggml_backend_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_alignment(buft);
}

size_t ggml_backend_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    // get_max_size is optional, defaults to SIZE_MAX
    if (buft->iface.get_max_size) {
        return buft->iface.get_max_size(buft);
    }
    return SIZE_MAX;
}

size_t ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    GGML_ASSERT(buft);
    // get_alloc_size is optional, defaults to ggml_nbytes
    if (buft->iface.get_alloc_size) {
        size_t size = buft->iface.get_alloc_size(buft, tensor);
        assert(size >= ggml_nbytes(tensor) || ggml_backend_buft_is_meta(buft)); // a meta buffer holds one slice per device

        // [TAG_ALLOC_SIZE_EXPAND]
        // if you hit this assert, update ggml_backend_op_alloc_size_may_expand() accordingly
        GGML_ASSERT(size <= ggml_nbytes(tensor) ||
                    ggml_op_is_empty(tensor->op) ||
                    ggml_is_quantized(tensor->type) || // [TAG_ALLOC_SIZE_EXPAND]
                    ggml_op_alloc_size_may_expand(tensor->op));

        return size;
    }
    return ggml_nbytes(tensor);
}

size_t ggml_backend_buft_get_alloc_size_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    GGML_ASSERT(buft);
    if (buft->iface.get_alloc_size_n) {
        return buft->iface.get_alloc_size_n(buft, tensors, n_tensors);
    }
    return ggml_backend_buft_get_alloc_size_n_default(buft, tensors, n_tensors);
}

bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    if (buft->iface.is_host) {
        return buft->iface.is_host(buft);
    }
    return false;
}

ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->device;
}

// backend buffer

ggml_backend_buffer_t ggml_backend_buffer_init(
               ggml_backend_buffer_type_t buft,
        struct ggml_backend_buffer_i      iface,
               void *                     context,
               size_t                     size) {
    ggml_backend_buffer_t buffer = new ggml_backend_buffer {
        /* .interface = */ iface,
        /* .buft      = */ buft,
        /* .context   = */ context,
        /* .size      = */ size,
        /* .usage     = */ GGML_BACKEND_BUFFER_USAGE_ANY
    };

    return buffer;
}

const char * ggml_backend_buffer_name(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_name(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer == NULL) {
        return;
    }

    ggml_backend_meta_buffer_freed(buffer);
    ggml_unit_major_buffer_freed(buffer);
    if (buffer->iface.free_buffer != NULL) {
        buffer->iface.free_buffer(buffer);
    }
    delete buffer;
}

size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->size;
}

void * ggml_backend_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    // get_base is optional if the buffer is zero-sized
    if (!ggml_backend_buffer_is_meta(buffer) && buffer->size == 0) {
        return NULL;
    }

    // FIXME JG: a multi_buffer has a non-zero size, according to the above comment get_base is not optional,
    //     I don't know whether the above comment is correct
    if (!buffer->iface.get_base) {
        return NULL;
    }

    void * base = buffer->iface.get_base(buffer);

    GGML_ASSERT(base != NULL && "backend buffer base cannot be NULL");

    return base;
}

enum ggml_status ggml_backend_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    GGML_ASSERT(buffer);
    // init_tensor is optional
    if (buffer->iface.init_tensor) {
        return buffer->iface.init_tensor(buffer, tensor);
    }
    return GGML_STATUS_SUCCESS;
}

void ggml_backend_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    // clear is optional if the buffer is zero-sized
    if (buffer->size == 0) {
        return;
    }

    buffer->iface.clear(buffer, value);
}

size_t ggml_backend_buffer_get_alignment(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_alignment(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_max_size(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_max_size(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor) {
    return ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(buffer), tensor);
}

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_is_host(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    buffer->usage = usage;

    // FIXME: add a generic callback to the buffer interface
    if (ggml_backend_buffer_is_multi_buffer(buffer)) {
        ggml_backend_multi_buffer_set_usage(buffer, usage);
    } else if (ggml_backend_buffer_is_meta(buffer)) {
        ggml_backend_meta_buffer_set_usage(buffer, usage);
    }
}

enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->usage;
}

ggml_backend_buffer_type_t ggml_backend_buffer_get_type(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->buft;
}

void ggml_backend_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    if (buffer->iface.reset) {
        buffer->iface.reset(buffer);
    }
}

bool ggml_backend_buffer_copy_tensor(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (dst_buf->iface.cpy_tensor) {
        return dst_buf->iface.cpy_tensor(dst_buf, src, dst);
    }
    return false;
}

// backend

ggml_guid_t ggml_backend_guid(ggml_backend_t backend) {
    if (backend == NULL) {
        return NULL;
    }
    return backend->guid;
}

const char * ggml_backend_name(ggml_backend_t backend) {
    if (backend == NULL) {
        return "NULL";
    }
    return backend->iface.get_name(backend);
}

void ggml_backend_free(ggml_backend_t backend) {
    if (backend == NULL) {
        return;
    }

    backend->iface.free(backend);
}

ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_buffer_type(backend->device);
}

ggml_backend_buffer_t ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size) {
    return ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), size);
}

size_t ggml_backend_get_alignment(ggml_backend_t backend) {
    return ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(backend));
}

size_t ggml_backend_get_max_size(ggml_backend_t backend) {
    return ggml_backend_buft_get_max_size(ggml_backend_get_default_buffer_type(backend));
}

template <typename cb_get_buffer>
static void ggml_backend_tensor_buft_groups(size_t n_tensors, cb_get_buffer && get_buffer, std::vector<std::vector<size_t>> & groups) {
    std::unordered_map<ggml_backend_buffer_type_t, size_t> buft_idx;
    groups.clear();
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t buf = get_buffer(i);
        auto it = buft_idx.find(buf->buft);
        if (it == buft_idx.end()) {
            buft_idx[buf->buft] = groups.size();
            groups.emplace_back();
        }
        groups[buft_idx[buf->buft]].push_back(i);
    }
}

static bool ggml_backend_tensor_batch_is_2d(
        const struct ggml_tensor * const * tensors,
        const size_t * offsets,
        const size_t * sizes,
        const size_t * data_offsets,
        size_t n_tensors,
        size_t * base_offset,
        size_t * size,
        size_t * stride_tensor,
        size_t * stride_data) {
    if (n_tensors <= 1) {
        return false;
    }

    const struct ggml_tensor * tensor = tensors[0];
    const size_t size0 = sizes[0];

    if (size0 == 0 || offsets[1] < offsets[0] || data_offsets[1] < data_offsets[0]) {
        return false;
    }

    const size_t stride_tensor0 = offsets[1] - offsets[0];
    const size_t stride_data0   = data_offsets[1] - data_offsets[0];

    for (size_t i = 1; i < n_tensors; i++) {
        if (tensors[i] != tensor || sizes[i] != size0) {
            return false;
        }
        if (offsets[i] != offsets[0] + i*stride_tensor0 || data_offsets[i] != data_offsets[0] + i*stride_data0) {
            return false;
        }
    }

    *base_offset   = offsets[0];
    *size          = size0;
    *stride_tensor = stride_tensor0;
    *stride_data   = stride_data0;

    return true;
}

void ggml_backend_tensor_set_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    if (backend->iface.set_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_set(tensor, data, offset, size);
    } else {
        backend->iface.set_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_get_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    if (backend->iface.get_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(tensor, data, offset, size);
    } else {
        backend->iface.get_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_set_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.set_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set_async(backend, tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    backend->iface.set_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.get_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get_async(backend, tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");
    backend->iface.get_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    if (offset + size > ggml_nbytes(tensor)) {
        GGML_ABORT("tensor write out of bounds: %s, offset = %zu, size = %zu, nbytes = %zu, ne = [%lld, %lld, %lld, %lld]",
            tensor->name, offset, size, ggml_nbytes(tensor),
            (long long) tensor->ne[0], (long long) tensor->ne[1], (long long) tensor->ne[2], (long long) tensor->ne[3]);
    }

    buf->iface.set_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_get(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_set_2d(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.set_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set(tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.get_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get(tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set_n(struct ggml_tensor * const * tensors, const void * data,
        const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    std::vector<const void *> data_ptrs(n_tensors);
    for (size_t i = 0; i < n_tensors; i++) {
        data_ptrs[i] = (const char *) data + data_offsets[i];
    }

    ggml_backend_buffer_t buf = NULL;
    bool same_buft = true;

    for (size_t i = 0; i < n_tensors; i++) {
        GGML_ASSERT(tensors[i] != NULL);
        ggml_backend_buffer_t tensor_buf = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        GGML_ASSERT(tensor_buf != NULL && "tensor buffer not set");
        GGML_ASSERT(tensors[i]->data != NULL && "tensor not allocated");
        GGML_ASSERT(offsets[i] + sizes[i] <= ggml_nbytes(tensors[i]) && "tensor write out of bounds");

        if (buf == NULL) {
            buf = tensor_buf;
        } else if (buf->buft != tensor_buf->buft) {
            same_buft = false;
        }
    }

    if (same_buft && buf->iface.set_tensor_n != NULL) {
        buf->iface.set_tensor_n(buf, tensors, data_ptrs.data(), offsets, sizes, n_tensors);
        return;
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<ggml_tensor *> g_tensors;
            std::vector<size_t> g_offsets;
            std::vector<size_t> g_sizes;
            std::vector<size_t> g_data_offsets;
            g_tensors.reserve(groups[g].size());
            g_offsets.reserve(groups[g].size());
            g_sizes.reserve(groups[g].size());
            g_data_offsets.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_tensors.push_back(tensors[i]);
                g_offsets.push_back(offsets[i]);
                g_sizes.push_back(sizes[i]);
                g_data_offsets.push_back(data_offsets[i]);
            }

            ggml_backend_tensor_set_n(g_tensors.data(), data, g_offsets.data(), g_sizes.data(), g_data_offsets.data(), g_tensors.size());
        }
        return;
    }

    size_t base_offset = 0, size = 0, stride_tensor = 0, stride_data = 0;
    if (ggml_backend_tensor_batch_is_2d(tensors, offsets, sizes, data_offsets, n_tensors,
                &base_offset, &size, &stride_tensor, &stride_data)) {
        ggml_backend_tensor_set_2d(tensors[0], data_ptrs[0], base_offset, size,
                n_tensors, stride_tensor, stride_data);
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_tensor_set(tensors[i], data_ptrs[i], offsets[i], sizes[i]);
    }
}

void ggml_backend_tensor_get_n(const struct ggml_tensor * const * tensors, void * data,
        const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    std::vector<void *> data_ptrs(n_tensors);
    for (size_t i = 0; i < n_tensors; i++) {
        data_ptrs[i] = (char *) data + data_offsets[i];
    }

    ggml_backend_buffer_t buf = NULL;
    bool same_buft = true;

    for (size_t i = 0; i < n_tensors; i++) {
        GGML_ASSERT(tensors[i] != NULL);
        ggml_backend_buffer_t tensor_buf = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        GGML_ASSERT(tensor_buf != NULL && "tensor buffer not set");
        GGML_ASSERT(tensors[i]->data != NULL && "tensor not allocated");
        GGML_ASSERT(offsets[i] + sizes[i] <= ggml_nbytes(tensors[i]) && "tensor read out of bounds");

        if (buf == NULL) {
            buf = tensor_buf;
        } else if (buf->buft != tensor_buf->buft) {
            same_buft = false;
        }
    }

    if (same_buft && buf->iface.get_tensor_n != NULL) {
        buf->iface.get_tensor_n(buf, tensors, data_ptrs.data(), offsets, sizes, n_tensors);
        return;
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<const ggml_tensor *> g_tensors;
            std::vector<size_t> g_offsets;
            std::vector<size_t> g_sizes;
            std::vector<size_t> g_data_offsets;
            g_tensors.reserve(groups[g].size());
            g_offsets.reserve(groups[g].size());
            g_sizes.reserve(groups[g].size());
            g_data_offsets.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_tensors.push_back(tensors[i]);
                g_offsets.push_back(offsets[i]);
                g_sizes.push_back(sizes[i]);
                g_data_offsets.push_back(data_offsets[i]);
            }

            ggml_backend_tensor_get_n(g_tensors.data(), data, g_offsets.data(), g_sizes.data(), g_data_offsets.data(), g_tensors.size());
        }
        return;
    }

    size_t base_offset = 0, size = 0, stride_tensor = 0, stride_data = 0;
    if (ggml_backend_tensor_batch_is_2d(tensors, offsets, sizes, data_offsets, n_tensors,
                &base_offset, &size, &stride_tensor, &stride_data)) {
        ggml_backend_tensor_get_2d(tensors[0], data_ptrs[0], base_offset, size,
                n_tensors, stride_tensor, stride_data);
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_tensor_get(tensors[i], data_ptrs[i], offsets[i], sizes[i]);
    }
}

void ggml_backend_tensor_memset(struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (size == 0) {
        return;
    }

    GGML_ASSERT(buf != NULL && "tensor buffer not set");
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    if (buf->iface.memset_tensor == NULL) {
        GGML_ASSERT(buf->iface.set_tensor != NULL && "memset not implemented by backend buffer");

        // fallback: write the value in chunks with set_tensor
        const std::vector<uint8_t> chunk(std::min(size, (size_t) 1024*1024), value);
        for (size_t chunk_offset = 0; chunk_offset < size; chunk_offset += chunk.size()) {
            ggml_backend_tensor_set(tensor, chunk.data(), offset + chunk_offset, std::min(size - chunk_offset, chunk.size()));
        }
        return;
    }

    buf->iface.memset_tensor(buf, tensor, value, offset, size);
}

void ggml_backend_synchronize(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    if (backend->iface.synchronize == NULL) {
        return;
    }

    backend->iface.synchronize(backend);
}

ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_create != NULL);

    return backend->iface.graph_plan_create(backend, cgraph);
}

void ggml_backend_graph_plan_free(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_free != NULL);

    backend->iface.graph_plan_free(backend, plan);
}

enum ggml_status ggml_backend_graph_plan_compute(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_compute != NULL);

    return backend->iface.graph_plan_compute(backend, plan);
}

enum ggml_status ggml_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    enum ggml_status err = ggml_backend_graph_compute_async(backend, cgraph);
    ggml_backend_synchronize(backend);
    return err;
}

enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    return backend->iface.graph_compute(backend, cgraph);
}

bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_op(backend->device, op);
}

bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_buft(backend->device, buft);
}

bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_offload_op(backend->device, op);
}

ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return backend->device;
}

// backend copy

void ggml_backend_tensor_copy(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    if (ggml_backend_buffer_is_host(src->buffer)) {
        ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
    } else if (ggml_backend_buffer_is_host(dst->buffer)) {
        ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
    } else if (!ggml_backend_buffer_copy_tensor(src, dst)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: warning: slow copy from %s to %s\n", __func__, ggml_backend_buffer_name(src->buffer), ggml_backend_buffer_name(dst->buffer));
#endif // NDEBUG
        size_t nbytes = ggml_nbytes(src);
        void * data = malloc(nbytes);
        ggml_backend_tensor_get(src, data, 0, nbytes);
        ggml_backend_tensor_set(dst, data, 0, nbytes);
        free(data);
    }
}

void ggml_backend_tensor_copy_n(const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    for (size_t i = 0; i < n_tensors; ++i) {
        GGML_ASSERT(ggml_are_same_layout(srcs[i], dsts[i]) && "cannot copy tensors with different layouts");
    }

    ggml_backend_buffer_t buf = dsts[0]->view_src ? dsts[0]->view_src->buffer : dsts[0]->buffer;
    bool same_buft = true;
    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        if (dst_buf->buft != buf->buft) {
            same_buft = false;
            break;
        }
    }

    // if cpy_tensor_n returns false, it must not have performed any copies
    if (same_buft && buf->iface.cpy_tensor_n != NULL) {
        if (buf->iface.cpy_tensor_n(buf, srcs, dsts, n_tensors)) {
            return;
        }
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<const ggml_tensor *> g_srcs;
            std::vector<ggml_tensor *> g_dsts;
            g_srcs.reserve(groups[g].size());
            g_dsts.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_srcs.push_back(srcs[i]);
                g_dsts.push_back(dsts[i]);
            }

            ggml_backend_tensor_copy_n(g_srcs.data(), g_dsts.data(), g_srcs.size());
        }
        return;
    }

    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_backend_tensor_copy(srcs[i], dsts[i]);
    }
}

void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    GGML_ASSERT(backend_dst);
    if (backend_dst->iface.cpy_tensor_async != NULL) {
        if (backend_dst->iface.cpy_tensor_async(backend_src, backend_dst, src, dst)) {
            return;
        }
    }

    // an async copy would normally happen after all the queued operations on both backends are completed
    // to simulate the same behavior, we need to synchronize both backends first, and do a blocking copy
    ggml_backend_synchronize(backend_src);
    ggml_backend_synchronize(backend_dst);
    ggml_backend_tensor_copy(src, dst);
}

// events

ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device) {
    // null device is allowed for the transition period to the device interface
    if (device == NULL || device->iface.event_new == NULL) {
        return NULL;
    }
    return device->iface.event_new(device);
}

void ggml_backend_event_free(ggml_backend_event_t event) {
    if (event == NULL) {
        return;
    }
    event->device->iface.event_free(event->device, event);
}

void ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_record != NULL);

    backend->iface.event_record(backend, event);
}

void ggml_backend_event_synchronize(ggml_backend_event_t event) {
    GGML_ASSERT(event);
    GGML_ASSERT(event->device->iface.event_synchronize);

    event->device->iface.event_synchronize(event->device, event);
}

void ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_wait != NULL);

    backend->iface.event_wait(backend, event);
}

static void ggml_backend_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(backend);
    if (backend->iface.graph_optimize != NULL) {
        backend->iface.graph_optimize(backend, cgraph, params);
    }
}

// Backend device

const char * ggml_backend_dev_name(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_name(device);
}

const char * ggml_backend_dev_description(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_description(device);
}

void ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total) {
    GGML_ASSERT(device);
    device->iface.get_memory(device, free, total);
}

enum ggml_backend_dev_type ggml_backend_dev_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_type(device);
}

void ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props) {
    GGML_ASSERT(device);
    memset(props, 0, sizeof(*props));
    device->iface.get_props(device, props);
}

ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->reg;
}

ggml_backend_t ggml_backend_dev_init(ggml_backend_dev_t device, const char * params) {
    GGML_ASSERT(device);
    return device->iface.init_backend(device, params);
}

ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_buffer_type(device);
}

ggml_backend_buffer_type_t ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    if (device->iface.get_host_buffer_type == NULL) {
        return NULL;
    }

    return device->iface.get_host_buffer_type(device);
}

ggml_backend_buffer_t ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_ASSERT(device);
    return device->iface.buffer_from_host_ptr(device, ptr, size, max_tensor_size);
}

bool ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    return device->iface.supports_op(device, op);
}

bool ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(device);
    return device->iface.supports_buft(device, buft);
}

bool ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    if (device->iface.offload_op != NULL) {
        return device->iface.offload_op(device, op);
    }

    return false;
}

// Backend (reg)

const char * ggml_backend_reg_name(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_name(reg);
}

size_t ggml_backend_reg_dev_count(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_device_count(reg);
}

ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(reg);
    return reg->iface.get_device(reg, index);
}

void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_ASSERT(reg);
    if (!reg->iface.get_proc_address) {
        return NULL;
    }
    return reg->iface.get_proc_address(reg, name);
}

// multi-buffer buffer

struct ggml_backend_multi_buffer_context {
    ggml_backend_buffer_t * buffers;
    size_t n_buffers;
};

static void ggml_backend_multi_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_free(ctx->buffers[i]);
    }

    free(ctx->buffers);
    free(ctx);
}

static void ggml_backend_multi_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_clear(ctx->buffers[i], value);
    }
}

static const struct ggml_backend_buffer_i ggml_backend_multi_buffer_i = {
    /* .free_buffer     = */ ggml_backend_multi_buffer_free_buffer,
    /* .get_base        = */ NULL,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ NULL,
    /* .get_tensor      = */ NULL,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_multi_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(ggml_backend_buffer_t * buffers, size_t n_buffers) {
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) malloc(sizeof(struct ggml_backend_multi_buffer_context));
    ctx->n_buffers = n_buffers;
    ctx->buffers = (ggml_backend_buffer_t *) malloc(n_buffers * sizeof(ggml_backend_buffer_t));

    GGML_ASSERT(ctx->buffers != NULL);

    size_t total_size = 0;
    for (size_t i = 0; i < n_buffers; i++) {
        ctx->buffers[i] = buffers[i];
        total_size += ggml_backend_buffer_get_size(buffers[i]);
    }

    return ggml_backend_buffer_init(buffers[0]->buft, ggml_backend_multi_buffer_i, ctx, total_size);
}

bool ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->iface.free_buffer == ggml_backend_multi_buffer_free_buffer;
}

void ggml_backend_multi_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer));
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_set_usage(ctx->buffers[i], usage);
    }
}

// creates a copy of the tensor with the same memory layout
static struct ggml_tensor * ggml_dup_tensor_layout(struct ggml_context * ctx, const struct ggml_tensor * tensor) {
    struct ggml_tensor * dup = ggml_dup_tensor(ctx, tensor);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        dup->nb[i] = tensor->nb[i];
    }
    return dup;
}

static bool ggml_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

// scheduler

#ifndef GGML_SCHED_MAX_BACKENDS
#define GGML_SCHED_MAX_BACKENDS 16
#endif

#ifndef GGML_SCHED_MAX_SPLIT_INPUTS
#define GGML_SCHED_MAX_SPLIT_INPUTS 30
#endif

#ifndef GGML_SCHED_MAX_COPIES
#define GGML_SCHED_MAX_COPIES 4
#endif

struct ggml_backend_sched_split {
    int backend_id;
    int i_start;
    int i_end;
    struct ggml_tensor ** inputs;
    bool * inputs_needed; // a computed node reads the input: an unselected branch of ggml_build_forward_select does not
    int n_inputs;
    int inputs_capacity;
    // graph view of this split
    struct ggml_cgraph graph;
};

struct ggml_backend_sched {
    bool is_reset; // true if the scheduler has been reset since the last graph split
    bool is_alloc;

    int n_backends;

    ggml_backend_t backends[GGML_SCHED_MAX_BACKENDS];
    ggml_backend_buffer_type_t bufts[GGML_SCHED_MAX_BACKENDS];
    ggml_gallocr_t galloc;

    // hash map of the nodes in the graph
    struct ggml_hash_set  hash_set;
    int                 * hv_tensor_backend_ids; // [hash_set.size]
    struct ggml_tensor ** hv_tensor_copies;      // [hash_set.size][n_backends][n_copies]

    int * node_backend_ids; // [graph_size]
    int * leaf_backend_ids; // [graph_size]

    int * prev_node_backend_ids; // [graph_size]
    int * prev_leaf_backend_ids; // [graph_size]

    // copy of the graph with modified inputs
    struct ggml_cgraph graph;

    // graph splits
    struct ggml_backend_sched_split * splits;
    int n_splits;
    int splits_capacity;

    // pipeline parallelism support
    int n_copies;
    int cur_copy;
    int next_copy;
    ggml_backend_event_t events[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];
    struct ggml_tensor ** graph_inputs;
    int n_graph_inputs;
    int graph_inputs_capacity;

    struct ggml_context * ctx;

    ggml_backend_sched_eval_callback callback_eval;
    void * callback_eval_user_data;

    ggml_backend_sched_copy_callback callback_copy;
    void * callback_copy_user_data;

    ggml_backend_sched_realloc_callback callback_realloc;
    void * callback_realloc_user_data;

    // the next graph waits for it before its first split on wait_backend, see ggml_backend_sched_set_wait_event
    ggml_backend_event_t wait_event;
    ggml_backend_t       wait_backend;

    char * context_buffer;
    size_t context_buffer_size;

    bool op_offload;

    // the split graph has a MUL_MAT_ID with scales: they are indexed by expert, so its ids must keep naming experts
    bool has_scaled_mm_id;

    int debug;

    // graph size of the current and the previous scheduling, used by the realloc callback and for debugging
    // graph reallocations [GGML_SCHED_DEBUG_REALLOC]
    // ref: https://github.com/ggml-org/llama.cpp/pull/17617
    int graph_size;
    int prev_graph_size;

    size_t nodes_capacity; // size of node_backend_ids, leaf_backend_ids and their prev_ copies

    int debug_realloc;
    // a reserve sized the buffers for the graphs to come; a scheduler that is never reserved grows with its graphs
    bool reserved;

    // Graph identity across evals, so consumers can cache what they derive from a graph.
    // ggml_graph_next_uid() is a global counter, so stamping the graph and every split on each eval
    // - which is what this used to do - guarantees a miss in every downstream cache: the meta backend
    // rebuilt its per-device subgraphs on 100% of calls (30% of decode time on a 4x V100
    // expert-offload run), and ggml-cuda's uid fast path in ggml_cuda_graph_update_required never hit,
    // so it re-validated every node's properties every time.
    uint64_t   prev_graph_uid;
    uint64_t * prev_node_sig;      // [prev_n_node_sig] per-node signature of the last graph seen
    int        prev_n_node_sig;
    uint64_t * prev_split_uids;    // [prev_n_split_uids]
    int        prev_n_split_uids;

    // the bytes each tensor reshaped since the last allocation was allocated with, see ggml_backend_sched_reshape
    std::unordered_map<const struct ggml_tensor *, size_t> * reshape_bytes;
    int      * prev_split_sig;     // [3*prev_n_split_uids] n_nodes, n_inputs, backend_id

    // backends that take host inputs with set_tensor_async, see ggml_backend_dev_caps
    bool fast_async_host_input[GGML_SCHED_MAX_BACKENDS];
};

#define hash_id(tensor) ggml_hash_find_or_insert(&sched->hash_set, tensor)
#define tensor_backend_id(tensor) sched->hv_tensor_backend_ids[hash_id(tensor)]
#define tensor_id_copy(id, backend_id, copy_id) sched->hv_tensor_copies[(id) * sched->n_backends * sched->n_copies + (backend_id) * sched->n_copies + (copy_id)]
#define tensor_copy(tensor, backend_id, copy_id) tensor_id_copy(hash_id(tensor), backend_id, copy_id)

static void ggml_backend_sched_split_inputs_grow(struct ggml_backend_sched_split * split) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (split->inputs_capacity > 0) {
        new_cap = 2*split->inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing split inputs capacity from %d to %d\n", __func__, split->inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) split->inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow split inputs container");
    }
    split->inputs = pnew;
    auto * nnew = (bool *) realloc((void *) split->inputs_needed, new_cap * sizeof(bool));
    GGML_ASSERT(nnew != NULL);
    split->inputs_needed = nnew;
    split->inputs_capacity = new_cap;
}

static bool ggml_backend_sched_is_host_weight(const struct ggml_tensor * t) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    return buf != NULL &&
        ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(buf);
}

static void ggml_backend_sched_graph_inputs_grow(ggml_backend_sched_t sched) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (sched->graph_inputs_capacity > 0) {
        new_cap = 2*sched->graph_inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing graph inputs capacity from %d to %d\n", __func__, sched->graph_inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) sched->graph_inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow graph inputs container");
    }
    sched->graph_inputs = pnew;
    sched->graph_inputs_capacity = new_cap;
}

// returns the priority of the backend, lower id is higher priority
static int ggml_backend_sched_backend_id(ggml_backend_sched_t sched, ggml_backend_t backend) {
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->backends[i] == backend) {
            return i;
        }
    }
    return -1;
}

static int ggml_backend_sched_backend_from_buffer(ggml_backend_sched_t sched, const struct ggml_tensor * tensor, const struct ggml_tensor * op) {
    ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (buffer == NULL) {
        return -1;
    }

    // find highest prio backend that supports the buffer type and the op
    for (int i = 0; i < sched->n_backends; i++) {
        if (ggml_backend_supports_buft(sched->backends[i], buffer->buft) &&
            ggml_backend_supports_op(sched->backends[i], op)) {
            return i;
        }
    }

#ifndef NDEBUG
    GGML_LOG_DEBUG("%s: warning: no backend supports op %s with a weight with buffer type %s used in tensor %s, the weight will need to be copied\n",
        __func__, ggml_op_desc(tensor), ggml_backend_buffer_name(buffer), tensor->name);
#endif

    return -1;
}

#if 0
#define GGML_SCHED_MAX_SPLITS_DEBUG 4096
static char causes[GGML_DEFAULT_GRAPH_SIZE*16 + GGML_SCHED_MAX_SPLITS_DEBUG*GGML_SCHED_MAX_SPLIT_INPUTS][128]; // debug only
#define SET_CAUSE(node, ...) sprintf(causes[hash_id(node)], __VA_ARGS__)
#define GET_CAUSE(node) causes[hash_id(node)]
#else
#define SET_CAUSE(node, ...)
#define GET_CAUSE(node) ""
#endif

// returns the backend that should be used for the node based on the current locations
static int ggml_backend_sched_backend_id_from_cur(ggml_backend_sched_t sched, struct ggml_tensor * tensor) {
    // assign pre-allocated nodes to their backend
    int cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor, tensor);
    if (cur_backend_id != -1) {
        SET_CAUSE(tensor, "1.dst");
        return cur_backend_id;
    }

    // view_src
    if (tensor->view_src != NULL) {
        cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor->view_src, tensor);
        if (cur_backend_id != -1) {
            SET_CAUSE(tensor, "1.vsrc");
            return cur_backend_id;
        }
    }

    if (tensor->buffer || (tensor->view_src && tensor->view_src->buffer)) {
        // since the tensor is pre-allocated, it cannot be moved to another backend
        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        GGML_ABORT("pre-allocated tensor (%s) in a buffer (%s) that cannot run the operation (%s)", tensor->name, ggml_backend_buffer_name(buffer), ggml_op_name(tensor->op));
    }

    // graph input
    if (tensor->flags & GGML_TENSOR_FLAG_INPUT) {
        cur_backend_id = sched->n_backends - 1; // last backend (assumed CPU)
        SET_CAUSE(tensor, "1.inp");
        return cur_backend_id;
    }

    // operations with weights are preferably run on the same backend as the weights
    // TODO: there are exceptions (see below) - not an ideal solution
    bool allow = true;

    // skip ROPE since the rope freqs tensor is too small to choose a backend based on it
    allow = allow && tensor->op != GGML_OP_ROPE;

    // skip FLASH_ATTN_EXT since the sinks tensor is too small to choose a based based on it
    allow = allow && tensor->op != GGML_OP_FLASH_ATTN_EXT;

    if (allow) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const struct ggml_tensor * src = tensor->src[i];
            if (src == NULL) {
                continue;
            }
            if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                int src_backend_id = ggml_backend_sched_backend_from_buffer(sched, src, tensor);
                // check if a backend with higher prio wants to offload the op
                if (sched->op_offload && src_backend_id == sched->n_backends - 1 && ggml_backend_buffer_is_host(src->buffer)) {
                    for (int b = 0; b < src_backend_id; b++) {
                        if (ggml_backend_supports_op(sched->backends[b], tensor) && ggml_backend_offload_op(sched->backends[b], tensor)) {
                            SET_CAUSE(tensor, "1.off");
                            return b;
                        }
                    }
                }
                SET_CAUSE(tensor, "1.wgt%d", i);
                return src_backend_id;
            }
        }
    }

    return -1;
}

static char * fmt_size(size_t size) {
    static char buffer[128];
    if (size >= 1024*1024) {
        snprintf(buffer, sizeof(buffer), "%zuM", size/1024/1024);
    } else {
        snprintf(buffer, sizeof(buffer), "%zuK", size/1024);
    }
    return buffer;
}

static void ggml_backend_sched_print_assignments(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    int cur_split = 0;
    for (int i = 0; i < graph->n_nodes; i++) {
        if (cur_split < sched->n_splits && i == sched->splits[cur_split].i_start) {
            ggml_backend_t split_backend = sched->backends[sched->splits[cur_split].backend_id];
            GGML_LOG_DEBUG("\n## SPLIT #%d: %s # %d inputs", cur_split, ggml_backend_name(split_backend),
                sched->splits[cur_split].n_inputs);
            for (int j = 0; j < sched->splits[cur_split].n_inputs; j++) {
                if (j == 0) {
                    GGML_LOG_DEBUG(": ");
                }
                GGML_LOG_DEBUG("[%s (%5.5s)] ", sched->splits[cur_split].inputs[j]->name,
                    fmt_size(ggml_nbytes(sched->splits[cur_split].inputs[j])));
            }
            GGML_LOG_DEBUG("\n");
            cur_split++;
        }
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        if (sched->debug > 1) {
            ggml_backend_t tensor_backend = ggml_backend_sched_get_tensor_backend(sched, node);
            GGML_LOG_DEBUG("node #%3d (%10.10s): %20.20s (%5.5s) [%5.5s %8.8s] use=%d,c=%d:", i, ggml_op_desc(node), node->name,
                fmt_size(ggml_nbytes(node)), tensor_backend ? ggml_backend_name(tensor_backend) : "NULL", GET_CAUSE(node),
                graph->use_counts[ggml_hash_find(&graph->visited_hash_set, node)], node->flags & GGML_TENSOR_FLAG_COMPUTE ? 1 : 0);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                size_t src_id = ggml_hash_find(&sched->hash_set, src);
                int src_backend_id = (src_id != GGML_HASHSET_FULL && ggml_bitset_get(sched->hash_set.used, src_id))
                    ? sched->hv_tensor_backend_ids[src_id] : -1;
                ggml_backend_t src_backend = src_backend_id != -1 ? sched->backends[src_backend_id] : NULL;
                GGML_LOG_DEBUG(" %20.20s (%5.5s) [%5.5s %8.8s]", src->name,
                    fmt_size(ggml_nbytes(src)), src_backend ? ggml_backend_name(src_backend) : "NULL", GET_CAUSE(src));
            }
            GGML_LOG_DEBUG("\n");
        }
    }
}

static bool ggml_backend_sched_buffer_supported(ggml_backend_sched_t sched, struct ggml_tensor * t, int backend_id) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    ggml_backend_buffer_type_t buft = NULL;

    if (buf) {
        // the tensor is already allocated
        buft = buf->buft;
    } else {
        // see if the tensor already has a backend assigned, and use the buffer type of that backend
        int tensor_backend_id = tensor_backend_id(t);
        if (tensor_backend_id == -1 && t->view_src) {
            tensor_backend_id = tensor_backend_id(t->view_src);
        }
        if (tensor_backend_id != -1) {
            buft = sched->bufts[tensor_backend_id];
        }
    }

    return buft != NULL && ggml_backend_supports_buft(sched->backends[backend_id], buft);
}

static void ggml_backend_sched_set_if_supported(ggml_backend_sched_t sched, struct ggml_tensor * node, int cur_backend_id, int * node_backend_id) {
    if (ggml_backend_supports_op(sched->backends[cur_backend_id], node)) {
        *node_backend_id = cur_backend_id;
        SET_CAUSE(node, "2.sup");
    }
}

// assigns backends to ops and splits the graph into subgraphs that can be computed on the same backend
static void ggml_backend_sched_sig_mix(uint64_t * h, uint64_t v) {
    *h = (*h ^ v) * 1099511628211ULL; // FNV-1a
}

// A node's identity for caching. The pointer alone is not enough: llama.cpp rebuilds into a reset
//   ggml_context, so addresses recur and prefill and decode share them with different ne[]. Shape is not
//   enough either: two graphs at the same addresses with the same shapes can still differ in what a node
//   reads or writes - a view into a cache at another offset (the recurrent state slot of a different
//   sequence), an op parameter, a source - or in the compute flag alone, when ggml_build_forward_select
//   takes another branch. A reused uid makes ggml-cuda skip its own per-node comparison,
//   so cover what that comparison would have seen.
static uint64_t ggml_backend_sched_node_sig(const struct ggml_tensor * node) {
    uint64_t h = 1469598103934665603ULL;

    ggml_backend_sched_sig_mix(&h, (uint64_t) (uintptr_t) node);
    ggml_backend_sched_sig_mix(&h, (uint64_t) node->op);
    ggml_backend_sched_sig_mix(&h, (uint64_t) (uint32_t) node->flags);
    ggml_backend_sched_sig_mix(&h, (uint64_t) (uintptr_t) node->data);
    ggml_backend_sched_sig_mix(&h, (uint64_t) node->view_offs);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        ggml_backend_sched_sig_mix(&h, (uint64_t) node->ne[i]);
        ggml_backend_sched_sig_mix(&h, (uint64_t) node->nb[i]);
    }
    for (size_t i = 0; i < GGML_MAX_OP_PARAMS / sizeof(int32_t); i++) {
        ggml_backend_sched_sig_mix(&h, (uint64_t) (uint32_t) node->op_params[i]);
    }
    for (int j = 0; j < GGML_MAX_SRC; j++) {
        const struct ggml_tensor * src = node->src[j];
        ggml_backend_sched_sig_mix(&h, (uint64_t) (uintptr_t) src);
        if (src == NULL) {
            continue;
        }
        ggml_backend_sched_sig_mix(&h, (uint64_t) (uintptr_t) src->data);
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            ggml_backend_sched_sig_mix(&h, (uint64_t) src->ne[i]);
        }
    }
    return h;
}

void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    // reset splits
    sched->n_splits = 0;
    sched->n_graph_inputs = 0;
    sched->is_reset = false;

    struct ggml_init_params params = {
        /* .mem_size =   */ sched->context_buffer_size,
        /* .mem_buffer = */ sched->context_buffer,
        /* .no_alloc =   */ true
    };

    ggml_free(sched->ctx);

    sched->ctx = ggml_init(params);
    if (sched->ctx == NULL) {
        GGML_ABORT("%s: failed to initialize context\n", __func__);
    }

    {
        bool graph_same = sched->prev_n_node_sig == graph->n_nodes && graph->n_nodes > 0;
        for (int i = 0; graph_same && i < graph->n_nodes; i++) {
            graph_same = sched->prev_node_sig[i] == ggml_backend_sched_node_sig(graph->nodes[i]);
        }
        if (!graph_same) {
            if (sched->prev_n_node_sig < graph->n_nodes) {
                sched->prev_node_sig = (uint64_t *) realloc(sched->prev_node_sig, graph->n_nodes*sizeof(uint64_t));
                GGML_ASSERT(sched->prev_node_sig);
            }
            for (int i = 0; i < graph->n_nodes; i++) {
                sched->prev_node_sig[i] = ggml_backend_sched_node_sig(graph->nodes[i]);
            }
            sched->prev_n_node_sig   = graph->n_nodes;
            sched->prev_graph_uid    = ggml_graph_next_uid();
            sched->prev_n_split_uids = 0; // force the splits below to be restamped too
        }
        graph->uid = sched->prev_graph_uid;
    }

    // pass 1: assign backends to ops with pre-allocated inputs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        int * leaf_backend_id = &tensor_backend_id(leaf);
        // do not overwrite user assignments
        if (*leaf_backend_id == -1) {
            *leaf_backend_id = ggml_backend_sched_backend_id_from_cur(sched, leaf);
        }
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * node_backend_id = &tensor_backend_id(node);
        // do not overwrite user assignments
        if (*node_backend_id == -1) {
            *node_backend_id = ggml_backend_sched_backend_id_from_cur(sched, node);

#if 0
            // src
            if (node->op == GGML_OP_NONE) {
                continue;
            }

            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                int * src_backend_id = &tensor_backend_id(src);
                if (*src_backend_id == -1) {
                    *src_backend_id = ggml_backend_sched_backend_id_from_cur(sched, src);
                }
            }
#endif
        }
    }

    // pass 2: expand current backend assignments
    // assign the same backend to adjacent nodes
    // expand gpu backends (i.e. non last prio) up and down, ignoring cpu (the lowest priority backend)
    // thus, cpu will never be used unless weights are on cpu, or there are no gpu ops between cpu ops
    // ops unsupported by the backend being expanded will be left unassigned so that they can be assigned later when the locations of its inputs are known
    // expand gpu down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand gpu up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }

    // pass 3: upgrade nodes to higher prio backends with compatible buffer types
    // if the tensor is already in the same buffer type (*) as another higher priority backend, we should move it there
    // however, we also need to verify that the sources are in compatible buffer types
    // (*) the actual requirement is more relaxed, the buffer type of the backend should be supported by all the users of this tensor further down the graph
    // however, this is slow to verify, so we have a more strict requirement that the buffer type is the same
    // this is not uncommon since multiple backends can use host memory, with the same buffer type (eg. BLAS and CPU)
    // additionally, set remaining unassigned nodes to the backend with the most supported inputs
    // only nodes that could not be assigned during expansion due to the backend not supporting the op should be unassigned at this point
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        int * node_backend_id = &tensor_backend_id(node);
        if (*node_backend_id == -1) {
            // unassigned node: find the backend with the most supported inputs
            int n_supported_best = -1;
            for (int b = 0; b < sched->n_backends; b++) {
                if (ggml_backend_supports_op(sched->backends[b], node)) {
                    int n_supported = 0;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if ((tensor_backend_id(src) != -1 || tensor_backend_id(src->view_src) != -1) && ggml_backend_sched_buffer_supported(sched, src, b)) {
                            n_supported++;
                        }
                    }
                    if (n_supported > n_supported_best) {
                        n_supported_best = n_supported;
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.best");
                    }
                }
            }
        } else {
            // assigned node: upgrade to higher prio backend if possible
            for (int b = 0; b < *node_backend_id; b++) {
                if (sched->bufts[b] == sched->bufts[*node_backend_id] && ggml_backend_supports_op(sched->backends[b], node)) {
                    bool supported = true;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if (!ggml_backend_sched_buffer_supported(sched, src, b)) {
                            supported = false;
                            break;
                        }
                    }
                    if (supported) {
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.upg");
                        break;
                    }
                }
            }
        }
    }

    // pass 4: assign backends to remaining src from dst and view_src
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * cur_backend_id = &tensor_backend_id(node);
        if (node->view_src != NULL) {
            const int view_backend_id = tensor_backend_id(node->view_src);
            if (view_backend_id != -1 && (*cur_backend_id == -1 || !ggml_backend_sched_buffer_supported(sched, node->view_src, *cur_backend_id))) {
                // An in-place result must be written to the original buffer even if the scheduler copies its inputs.
                *cur_backend_id = -1;
                ggml_backend_sched_set_if_supported(sched, node, view_backend_id, cur_backend_id);
                for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
                    if (ggml_backend_sched_buffer_supported(sched, node->view_src, b)) {
                        ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
                    }
                }
                GGML_ASSERT(*cur_backend_id != -1);
                SET_CAUSE(node, "4.vsrc");
            }
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            int * src_backend_id = &tensor_backend_id(src);
            if (*src_backend_id == -1) {
                if (src->view_src != NULL) {
                    // views are always on the same backend as the source
                    *src_backend_id = tensor_backend_id(src->view_src);
                    SET_CAUSE(src, "4.vsrc");
                } else {
                    *src_backend_id = *cur_backend_id;
                    SET_CAUSE(src, "4.cur");
                }
            }
        }
        // if the node is still unassigned, assign it to the first backend that supports it
        for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
            ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
        }
        GGML_ASSERT(*cur_backend_id != -1);
    }

    // pass 5: split graph, find tensors that need to be copied
    {
        int i_split = 0;
        struct ggml_backend_sched_split * split = &sched->splits[0];
        // find the backend of the first split, skipping view ops
        int i = 0;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (!ggml_is_view_op(node->op)) {
                split->backend_id = tensor_backend_id(node);
                break;
            }
        }
        split->i_start = 0;
        split->n_inputs = 0;
        int cur_backend_id = split->backend_id;
        // the split and input index of each input copy, keyed by its copy 0
        std::unordered_map<const ggml_tensor *, std::pair<int, int>> copy_owner;
        bool split_has_nodes = false;
        sched->has_scaled_mm_id = false;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];

            if (ggml_is_view_op(node->op)) {
                continue;
            }

            if (node->op == GGML_OP_MUL_MAT_ID && (ggml_get_src_scale(node, 0) != NULL || ggml_get_src_scale(node, 1) != NULL)) {
                sched->has_scaled_mm_id = true;
            }

            const int node_backend_id = tensor_backend_id(node);

            GGML_ASSERT(node_backend_id != -1); // all nodes should be assigned by now, this can happen if there is no CPU fallback

            // check if we should start a new split based on the sources of the current node
            // this also applies to a split without inputs, e.g. one that follows a split that only writes to a host buffer
            bool need_new_split = false;
            if (node_backend_id == cur_backend_id && split_has_nodes) {
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    struct ggml_tensor * src = node->src[j];
                    if (src == NULL) {
                        continue;
                    }
                    // check if a weight is on a different and incompatible backend
                    // by starting a new split, the memory of the previously offloaded weights can be reused
                    ggml_backend_buffer_t src_buf = src->view_src ? src->view_src->buffer : src->buffer;
                    if (src_buf != NULL && src_buf->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        int src_backend_id = tensor_backend_id(src);
                        if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id) &&
                                !ggml_backend_meta_gathers_node(sched->backends[cur_backend_id], node, src)) {
                            need_new_split = true;
                            break;
                        }
                    }
                }
            }

            if (node_backend_id != cur_backend_id || need_new_split) {
                split->i_end = i;
                i_split++;
                if (i_split >= sched->splits_capacity) {
                    int old_cap = sched->splits_capacity;
                    sched->splits_capacity *= 2;
                    sched->splits = (ggml_backend_sched_split *)
                        realloc(sched->splits, sched->splits_capacity * sizeof(struct ggml_backend_sched_split));
                    GGML_ASSERT(sched->splits != NULL);
                    for (int k = old_cap; k < sched->splits_capacity; k++) {
                        memset(&sched->splits[k], 0, sizeof(struct ggml_backend_sched_split));
                    }
                }
                split = &sched->splits[i_split];
                split->backend_id = node_backend_id;
                split->i_start = i;
                split->n_inputs = 0;
                cur_backend_id = node_backend_id;
            }
            split_has_nodes = true;

            // find inputs that are not on the same backend
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }

                size_t src_id = hash_id(src);
                const int src_backend_id = sched->hv_tensor_backend_ids[src_id];
                GGML_ASSERT(src_backend_id != -1); // all inputs should be assigned by now

                if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id) &&
                        !ggml_backend_meta_gathers_node(sched->backends[cur_backend_id], node, src)) {
                    // create a copy of the input in the split's backend
                    if (tensor_id_copy(src_id, cur_backend_id, 0) == NULL) {
                        ggml_backend_t backend = sched->backends[cur_backend_id];
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                            ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                            if (sched->n_copies > 1) {
                                ggml_set_input(tensor_copy);
                                ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                            }
                            tensor_id_copy(src_id, cur_backend_id, c) = tensor_copy;
                            SET_CAUSE(tensor_copy, "4.cpy");
                        }
                        int n_inputs = split->n_inputs++;
                        if (n_inputs >= split->inputs_capacity) {
                            ggml_backend_sched_split_inputs_grow(split);
                        }
                        split->inputs[n_inputs] = src;
                        split->inputs_needed[n_inputs] = false;
                        copy_owner[tensor_id_copy(src_id, cur_backend_id, 0)] = { i_split, n_inputs };
                    }
                    if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                        // the copy may belong to an earlier split of this backend
                        const auto it = copy_owner.find(tensor_id_copy(src_id, cur_backend_id, 0));
                        if (it != copy_owner.end()) {
                            sched->splits[it->second.first].inputs_needed[it->second.second] = true;
                        }
                    }
                    node->src[j] = tensor_id_copy(src_id, cur_backend_id, sched->cur_copy);
                }
            }
        }
        split->i_end = graph->n_nodes;
        sched->n_splits = i_split + 1;
    }

    if (sched->debug) {
        ggml_backend_sched_print_assignments(sched, graph);
    }

    // pass 6: collect all input tensors into graph_inputs
    //         this includes inputs not consumed by any node (e.g. the embeddings input of a text-only batch) so that
    //         the graph composition does not depend on which inputs are used, which would otherwise cause graph
    //         reallocations when switching between different types of batches [GGML_SCHED_DEBUG_REALLOC]
    if (sched->n_copies > 1) {
        for (int i = 0; i < graph->n_leafs; i++) {
            struct ggml_tensor * leaf = graph->leafs[i];
            if ((leaf->flags & GGML_TENSOR_FLAG_INPUT) == 0) {
                continue;
            }

            const size_t leaf_id = hash_id(leaf);
            const int leaf_backend_id = tensor_backend_id(leaf);
            GGML_ASSERT(leaf_backend_id != -1); // all leafs should be assigned by now

            if (tensor_id_copy(leaf_id, leaf_backend_id, 0) == NULL) {
                ggml_backend_t backend = sched->backends[leaf_backend_id];
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * tensor_copy;
                    if (c == sched->cur_copy) {
                        tensor_copy = leaf; // use the original tensor as the current copy
                    } else {
                        tensor_copy = ggml_dup_tensor_layout(sched->ctx, leaf);
                        ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), leaf->name, c);
                    }
                    ggml_set_input(tensor_copy);
                    ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                    tensor_id_copy(leaf_id, leaf_backend_id, c) = tensor_copy;
                    SET_CAUSE(tensor_copy, "6.cpy");
                }
            }

            int n_graph_inputs = sched->n_graph_inputs++;
            if (n_graph_inputs >= sched->graph_inputs_capacity) {
                ggml_backend_sched_graph_inputs_grow(sched);
            }
            sched->graph_inputs[n_graph_inputs] = leaf;
        }
    }

    // swap node_backend_ids and leaf _backend_ids with prevs
    {
        int * tmp = sched->node_backend_ids;
        sched->node_backend_ids = sched->prev_node_backend_ids;
        sched->prev_node_backend_ids = tmp;

        tmp = sched->leaf_backend_ids;
        sched->leaf_backend_ids = sched->prev_leaf_backend_ids;
        sched->prev_leaf_backend_ids = tmp;
    }

    // optimize the split graphs and collect the allocation dependencies and scratch tensors added by the backends
    // this needs to happen before we make graph_copy, so they are in sync
    // TODO: this may create many small allocations in the scheduler, restructure to use a flat array
    struct optimize_state {
        ggml_context * ctx;
        // node -> tensors kept allocated until the node has been computed
        std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> alloc_deps;
        // node -> scratch tensors allocated before the node is computed
        std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> scratch;
    } opt_state;
    opt_state.ctx = sched->ctx;

    struct ggml_backend_graph_optimize_params opt_params = {
        /* .add_alloc_dep = */ [](void * user_data, ggml_tensor * tensor, ggml_tensor * until) {
            auto & state = *(optimize_state *) user_data;
            std::vector<ggml_tensor *> & keep = state.alloc_deps[until];
            if (std::find(keep.begin(), keep.end(), tensor) == keep.end()) {
                keep.push_back(tensor);
            }
        },
        /* .add_scratch   = */ [](void * user_data, size_t nbytes, ggml_tensor * first, ggml_tensor * last) {
            auto & state = *(optimize_state *) user_data;
            GGML_ASSERT(nbytes > 0);
            ggml_tensor * t = ggml_new_tensor_1d(state.ctx, GGML_TYPE_I8, (int64_t) nbytes);
            std::vector<ggml_tensor *> & first_scratch = state.scratch[first];
            ggml_format_name(t, "scratch-%zu (%s)", first_scratch.size(), first->name);
            first_scratch.push_back(t);
            // the scratch tensor has no other users, the dep at `last` is what frees it
            state.alloc_deps[last].push_back(t);
            return t;
        },
        /* .user_data     = */ &opt_state,
    };

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        split->graph = ggml_graph_view(graph, split->i_start, split->i_end);

        ggml_backend_graph_optimize(sched->backends[split->backend_id], &split->graph, &opt_params);
    }

    const auto & alloc_deps = opt_state.alloc_deps;

    // each dep is added to graph_copy as a GGML_OP_NONE node with the kept tensors as srcs
    int n_dep_nodes = 0;
    for (const auto & it : alloc_deps) {
        n_dep_nodes += (it.second.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC;
    }

    // each scratch tensor is added to graph_copy as a GGML_OP_NONE node right before its first user
    // scratch tensors not yet added to graph_copy
    std::unordered_set<ggml_tensor *> scratch_pending;
    for (const auto & it : opt_state.scratch) {
        scratch_pending.insert(it.second.begin(), it.second.end());
    }
    const int n_scratch_nodes = (int) scratch_pending.size();

    int total_inputs = sched->n_graph_inputs;
    for (int i = 0; i < sched->n_splits; i++) {
        total_inputs += sched->splits[i].n_inputs;
    }
    int graph_size = std::max(graph->n_nodes, graph->n_leafs) + total_inputs * 2 * sched->n_copies + n_dep_nodes + n_scratch_nodes;

    // remember the actual graph_size for performing reallocation checks later
    sched->prev_graph_size = sched->graph_size;
    sched->graph_size = graph_size;

    if (sched->graph.size < graph_size) {
        sched->graph.size = graph_size;
        sched->graph.nodes = (ggml_tensor **) realloc(sched->graph.nodes, graph_size * sizeof(struct ggml_tensor *));
        sched->graph.leafs = (ggml_tensor **) realloc(sched->graph.leafs, graph_size * sizeof(struct ggml_tensor *));
        GGML_ASSERT(sched->graph.nodes != NULL);
        GGML_ASSERT(sched->graph.leafs != NULL);
    }
    sched->graph.n_nodes = 0;
    sched->graph.n_leafs = 0;

    struct ggml_cgraph * graph_copy = &sched->graph;

    int n_dep_nodes_added = 0;

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];

        // add inputs to the graph copy so that they are allocated by ggml-alloc at the start of the split
        for (int j = 0; j < split->n_inputs; j++) {
            assert(graph_copy->size > (graph_copy->n_nodes + 1));

            struct ggml_tensor * input = split->inputs[j];
            const size_t input_id = hash_id(input);
            struct ggml_tensor * input_cpy = tensor_id_copy(input_id, split->backend_id, sched->cur_copy);

            // add a dependency to the input source so that it is not freed before the copy is done
            struct ggml_tensor * input_dep = ggml_view_tensor(sched->ctx, input);
            input_dep->src[0] = input;
            sched->node_backend_ids[graph_copy->n_nodes] = sched->hv_tensor_backend_ids[input_id];
            graph_copy->nodes[graph_copy->n_nodes++] = input_dep;

            // add a dependency to the input copy so that it is allocated at the start of the split
            sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
            graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
        }

        for (int j = split->i_start; j < split->i_end; j++) {
            // add the scratch tensors first so that they are allocated before this node is computed
            if (!scratch_pending.empty()) {
                auto it = opt_state.scratch.find(graph->nodes[j]);
                if (it != opt_state.scratch.end()) {
                    for (ggml_tensor * t : it->second) {
                        assert(graph_copy->size > graph_copy->n_nodes);
                        sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                        graph_copy->nodes[graph_copy->n_nodes++] = t;
                        scratch_pending.erase(t);
                    }
                }
            }

            assert(graph_copy->size > graph_copy->n_nodes);
            sched->node_backend_ids[graph_copy->n_nodes] = tensor_backend_id(graph->nodes[j]);
            graph_copy->nodes[graph_copy->n_nodes++] = graph->nodes[j];

            if (alloc_deps.empty()) {
                continue;
            }

            // add a dependency node so that the kept tensors are not freed before this node is computed
            auto it = alloc_deps.find(graph->nodes[j]);
            if (it != alloc_deps.end()) {
                const std::vector<ggml_tensor *> & keep = it->second;
                for (size_t k = 0; k < keep.size(); k += GGML_MAX_SRC) {
                    struct ggml_tensor * dep = ggml_view_tensor(sched->ctx, keep[k]);
                    for (size_t s = 0; s < GGML_MAX_SRC && k + s < keep.size(); s++) {
                        // a scratch tensor freed before it was allocated: its `last` comes before its `first`
                        GGML_ASSERT(scratch_pending.count(keep[k + s]) == 0 && "add_scratch: last is before first");
                        dep->src[s] = keep[k + s];
                    }
                    assert(graph_copy->size > graph_copy->n_nodes);
                    sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                    graph_copy->nodes[graph_copy->n_nodes++] = dep;
                    n_dep_nodes_added++;
                }
            }
        }
    }

    // a mismatch means a backend added a dep with an `until` tensor that is not a node of the optimized graph
    GGML_ASSERT(n_dep_nodes_added == n_dep_nodes);
    // a scratch tensor left over means a backend passed a `first` tensor that is not a node of the optimized graph
    GGML_ASSERT(scratch_pending.empty() && "add_scratch: first is not a node of the graph");

    if (sched->n_copies > 1) {
        // add input copies as leafs so that they are allocated first
        for (int i = 0; i < sched->n_graph_inputs; i++) {
            struct ggml_tensor * input = sched->graph_inputs[i];
            size_t id = hash_id(input);
            int backend_id = tensor_backend_id(input);
            for (int c = 0; c < sched->n_copies; c++) {
                struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                assert(graph_copy->size > graph_copy->n_leafs);
                graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
            }
        }

        for (int i = 0; i < sched->n_splits; i++) {
            struct ggml_backend_sched_split * split = &sched->splits[i];
            int backend_id = split->backend_id;
            for (int j = 0; j < split->n_inputs; j++) {
                struct ggml_tensor * input = split->inputs[j];
                size_t id = hash_id(input);
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                    sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                    assert(graph_copy->size > graph_copy->n_leafs);
                    graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
                }
            }
        }
    }

    // add leafs from the original graph
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        sched->leaf_backend_ids[graph_copy->n_leafs] = tensor_backend_id(leaf);
        assert(graph_copy->size > graph_copy->n_leafs);
        graph_copy->leafs[graph_copy->n_leafs++] = leaf;
    }

    // set ids for all splits - same rule as the graph above, only restamp what actually changed
    {
        bool splits_same = sched->prev_n_split_uids == sched->n_splits;
        for (int i = 0; splits_same && i < sched->n_splits; i++) {
            splits_same = sched->prev_split_sig[3*i + 0] == sched->splits[i].graph.n_nodes &&
                          sched->prev_split_sig[3*i + 1] == sched->splits[i].n_inputs &&
                          sched->prev_split_sig[3*i + 2] == sched->splits[i].backend_id;
        }
        if (!splits_same) {
            if (sched->prev_n_split_uids < sched->n_splits) {
                sched->prev_split_uids = (uint64_t *) realloc(sched->prev_split_uids, sched->n_splits*sizeof(uint64_t));
                sched->prev_split_sig  = (int *)      realloc(sched->prev_split_sig,  3*sched->n_splits*sizeof(int));
                GGML_ASSERT(sched->prev_split_uids && sched->prev_split_sig);
            }
            for (int i = 0; i < sched->n_splits; i++) {
                sched->prev_split_uids[i]    = ggml_graph_next_uid();
                sched->prev_split_sig[3*i+0] = sched->splits[i].graph.n_nodes;
                sched->prev_split_sig[3*i+1] = sched->splits[i].n_inputs;
                sched->prev_split_sig[3*i+2] = sched->splits[i].backend_id;
            }
            sched->prev_n_split_uids = sched->n_splits;
        }
        for (int i = 0; i < sched->n_splits; ++i) {
            sched->splits[i].graph.uid = sched->prev_split_uids[i];
        }
    }
}

// A split of a meta backend fed a non-weight host input of at least 1 MiB, the embeddings or the KQ mask of a
//   prefill batch. Before the allocation a graph input has no buffer yet, so go by the backend it was assigned to.
static bool ggml_backend_sched_meta_prefill(ggml_backend_sched_t sched) {
    for (int i = 0; i < sched->n_splits; i++) {
        const struct ggml_backend_sched_split * split = &sched->splits[i];
        if (!ggml_backend_is_meta(sched->backends[split->backend_id])) {
            continue;
        }
        for (int j = 0; j < split->n_inputs; j++) {
            struct ggml_tensor * input = split->inputs[j];
            const int input_backend_id = tensor_backend_id(input);
            const bool weight = input->buffer && ggml_backend_buffer_get_usage(input->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
            if (!weight && input_backend_id >= 0 && ggml_backend_buft_is_host(sched->bufts[input_backend_id]) &&
                    ggml_nbytes(input) >= (1u << 20)) {
                return true;
            }
        }
    }
    return false;
}

static void ggml_backend_sched_on_realloc(ggml_backend_sched_t sched, bool backend_ids_changed, bool graph_size_changed) {
    if (sched->callback_realloc != NULL) {
        sched->callback_realloc(sched, &sched->graph, backend_ids_changed, graph_size_changed, sched->callback_realloc_user_data);
    }

    if (sched->debug_realloc > 0) {
        // we are interested only in situations where the graph was reallocated even though its size remained the same [GGML_SCHED_DEBUG_REALLOC]
        // example: https://github.com/ggml-org/llama.cpp/pull/17143
        // a scheduler that was never reserved (llama's graph slots) sizes its buffers by its graphs, so it grows
        const bool unexpected = sched->reserved && !backend_ids_changed && !graph_size_changed && !ggml_gallocr_edges_changed(sched->galloc);

        if (unexpected || sched->debug_realloc > 1) {
            GGML_ABORT("%s: unexpected graph reallocation (graph size = %d, nodes = %d, leafs = %d), debug_realloc = %d\n", __func__,
                    sched->graph_size, sched->graph.n_nodes, sched->graph.n_leafs, sched->debug_realloc);
        }
    }
}

static size_t ggml_backend_sched_get_buffers_size(ggml_backend_sched_t sched) {
    size_t size = 0;
    for (int i = 0; i < sched->n_backends; i++) {
        size += ggml_gallocr_get_buffer_size(sched->galloc, i);
    }
    return size;
}

static bool ggml_backend_sched_alloc_splits(ggml_backend_sched_t sched) {
    bool backend_ids_changed = false;
    for (int i = 0; i < sched->graph.n_nodes; i++) {
        if (sched->node_backend_ids[i] != sched->prev_node_backend_ids[i] &&
            sched->bufts[sched->node_backend_ids[i]] != sched->bufts[sched->prev_node_backend_ids[i]]) {
            backend_ids_changed = true;
            break;
        }
    }
    if (!backend_ids_changed) {
        for (int i = 0; i < sched->graph.n_leafs; i++) {
            if (sched->leaf_backend_ids[i] != sched->prev_leaf_backend_ids[i] &&
                sched->bufts[sched->leaf_backend_ids[i]] != sched->bufts[sched->prev_leaf_backend_ids[i]]) {
                backend_ids_changed = true;
                break;
            }
        }
    }

    // allocate graph
    if (backend_ids_changed || !ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: failed to allocate graph, reserving (backend_ids_changed = %d)\n", __func__, backend_ids_changed);
#endif

        // a reallocation with an unchanged graph size means that the previous reservation was not sufficient
        const bool graph_size_changed = sched->prev_graph_size != sched->graph_size;

        // a scheduler that shares its buffers plans each new graph in buffers sized for the graphs of all its users,
        // so only a growth of the buffers is a reallocation
        const bool shared = ggml_gallocr_buf_pool_shared(sched->galloc);
        if (!shared) {
            ggml_backend_sched_on_realloc(sched, backend_ids_changed, graph_size_changed);
        }

        // the re-allocation may cause the split inputs to be moved to a different address
        // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
        //
        // Except a meta backend at prefill. Nothing it has queued reads a tensor the re-allocation can move: its
        //   non-weight inputs from host memory are copied after a wait for the devices (it has no events) and its
        //   async copies are weights only. A buffer that has to grow is freed after a wait for all devices: cudaFree
        //   waits for the device of the buffer only, but the others read it too (peer access in the allreduce).
        //   Waiting always held the host while it could have built the next ubatch, with the GPUs idle afterwards: at
        //   the second ubatch of every long prompt, whose KQ mask outgrows the layout of the first, it was ~450 ms on
        //   Ornith at ubatch 4096. Decode keeps the wait. GGML_SCHED_REALLOC_SYNC=1 waits always.
        static const bool realloc_sync = getenv("GGML_SCHED_REALLOC_SYNC") != nullptr;
        const bool skip_meta = !realloc_sync && ggml_backend_sched_meta_prefill(sched);
        for (int i = 0; i < sched->n_backends; i++) {
            if (skip_meta && ggml_backend_is_meta(sched->backends[i])) {
                continue;
            }
            ggml_backend_synchronize(sched->backends[i]);
        }
        void (*wait)(void *) = [](void * user_data) {
            auto * sched = (ggml_backend_sched_t) user_data;
            for (int i = 0; i < sched->n_backends; i++) {
                if (ggml_backend_is_meta(sched->backends[i])) {
                    ggml_backend_synchronize(sched->backends[i]);
                }
            }
        };
        ggml_gallocr_set_free_callback(sched->galloc, skip_meta ? wait : nullptr, sched);

        const size_t size_prev = shared ? ggml_backend_sched_get_buffers_size(sched) : 0;

        const bool reserved = ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids);
        ggml_gallocr_set_free_callback(sched->galloc, nullptr, nullptr);
        if (!reserved) {
            GGML_LOG_ERROR("%s: failed to reserve graph buffers\n", __func__);
            return false;
        }

        if (shared && ggml_backend_sched_get_buffers_size(sched) > size_prev) {
            ggml_backend_sched_on_realloc(sched, backend_ids_changed, graph_size_changed);
        }
        if (!ggml_gallocr_alloc_graph_reserved(sched->galloc, &sched->graph)) {
            GGML_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            return false;
        }
    }

    return true;
}

// GGML_MOE_IDS_TRACE=<file>: log which experts each ubatch routes to, one line per MoE layer.
// Rides on the readback the used-experts-only copy already does, so it costs no extra sync.
static void ggml_backend_sched_trace_moe_ids(ggml_backend_sched_t sched, long long eval, const char * name, int64_t n_expert,
        const ggml_tensor * ids_tensor, const std::vector<int32_t> & ids) {
    static const char * path = getenv("GGML_MOE_IDS_TRACE");
    if (path == nullptr) {
        return;
    }
    static FILE * out = fopen(path, "w");
    if (out == nullptr) {
        return;
    }

    // the routing weights too: the last ffn_moe_weights* node of this layer is the one the expert
    // outputs are scaled with, computed before the experts and kept until that mul runs
    std::vector<float> w;
    int il = -1;
    if (sscanf(name, "blk.%d.", &il) == 1) {
        char suffix[32];
        snprintf(suffix, sizeof(suffix), "-%d", il);
        const size_t ls = strlen(suffix);
        const ggml_tensor * wt = nullptr;
        for (int i = 0; i < sched->graph.n_nodes; i++) {
            const ggml_tensor * n = sched->graph.nodes[i];
            const size_t ln = strlen(n->name);
            if (strncmp(n->name, "ffn_moe_weights", 15) == 0 && ln > ls && strcmp(n->name + ln - ls, suffix) == 0) {
                wt = n;
            }
        }
        if (wt != nullptr && wt->type == GGML_TYPE_F32 && wt->buffer != nullptr && wt->data != nullptr &&
                ggml_is_contiguous(wt) && ggml_nelements(wt) == ggml_nelements(ids_tensor)) {
            w.resize(ggml_nelements(wt));
            ggml_backend_tensor_get(wt, w.data(), 0, ggml_nbytes(wt));
        }
    }

    for (int64_t i1 = 0; i1 < ids_tensor->ne[1]; i1++) {
        fprintf(out, "%lld %s %lld %lld", eval, name, (long long) n_expert, (long long) i1);
        for (int64_t i0 = 0; i0 < ids_tensor->ne[0]; i0++) {
            fprintf(out, " %d", ids[i1*ids_tensor->nb[1]/sizeof(int32_t) + i0*ids_tensor->nb[0]/sizeof(int32_t)]);
        }
        if (!w.empty()) {
            fprintf(out, " |");
            for (int64_t i0 = 0; i0 < ids_tensor->ne[0]; i0++) {
                fprintf(out, " %.5f", w[i1*ids_tensor->ne[0] + i0]);
            }
        }
        fprintf(out, "\n");
    }
    fflush(out);
}

// GGML_META_EXPERT_CACHE_STATS=1: report how many expert bytes the run moved through the range path.
static void ggml_backend_sched_expert_bytes_add(size_t n) {
    static const bool on = getenv("GGML_META_EXPERT_CACHE_STATS") != nullptr;
    if (!on) {
        return;
    }
    static size_t total = 0;
    static size_t calls = 0;
    static bool registered = false;
    if (!registered) {
        registered = true;
        atexit([]() {
            fprintf(stderr, "expert-copy: %.3f GiB in %zu ranges\n", total/1073741824.0, calls);
            fflush(stderr);
        });
    }
    total += n;
    calls++;
}

// GGML_META_EXPERT_CACHE=<n>: keep n experts of every offloaded MoE weight resident in a pool and
// move only what a ubatch is missing. The plan is made once per layer, from the ids all of that
// layer's expert weights share, so slot s means the same expert in each of their pools and one
// remapped ids tensor serves them all.
struct ggml_expert_cache_layer {
    std::vector<int32_t> slot_of;   // expert -> slot, -1 when not resident
    std::vector<int32_t> expert_of; // slot -> expert, -1 when the slot is free
    std::list<int32_t>   lru;       // slots, front = most recently used
    std::vector<std::list<int32_t>::iterator> lru_pos;
    // the ids remap lives here, not in the plan: it is the source of an async copy, so it has to
    // stay valid until the device reads it. This is rewritten only when the layer routes again.
    std::vector<int32_t> remap;
    std::vector<uint8_t> seen;      // scratch, experts routed to by the current ubatch
};

struct ggml_expert_cache_plan {
    bool valid = false;
    int  cap   = 0; // slots the pools must have; the plan's slot indices depend on it
    bool ids_written = false;
    std::vector<int32_t> miss_expert;
    std::vector<int32_t> miss_slot;
    const int32_t * remap = nullptr; // ids rewritten to slot indices, owned by the layer
};

// The cap starts from the environment but stays settable, so a tuner can sweep it inside one model
// load. Everything derived from it - the pools, the per-layer LRU, whether the cache is still on -
// keys off the generation, so a change invalidates them wherever they are noticed rather than
// needing a central teardown that would have to reach every backend.
static std::atomic<int> g_expert_cache_cap{-1};
static std::atomic<int> g_expert_cache_gen{0};
static std::atomic<bool> g_expert_cache_on{true};

int ggml_backend_expert_cache_cap(void) {
    int cap = g_expert_cache_cap.load(std::memory_order_relaxed);
    if (cap < 0) {
        cap = getenv("GGML_META_EXPERT_CACHE") ? atoi(getenv("GGML_META_EXPERT_CACHE")) : 0;
        g_expert_cache_cap.store(cap, std::memory_order_relaxed);
    }
    return cap;
}

int ggml_backend_expert_cache_generation(void) {
    return g_expert_cache_gen.load(std::memory_order_relaxed);
}

bool ggml_backend_expert_cache_degraded(void) {
    // off for the run either way: the pools would not fit, or the model turned the cache down
    return ggml_backend_meta_expert_cache_degraded() || !g_expert_cache_on.load(std::memory_order_relaxed);
}

void ggml_backend_expert_cache_set_cap(int cap) {
    if (cap == ggml_backend_expert_cache_cap()) {
        return;
    }
    g_expert_cache_cap.store(cap < 0 ? 0 : cap, std::memory_order_relaxed);
    g_expert_cache_gen.fetch_add(1, std::memory_order_relaxed);
    g_expert_cache_on.store(true, std::memory_order_relaxed);   // give the new cap a clean start
    ggml_backend_meta_expert_cache_rearm();
}

static int ggml_backend_sched_expert_cache_cap() {
    const int cap = ggml_backend_expert_cache_cap();

    // The pool only serves the staged path, which the meta backend joins only under
    // GGML_META_PARTIAL_COPY. Setting the cache alone still forces the unconditional MoE offload
    // (ggml_backend_meta_moe_offload_always), so a whole layer of experts moves per ubatch and the
    // cache never gets used - measured 30x slower than leaving both off.
    static const bool partial_copy = getenv("GGML_META_PARTIAL_COPY") != nullptr;
    if (cap > 0 && !partial_copy) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            GGML_LOG_WARN("%s: GGML_META_EXPERT_CACHE is set without GGML_META_PARTIAL_COPY=1: the expert "
                "cache cannot be used and every offloaded MoE weight moves a whole layer per ubatch. "
                "Set GGML_META_PARTIAL_COPY=1, or unset GGML_META_EXPERT_CACHE.\n", __func__);
        }
    }

    return cap;
}

static void ggml_backend_sched_expert_cache_plan_make(int64_t n_expert, int cap,
        const ggml_tensor * ids_tensor, const std::vector<int32_t> & ids, ggml_expert_cache_plan & plan) {
    static std::unordered_map<const ggml_tensor *, ggml_expert_cache_layer> layers;

    plan.valid = false;
    plan.ids_written = false;
    plan.miss_expert.clear();
    plan.miss_slot.clear();
    plan.remap = nullptr;

    // GGML_META_EXPERT_CACHE_IDENTITY=1: pool every expert at its own index, so the ids remap is the
    // identity. Saves no memory; isolates the pool and copy path from the remap when something is wrong.
    static const bool identity = getenv("GGML_META_EXPERT_CACHE_IDENTITY") != nullptr;
    if (identity) {
        cap = (int) n_expert;
    }
    plan.cap = cap;
    // an unusable cap is reported by ggml_backend_meta_moe_offload_always, which sees every MoE
    // matmul whether or not it ends up offloaded
    if (cap <= 0 || cap > n_expert || (!identity && cap == n_expert)) {
        return;
    }
    if (ids_tensor->nb[0] != sizeof(int32_t)) {
        return; // the remap is written back per row, so the ids inside a row must be dense
    }

    ggml_expert_cache_layer & L = layers[ids_tensor];
    // slot_of/expert_of/lru are all sized to cap, so a cap change has to rebuild them; the residency
    // they record belongs to pools that are being rebuilt at the new size anyway.
    if (L.expert_of.size() != (size_t) cap) {
        L = {};
    }
    if (L.slot_of.empty()) {
        L.slot_of.assign(n_expert, -1);
        L.expert_of.assign(cap, -1);
        L.lru_pos.resize(cap);
        for (int32_t sl = cap - 1; sl >= 0; sl--) {
            L.lru.push_front(sl);
            L.lru_pos[sl] = L.lru.begin();
        }
    }

    const size_t n_ids = size_t(ids_tensor->ne[0])*size_t(ids_tensor->ne[1]);
    L.remap.resize(n_ids);
    plan.remap = L.remap.data();

    // hits first, so admitting a miss never evicts an expert this same ubatch still needs
    auto touch = [&](int32_t sl) {
        L.lru.splice(L.lru.begin(), L.lru, L.lru_pos[sl]);
    };
    L.seen.assign(n_expert, 0);
    int64_t n_distinct = 0;
    for (int64_t i1 = 0; i1 < ids_tensor->ne[1]; i1++) {
        for (int64_t i0 = 0; i0 < ids_tensor->ne[0]; i0++) {
            const int32_t id = ids[i1*ids_tensor->nb[1]/sizeof(int32_t) + i0*ids_tensor->nb[0]/sizeof(int32_t)];
            if (id < 0 || id >= n_expert) {
                continue;
            }
            if (!L.seen[id]) {
                L.seen[id] = 1;
                n_distinct++;
            }
            if (L.slot_of[id] >= 0) {
                touch(L.slot_of[id]);
            }
        }
    }
    // More distinct experts than slots: once the free slots run out the victims would be this
    // ubatch's own hits. A single token stays within the cap once resident, a batch of several
    // tokens can exceed it at any time. Leave the plan invalid before anything is assigned, so the
    // residency stays intact for the next ubatch.
    if (n_distinct > cap) {
        return;
    }

    for (int64_t i1 = 0; i1 < ids_tensor->ne[1]; i1++) {
        for (int64_t i0 = 0; i0 < ids_tensor->ne[0]; i0++) {
            const int32_t id = ids[i1*ids_tensor->nb[1]/sizeof(int32_t) + i0*ids_tensor->nb[0]/sizeof(int32_t)];
            if (id < 0 || id >= n_expert) {
                return; // not routing we understand; leave the plan invalid
            }
            // GGML_META_EXPERT_CACHE_NOSKIP=1: recopy every routed expert instead of trusting the pool
            // to still hold it. Separates a broken copy from a pool that does not survive the token.
            static const bool noskip = getenv("GGML_META_EXPERT_CACHE_NOSKIP") != nullptr;
            if (noskip && L.slot_of[id] >= 0) {
                plan.miss_expert.push_back(id);
                plan.miss_slot.push_back(L.slot_of[id]);
            }
            if (L.slot_of[id] < 0) {
                const int32_t victim = identity ? id : L.lru.back();
                if (L.expert_of[victim] >= 0) {
                    L.slot_of[L.expert_of[victim]] = -1;
                }
                L.expert_of[victim] = id;
                L.slot_of[id] = victim;
                plan.miss_expert.push_back(id);
                plan.miss_slot.push_back(victim);
                touch(victim);
            }
            L.remap[i1*ids_tensor->ne[0] + i0] = L.slot_of[id];
        }
    }

    plan.valid = true;
}

static enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);

    // GGML_META_MMID_DEBUG=1: where each MUL_MAT_ID landed and what the offload decision saw. The
    // scheduler only moves a host weight to a GPU when op_offload is set and that backend answers yes
    // to both supports_op and offload_op - see ggml_backend_sched_backend_id_from_cur.
    static const bool mmid_debug = getenv("GGML_META_MMID_DEBUG") != nullptr;
    if (mmid_debug) {
        static bool mmid_shown = false;
        if (!mmid_shown) {
            mmid_shown = true;
            int printed = 0;
            for (int i = 0; i < sched->n_splits && printed < 6; i++) {
                struct ggml_backend_sched_split * sp = &sched->splits[i];
                for (int j = 0; j < sp->graph.n_nodes && printed < 6; j++) {
                    ggml_tensor * n = sp->graph.nodes[j];
                    if (n->op != GGML_OP_MUL_MAT_ID) {
                        continue;
                    }
                    printed++;
                    ggml_tensor * w = n->src[0];
                    const bool wgt  = w && w->buffer &&
                        ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
                    const bool host = w && w->buffer && ggml_backend_buffer_is_host(w->buffer);
                    fprintf(stderr, "mmid %-26s ran_on=%-28s src0=%-26s buf=%-16s wgt=%d host=%d ne2=%lld",
                        n->name, ggml_backend_name(sched->backends[sp->backend_id]),
                        w ? w->name : "?",
                        (w && w->buffer) ? ggml_backend_buffer_name(w->buffer) : "none",
                        (int) wgt, (int) host, (long long) (w ? w->ne[2] : -1));
                    for (int b = 0; b < sched->n_backends; b++) {
                        fprintf(stderr, " | %s sup=%d off=%d", ggml_backend_name(sched->backends[b]),
                            (int) ggml_backend_supports_op(sched->backends[b], n),
                            (int) ggml_backend_offload_op(sched->backends[b], n));
                    }
                    fprintf(stderr, " | op_offload=%d\n", (int) sched->op_offload);
                }
            }
            fflush(stderr);
        }
    }
    static long long moe_trace_eval = 0;
    moe_trace_eval++;

    struct ggml_backend_sched_split * splits = sched->splits;

    ggml_tensor * prev_ids_tensor = nullptr;
    // Re-read per graph: a cap change bumps the generation, which re-arms the cache and forces the
    // ADD_ID scan to run again for the new cap.
    static int  seen_gen  = -1;
    const int   cache_gen = ggml_backend_expert_cache_generation();
    static bool checked   = false;
    if (seen_gen != cache_gen) {
        seen_gen = cache_gen;
        checked  = false;
    }
    bool expert_cache_on = g_expert_cache_on.load(std::memory_order_relaxed) &&
        ggml_backend_sched_expert_cache_cap() > 0;
    if (expert_cache_on) {
        // The cache renames experts to pool slots, and ADD_ID indexes a full-size per-expert bias with
        // the same ids, so a model that has one (gpt-oss) would read the wrong bias. Only arch with
        // expert biases today, but detect the op rather than the arch.
        if (!checked) {
            checked = true;
            for (int i = 0; i < sched->graph.n_nodes; i++) {
                if (sched->graph.nodes[i]->op == GGML_OP_ADD_ID) {
                    GGML_LOG_WARN("%s: expert cache disabled, this model indexes a per-expert bias with ADD_ID\n",
                        __func__);
                    expert_cache_on = false;
                    g_expert_cache_on.store(false, std::memory_order_relaxed);
                    break;
                }
            }
        }
    }
    // the scales of a MUL_MAT_ID are indexed by expert too, with slots in the ids it would read the wrong ones
    if (expert_cache_on && sched->has_scaled_mm_id) {
        GGML_LOG_WARN("%s: expert cache disabled, this model indexes per-expert scales with the ids of MUL_MAT_ID\n", __func__);
        expert_cache_on = false;
        g_expert_cache_on.store(false, std::memory_order_relaxed);
    }
    ggml_expert_cache_plan expert_cache_plan;
    std::vector<int32_t> ids;
    std::vector<ggml_bitset_t> used_ids;

    int prev_backend_id = -1;

    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
        struct ggml_backend_sched_split * split = &splits[split_id];
        int split_backend_id = split->backend_id;
        ggml_backend_t split_backend = sched->backends[split_backend_id];

        // ensure the previous split's async work has completed before we start
        // this split, the allocator may have reused buffer regions across splits
        if (split->n_inputs == 0 && prev_backend_id >= 0 && prev_backend_id != split_backend_id) {
            if (sched->events[prev_backend_id][sched->cur_copy] != NULL) {
                ggml_backend_event_synchronize(sched->events[prev_backend_id][sched->cur_copy]);
            } else {
                ggml_backend_synchronize(sched->backends[prev_backend_id]);
            }
        }

        // copy the input tensors to the split backend
        bool user_inputs_waited = false;
        // A meta split writes every input to each device, and a synchronous copy is one round of the launch
        //   workers and a wait per device: DS4 decode has 26 inputs of a few bytes, ~0.4 ms per token with the
        //   GPUs idle. Collect the copies from host memory and write them in one batch, which still returns
        //   only once they have landed, so the caller may overwrite the host data afterwards.
        //   GGML_SCHED_SYNC_INPUT_COPY=1 restores the copy per input.
        static const bool sync_input_copy = getenv("GGML_SCHED_SYNC_INPUT_COPY") != nullptr;
        const bool batch_host_inputs = !sync_input_copy && ggml_backend_is_meta(split_backend);
        std::vector<ggml_tensor *> batch_dst;
        std::vector<const void *>  batch_src;
        auto copy_input = [&](struct ggml_tensor * src, struct ggml_tensor * dst) {
            if (batch_host_inputs && src->buffer && ggml_backend_buffer_is_host(src->buffer) &&
                    ggml_is_contiguous(src) && ggml_is_contiguous(dst) && ggml_nbytes(src) == ggml_nbytes(dst)) {
                batch_dst.push_back(dst);
                batch_src.push_back(src->data);
            } else {
                ggml_backend_tensor_copy(src, dst);
            }
        };
        // Whether split_backend has run everything queued on it: another input of the split then needs no sync of its own.
        //   Queued work comes from the batch flush, a staged weight and the expert paths, not from a sync or a copy that
        //   only joins the batch. A meta backend syncs every device per call: Qwen3.8-Flash decode synchronized each
        //   GPU 5 times before its first launch, for one user input and two outputs of the CPU split.
        //   GGML_SCHED_SYNC_EACH_INPUT=1 syncs for every input again.
        static const bool sync_each_input = getenv("GGML_SCHED_SYNC_EACH_INPUT") != nullptr;
        bool split_synced = false;
        auto sync_split = [&]() {
            if (!split_synced || sync_each_input) {
                ggml_backend_synchronize(split_backend);
                split_synced = true;
            }
        };
        auto flush_inputs = [&]() {
            if (!batch_dst.empty()) {
                ggml_backend_meta_set_tensors(split_backend, batch_dst.size(), batch_dst.data(), batch_src.data());
                batch_dst.clear();
                batch_src.clear();
                split_synced = false;
            }
        };
        // The host inputs of a backend whose set_tensor_async is ordered with its compute (CUDA) are queued on its stream,
        //   behind the work that still reads their copies, instead of a sync and a blocking copy each. One sync after them
        //   frees the host data again, before the host weights are queued, so that it does not wait for their uploads.
        //   Only with the single copy slot (no pipeline parallelism), and not for the meta backend, which batches its host
        //   inputs above. GGML_SCHED_SYNC_INPUT_COPY=1 restores the blocking copies here too.
        const bool async_host_inputs = !sync_input_copy && sched->fast_async_host_input[split_backend_id] &&
            sched->events[split_backend_id][sched->cur_copy] == NULL;
        bool host_read_pending = false;
        auto wait_host_reads = [&]() {
            if (host_read_pending) {
                sync_split();
                host_read_pending = false;
            }
        };
        // with a copy callback or async host inputs, the weights in host memory are copied last, so that the callback can
        //   read the other inputs of the split, and the inputs are waited for before the weights
        const bool host_weights_last = (sched->callback_copy != NULL || async_host_inputs) && !ggml_backend_is_meta(split_backend);
        for (int input_pass_id = 0; input_pass_id < (host_weights_last ? 2 : 1)*split->n_inputs; input_pass_id++) {
            const int input_id = input_pass_id % split->n_inputs;
            if (input_pass_id == split->n_inputs) {
                wait_host_reads();
            }
            if (host_weights_last && ggml_backend_sched_is_host_weight(split->inputs[input_id]) != (input_pass_id >= split->n_inputs)) {
                continue;
            }
            // only the unselected branches of ggml_build_forward_select read it, which no backend computes
            if (!split->inputs_needed[input_id]) {
                continue;
            }
            ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, split->inputs[input_id]);
            struct ggml_tensor * input = split->inputs[input_id];
            struct ggml_tensor * input_cpy = tensor_copy(input, split_backend_id, sched->cur_copy);

            if (async_host_inputs && ggml_nbytes(input) > 0 && !ggml_backend_sched_is_host_weight(input) &&
                    ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                ggml_backend_buffer_t input_buf = input->view_src ? input->view_src->buffer : input->buffer;
                if (input_buf != NULL && ggml_backend_buffer_is_host(input_buf)) {
                    ggml_backend_tensor_set_async(split_backend, input_cpy, input->data, 0, ggml_nbytes(input));
                    host_read_pending = true;
                    split_synced      = false;
                    continue;
                }
            }

            if (input->flags & GGML_TENSOR_FLAG_INPUT) {
                // An empty input has no data to copy, so nothing to wait for. The output ids of a ubatch that outputs no
                //   token are one (every ubatch of a prompt but the last): their wait drained the devices in the middle
                //   of the graph (Qwen3.8-Flash applies them before the last layer's MoE), so the host built the next
                //   ubatch's graph with the GPUs idle instead of while they finished this one.
                //   GGML_SCHED_WAIT_EMPTY_INPUTS=1 waits for them too.
                static const bool wait_empty_inputs = getenv("GGML_SCHED_WAIT_EMPTY_INPUTS") != nullptr;
                if (ggml_nbytes(input) == 0 && !wait_empty_inputs) {
                    continue;
                }
                // inputs from the user must be copied immediately to prevent the user overwriting the data before the copy is done
                // the wait is for the last compute that read this copy slot, so the first input of the split does it for all
                if (!user_inputs_waited) {
                    if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                        ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
                    } else {
                        sync_split();
                    }
                    user_inputs_waited = true;
                }
                copy_input(input, input_cpy);
            } else {
                // the batch waits for the device streams, which a staged weight below makes wait for its copy
                if (input->buffer && ggml_backend_buffer_get_usage(input->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                    flush_inputs();
                }
                // Opt-in with GGML_META_PARTIAL_COPY=1: let the meta backend take the used-experts-only
                // path below instead of staging a whole layer. At decode only 6 of 256 experts are live,
                // so this moves ~1/40 of the bytes. Off by default until the staging path also uses it.
                static const bool meta_partial = getenv("GGML_META_PARTIAL_COPY") != nullptr;
                // Only worth it while few experts are live. Routing tokens top-k of n_expert, a batch of
                // B touches ~n_expert*(1-(1-k/n_expert)^B) of them, so the saving vanishes as B grows
                // while the cost - a drain plus one ids readback per layer - does not. Gate on the batch,
                // which is free to read; the used-expert count would need the readback to find out.
                static const int64_t meta_partial_max_batch = getenv("GGML_META_PARTIAL_COPY_MAX_BATCH")
                    ? atoll(getenv("GGML_META_PARTIAL_COPY_MAX_BATCH")) : 32;
                const bool meta_try_partial = meta_partial && ggml_backend_is_meta(split_backend) &&
                    split->graph.n_nodes > 0 && split->graph.nodes[0]->op == GGML_OP_MUL_MAT_ID &&
                    split->graph.nodes[0]->src[0] == input_cpy &&
                    split->graph.nodes[0]->ne[2] <= meta_partial_max_batch &&
                    ggml_backend_buffer_get_usage(input->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                    ggml_backend_buffer_is_host(input->buffer);

                // GGML_META_PARTIAL_DEBUG=1: say why a host-resident weight did or did not take the
                // used-experts-only path, once per weight.
                static const bool partial_debug = getenv("GGML_META_PARTIAL_DEBUG") != nullptr;
                if (partial_debug &&
                        ggml_backend_buffer_get_usage(input->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                    static std::unordered_map<std::string, bool> seen;
                    if (seen.emplace(input->name, true).second) {
                        ggml_tensor * n0 = split->graph.n_nodes > 0 ? split->graph.nodes[0] : nullptr;
                        fprintf(stderr,
                            "partial %-34s host=%d meta=%d nodes=%d n0=%s n0src0==cpy=%d n0ne2=%lld -> %d\n",
                            input->name, (int) ggml_backend_buffer_is_host(input->buffer),
                            (int) ggml_backend_is_meta(split_backend), split->graph.n_nodes,
                            n0 ? ggml_op_name(n0->op) : "none",
                            (int) (n0 && n0->src[0] == input_cpy),
                            (long long) (n0 ? n0->ne[2] : -1), (int) meta_try_partial);
                        fflush(stderr);
                    }
                }

                // The meta backend stages offloaded weights in its own rotating buffers and orders them with
                // events, so it does not need the drain below. Draining stops the host queueing ahead, which
                // is exactly what lets the staged copy overlap with compute. Other backends still drain: the
                // CUDA peer copy runs on the source stream and is not ordered against the destination's work.
                // a whole-tensor copy below would overrun a pool bound to cap experts by an earlier
                // decode; no-op when this weight has no pool
                if (ggml_backend_is_meta(split_backend)) {
                    ggml_backend_meta_cache_unbind(split_backend, input);
                }
                if (!meta_try_partial && ggml_backend_is_meta(split_backend) && split_backend->iface.cpy_tensor_async &&
                        split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy)) {
                    split_synced = false;
                    continue;
                }
                // wait for the split backend to finish using the input before overwriting it.
                // sched->events are only allocated when n_copies > 1, so at decode this is a sync of
                // every device, once per input. An expert weight the cache pools does not need it -
                // the pool waits on its own release event before it reuses a slot - so defer it to
                // the staging paths below, which are the ones that overwrite the input.
                auto wait_for_split = [&]() {
                    if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                        ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
                    } else {
                        sync_split();
                    }
                };
                // GGML_META_EXPERT_CACHE_SYNC_ALWAYS=1 restores the unconditional sync
                static const bool sync_always = getenv("GGML_META_EXPERT_CACHE_SYNC_ALWAYS") != nullptr;
                const bool cache_may_take = meta_try_partial && expert_cache_on && !sync_always;
                if (!cache_may_take) {
                    wait_for_split();
                }

                // the user may copy a weight in host memory itself, e.g. only the used experts. Not with meta: its
                //   staging slots and expert pools own the device copy
                if (host_weights_last && sched->callback_copy != NULL && ggml_backend_sched_is_host_weight(input) &&
                        sched->callback_copy(split_backend, input, input_cpy, &split->graph, sched->callback_copy_user_data)) {
                    split_synced = false;
                    continue;
                }

                // when offloading MoE weights, we can reduce the amount of data copied by copying only the experts that are used
                // the meta backend joins this path only under GGML_META_PARTIAL_COPY; otherwise it moves a full layer
                ggml_tensor * node = split->graph.nodes[0];
                if (split->graph.n_nodes > 0 && (!ggml_backend_is_meta(split_backend) || meta_try_partial) &&
                    ggml_backend_buffer_get_usage(input->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                    ggml_backend_buffer_is_host(input->buffer) && (
                    (node->src[0] == input_cpy && node->op == GGML_OP_MUL_MAT_ID)
                    //|| (node->src[1] == input_cpy && node->op == GGML_OP_ADD_ID) /* GGML_OP_ADD_ID weights are small and not worth splitting */
                    )) {

                    const int64_t n_expert   = node->op == GGML_OP_MUL_MAT_ID ? input->ne[2] : input->ne[1];
                    const size_t expert_size = node->op == GGML_OP_MUL_MAT_ID ? input->nb[2] : input->nb[1];
                    split_synced = false;

                    flush_inputs(); // the ids below may be one of the inputs copied so far
                    ggml_backend_synchronize(input_backend);

                    // get the ids
                    ggml_tensor * ids_tensor = node->src[2];
                    ggml_backend_t ids_backend = split_backend;

                    if (ggml_nelements(ids_tensor) == 0) {
                        continue;
                    }

                    // if the ids tensor is also an input of the split, it may not have been copied yet to the split backend
                    // in that case, we use the original ids tensor
                    for (int i = input_id + 1; i < split->n_inputs; i++) {
                        if (ids_tensor == tensor_copy(split->inputs[i], split_backend_id, sched->cur_copy)) {
                            ids_tensor = split->inputs[i];
                            ids_backend = ggml_backend_sched_get_tensor_backend(sched, split->inputs[i]);
                            break;
                        }
                    }

                    if (ids_tensor != prev_ids_tensor) {
                        ids.resize(ggml_nbytes(ids_tensor) / sizeof(int32_t));
                        ggml_backend_tensor_get_async(ids_backend, ids_tensor, ids.data(), 0, ggml_nbytes(ids_tensor));
                        // the ids are mirrored, so the read came off one device and only that one
                        // has to be waited on. Safe with the deferred sync above because the ids
                        // write-back below is issued on each device's own compute stream.
                        if (!sync_always && ggml_backend_is_meta(ids_backend)) {
                            ggml_backend_meta_synchronize_get(ids_backend, ids_tensor);
                        } else {
                            ggml_backend_synchronize(ids_backend);
                        }

                        // find the used experts
                        used_ids.clear();
                        used_ids.resize(ggml_bitset_size(n_expert));
                        for (int64_t i1 = 0; i1 < ids_tensor->ne[1]; i1++) {
                            for (int64_t i0 = 0; i0 < ids_tensor->ne[0]; i0++) {
                                int32_t id = ids[i1 * ids_tensor->nb[1]/sizeof(int32_t) + i0 * ids_tensor->nb[0]/sizeof(int32_t)];
                                GGML_ASSERT(id >= 0 && id < n_expert);
                                ggml_bitset_set(used_ids.data(), id);
                            }
                        }

                        ggml_backend_sched_trace_moe_ids(sched, moe_trace_eval, input->name, n_expert, ids_tensor, ids);
                        if (expert_cache_on) {
                            ggml_backend_sched_expert_cache_plan_make(n_expert,
                                ggml_backend_sched_expert_cache_cap(), ids_tensor, ids, expert_cache_plan);
                        }

                        prev_ids_tensor = ids_tensor;
                    }

                    // a weight the device-side cache owns keeps its pools there; this ubatch was too wide
                    // for it, so copy the routed experts through a staging slot and leave the pools alone
                    const bool use_cache = expert_cache_on && expert_cache_plan.valid && meta_try_partial &&
                        !ggml_backend_meta_device_cache_owns(split_backend, input);
                    if (use_cache) {
                        if (!ggml_backend_meta_cache_experts(split_backend, input, input_cpy, input->data,
                                expert_cache_plan.cap, expert_cache_plan.miss_expert.data(),
                                expert_cache_plan.miss_slot.data(), expert_cache_plan.miss_expert.size())) {
                            ggml_backend_meta_cache_release_all(split_backend);
                            expert_cache_on = false;
                            g_expert_cache_on.store(false, std::memory_order_relaxed);
                        } else {
                            // the pool is indexed by slot, so the ids have to name slots, not experts.
                            // ids is a view of one top-k row, so write the remap back a row at a time.
                            // An async write goes on each device's compute stream, so it is ordered
                            // after the kernels that read the old ids and before the ones that read
                            // the new, with no sync. The source is the layer's own remap buffer,
                            // rewritten only when the layer routes again a whole token later.
                            if (!expert_cache_plan.ids_written) {
                                const size_t row = size_t(ids_tensor->ne[0])*sizeof(int32_t);
                                for (int64_t i1 = 0; i1 < ids_tensor->ne[1]; i1++) {
                                    if (!sync_always) {
                                        ggml_backend_tensor_set_async(ids_backend, ids_tensor,
                                            expert_cache_plan.remap + i1*ids_tensor->ne[0],
                                            i1*ids_tensor->nb[1], row);
                                    } else {
                                        ggml_backend_tensor_set(ids_tensor,
                                            expert_cache_plan.remap + i1*ids_tensor->ne[0],
                                            i1*ids_tensor->nb[1], row);
                                    }
                                }
                                expert_cache_plan.ids_written = true;
                            }
                            continue;
                        }
                    }
                    if (cache_may_take) {
                        wait_for_split(); // the cache did not take this input, so it is staged after all
                    }
                    if (meta_try_partial) {
                        // this weight is about to take a copy sized for all of its experts
                        ggml_backend_meta_cache_unbind(split_backend, input);
                    }

                    // group consecutive experts and copy them together
                    std::vector<size_t> range_off;
                    std::vector<size_t> range_len;
                    auto copy_experts = [&](int32_t first_id, int32_t last_id) {
                        const size_t expert_offset = first_id * expert_size;
                        const size_t expert_size_copy =  (last_id - first_id + 1) * expert_size;
                        const size_t padding = std::min<size_t>(expert_size, 512);
                        // meta keeps size a multiple of the chunk stride; its padding is zeroed above instead
                        const size_t padding_end = meta_try_partial ? 0 : (last_id < n_expert - 1 ? padding : 0);

                        ggml_backend_sched_expert_bytes_add(expert_size_copy);

                        if (meta_try_partial) {
                            // defer: these go through a staging slot, which is padded and zeroed the way
                            // MMQ needs. Copying into input_cpy directly reads out of bounds.
                            range_off.push_back(expert_offset);
                            range_len.push_back(expert_size_copy);
                            return;
                        }

                        ggml_backend_tensor_set_async(split_backend,
                            input_cpy,
                            (const uint8_t *)input->data + expert_offset, expert_offset,
                            // copy a bit extra at the to ensure there are no NaNs in the padding of the last expert
                            // this is necessary for MMQ in the CUDA backend
                            expert_size_copy + padding_end);
                    };

                    int id = 0;
                    while (id < n_expert && !ggml_bitset_get(used_ids.data(), id)) {
                        id++;
                    }
                    if (id == n_expert) {
                        // No expert is used at all - the ids tensor is empty, i.e. no tokens were
                        // routed to this layer. The scan below assumed at least one bit was set and
                        // walked off the end of the bitset. Nothing to copy per expert, so fall back
                        // to the plain copy. Go through the zero-range call first when staging: it
                        // restores the destination's own per-device pointers, which are otherwise
                        // still bound to a staging slot and would take the copy below.
                        if (!meta_try_partial || !ggml_backend_meta_stage_weight_ranges(
                                split_backend, input_cpy, input->data, nullptr, nullptr, 0)) {
                            ggml_backend_tensor_copy(input, input_cpy);
                        }
                        continue;
                    }
                    int32_t first_id = id;
                    int32_t last_id = first_id;

                    for (++id; id < n_expert; ++id) {
                        if (!ggml_bitset_get(used_ids.data(), id)) {
                            continue;
                        }

                        if (id == last_id + 1) {
                            last_id = id;
                            continue;
                        }

                        copy_experts(first_id, last_id);

                        first_id = id;
                        last_id = id;
                    }
                    copy_experts(first_id, last_id);

                    if (meta_try_partial &&
                            !ggml_backend_meta_stage_weight_ranges(split_backend, input_cpy, input->data,
                                range_off.data(), range_len.data(), range_off.size())) {
                        // staging is unavailable here: no event support on the device, or the slots would
                        // not allocate. Fall back to the whole-layer copy, which is what this path does
                        // without the gate. A direct partial copy into input_cpy is not safe - MMQ reads
                        // past the end of the unpadded destination.
                        // Slot exhaustion alone no longer reaches here: the meta backend drains and reuses
                        // instead. It must not reach here uncorrected either - input_cpy's per-device
                        // pointers are rebound to a staging slot by every staged copy, so this write only
                        // lands in input_cpy's own buffer because stage_weight_ranges restores them before
                        // returning false.
                        ggml_backend_tensor_copy(input, input_cpy);
                    }
                } else {
                    // try async copy, but if not possible, we can still use a sync copy without synchronizing the dst backend, since we handle the synchronization here with multiple copies and events
                    // TODO: add public function to facilitate this, since applications do not have direct access to the backend interface
                    if (!split_backend->iface.cpy_tensor_async || !split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy)) {
                        ggml_backend_synchronize(input_backend);
                        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                            ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
                        } else {
                            sync_split();
                        }
                        copy_input(input, input_cpy);
                    } else {
                        split_synced = false;
                    }
                }
            }
        }
        wait_host_reads();
        flush_inputs();

        if (sched->wait_event != NULL && sched->wait_backend == split_backend) {
            ggml_backend_event_wait(split_backend, sched->wait_event);
            sched->wait_event = NULL;
        }

        if (!sched->callback_eval) {
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
        } else {
            // similar to ggml_backend_compare_graph_backend
            for (int j0 = 0; j0 < split->graph.n_nodes; j0++) {
                struct ggml_tensor * t = split->graph.nodes[j0];

                // check if the user needs data from this node
                bool need = sched->callback_eval(t, true, sched->callback_eval_user_data);

                int j1 = j0;

                // determine the range [j0, j1] of nodes that can be computed together
                while (!need && j1 < split->graph.n_nodes - 1) {
                    t = split->graph.nodes[++j1];
                    need = sched->callback_eval(t, true, sched->callback_eval_user_data);
                }

                struct ggml_cgraph gv = ggml_graph_view(&split->graph, j0, j1 + 1);

                enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &gv);
                if (ec != GGML_STATUS_SUCCESS) {
                    return ec;
                }

                // TODO: pass backend to the callback, then the user can decide if they want to synchronize
                ggml_backend_synchronize(split_backend);

                if (need && !sched->callback_eval(t, false, sched->callback_eval_user_data)) {
                    break;
                }

                j0 = j1;
            }
        }

        // record the event of this split
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
        }

        prev_backend_id = split_backend_id;
    }

    return GGML_STATUS_SUCCESS;
}

// the tensors already in the hash table keep their backend assignment (e.g. ggml_backend_sched_set_tensor_backend) and the backend ids of the previous graph are kept
// the tensor copies are not kept, the ones created by the split live in the context buffer freed below
static void ggml_backend_sched_set_graph_size(ggml_backend_sched_t sched, size_t graph_size) {
    struct ggml_hash_set hash_set = ggml_hash_set_new(graph_size);

    const size_t n_copies = sched->n_backends * sched->n_copies;

    int                 * backend_ids = (int *) malloc(hash_set.size * sizeof(int));
    struct ggml_tensor ** copies      = (ggml_tensor **) malloc(hash_set.size * n_copies * sizeof(struct ggml_tensor *));
    GGML_ASSERT(backend_ids != NULL && copies != NULL);

    memset(backend_ids, -1, hash_set.size * sizeof(int));
    memset(copies,       0, hash_set.size * n_copies * sizeof(struct ggml_tensor *));

    for (size_t i = 0; i < sched->hash_set.size; i++) {
        if (!ggml_bitset_get(sched->hash_set.used, i)) {
            continue;
        }
        const size_t j = ggml_hash_insert(&hash_set, sched->hash_set.keys[i]);
        backend_ids[j] = sched->hv_tensor_backend_ids[i];
    }

    ggml_hash_set_free(&sched->hash_set);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_copies);

    sched->hash_set              = hash_set;
    sched->hv_tensor_backend_ids = backend_ids;
    sched->hv_tensor_copies      = copies;

    const size_t ggml_sched_max_splits = graph_size; // at most there is one split for each node in the graph
    const size_t nodes_size = graph_size + ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2;
    int ** ids[] = { &sched->node_backend_ids, &sched->leaf_backend_ids, &sched->prev_node_backend_ids, &sched->prev_leaf_backend_ids };
    for (int ** p : ids) {
        *p = (int *) realloc(*p, nodes_size * sizeof(int));
        GGML_ASSERT(*p != NULL);
        memset(*p + sched->nodes_capacity, 0, (nodes_size - sched->nodes_capacity) * sizeof(int));
    }
    sched->nodes_capacity = nodes_size;

    free(sched->context_buffer);
    sched->context_buffer_size = ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2*sizeof(struct ggml_tensor) + ggml_graph_overhead_custom(graph_size, false);
    sched->context_buffer = (char *) malloc(sched->context_buffer_size);
    GGML_ASSERT(sched->context_buffer != NULL);
}

static void ggml_backend_sched_fit_graph(ggml_backend_sched_t sched, const struct ggml_cgraph * graph) {
    const size_t n = graph->n_nodes + graph->n_leafs;
    if (sched->hash_set.size >= n) {
        return;
    }
    // the previous graph may still use the split inputs in the context buffer
    // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
    // twice the size keeps the hash table at most half full, as the hash table of a graph
    ggml_backend_sched_set_graph_size(sched, 2*n);
}

ggml_backend_sched_t ggml_backend_sched_new(
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(n_backends > 0);
    GGML_ASSERT(n_backends <= GGML_SCHED_MAX_BACKENDS);
    GGML_ASSERT(ggml_backend_dev_type(ggml_backend_get_device(backends[n_backends - 1])) == GGML_BACKEND_DEVICE_TYPE_CPU);

    struct ggml_backend_sched * sched = (ggml_backend_sched *) calloc(1, sizeof(struct ggml_backend_sched));

    const char * GGML_SCHED_DEBUG = getenv("GGML_SCHED_DEBUG");
    sched->debug = GGML_SCHED_DEBUG ? atoi(GGML_SCHED_DEBUG) : 0;

    sched->debug_realloc = 0;
#ifdef GGML_SCHED_NO_REALLOC
    sched->debug_realloc = 1;
#endif
    const char * GGML_SCHED_DEBUG_REALLOC = getenv("GGML_SCHED_DEBUG_REALLOC");
    sched->debug_realloc = GGML_SCHED_DEBUG_REALLOC ? atoi(GGML_SCHED_DEBUG_REALLOC) : sched->debug_realloc;

    sched->n_backends = n_backends;
    sched->n_copies = parallel ? GGML_SCHED_MAX_COPIES : 1;
    sched->reshape_bytes = new std::unordered_map<const struct ggml_tensor *, size_t>();

    ggml_backend_sched_set_graph_size(sched, graph_size);

    sched->graph_size      = 0;
    sched->prev_graph_size = 0;

    const int initial_splits_capacity = 16;
    sched->splits = (ggml_backend_sched_split *) calloc(initial_splits_capacity, sizeof(sched->splits[0]));
    sched->splits_capacity = initial_splits_capacity;

    sched->graph_inputs_capacity = GGML_SCHED_MAX_SPLIT_INPUTS;
    sched->graph_inputs = (struct ggml_tensor **) calloc(sched->graph_inputs_capacity, sizeof(struct ggml_tensor *));

    for (int b = 0; b < n_backends; b++) {
        sched->backends[b] = backends[b];
        sched->bufts[b] = bufts ? bufts[b] : ggml_backend_get_default_buffer_type(backends[b]);
        GGML_ASSERT(ggml_backend_supports_buft(backends[b], sched->bufts[b]));

        struct ggml_backend_dev_props props;
        ggml_backend_dev_get_props(ggml_backend_get_device(backends[b]), &props);
        sched->fast_async_host_input[b] = props.caps.fast_async_host_input && backends[b]->iface.set_tensor_async != NULL && !ggml_backend_is_meta(backends[b]);

        if (sched->n_copies > 1) {
            for (int c = 0; c < sched->n_copies; c++) {
                sched->events[b][c] = ggml_backend_event_new(backends[b]->device);
            }
        }
    }

    sched->galloc = ggml_gallocr_new_n(sched->bufts, n_backends);
    sched->op_offload = op_offload;

    ggml_backend_sched_reset(sched);

    return sched;
}

void ggml_backend_sched_free(ggml_backend_sched_t sched) {
    if (sched == NULL) {
        return;
    }
    for (int b = 0; b < sched->n_backends; b++) {
        for (int c = 0; c < sched->n_copies; c++) {
            ggml_backend_event_free(sched->events[b][c]);
        }
    }
    ggml_gallocr_free(sched->galloc);
    ggml_free(sched->ctx);
    ggml_hash_set_free(&sched->hash_set);
    for (int i = 0; i < sched->splits_capacity; i++) {
        free(sched->splits[i].inputs);
        free(sched->splits[i].inputs_needed);
    }
    free(sched->splits);
    free(sched->graph_inputs);
    free(sched->prev_node_sig);
    free(sched->prev_split_uids);
    free(sched->prev_split_sig);
    delete sched->reshape_bytes;
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_copies);
    free(sched->node_backend_ids);
    free(sched->leaf_backend_ids);
    free(sched->prev_node_backend_ids);
    free(sched->prev_leaf_backend_ids);
    free(sched->context_buffer);
    free(sched->graph.nodes);
    free(sched->graph.leafs);
    free(sched);
}

void ggml_backend_sched_reset(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    // reset state for the next run
    if (!sched->is_reset) {
        ggml_hash_set_reset(&sched->hash_set);
        memset(sched->hv_tensor_backend_ids, -1, sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
        memset(sched->hv_tensor_copies,       0, sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
        sched->is_reset = true;
    }
    sched->is_alloc = false;
    sched->reshape_bytes->clear();
}

// An allocation can find new tensors at the addresses of old ones: the meta backend checks the splits it cached for them
//   against what they were derived from, once per allocation.
struct ggml_backend_sched_split_cache_scope {
    ggml_backend_sched_split_cache_scope()  { ggml_backend_meta_split_cache_begin(); }
    ~ggml_backend_sched_split_cache_scope() { ggml_backend_meta_split_cache_end(); }
};

void ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes) {
    GGML_ASSERT(sched);
    GGML_ASSERT(sizes);
    ggml_backend_sched_fit_graph(sched, measure_graph);
    ggml_backend_sched_split_cache_scope split_cache_scope;

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    ggml_gallocr_reserve_n_size(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes);

    ggml_backend_sched_reset(sched);
}

bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph) {
    GGML_ASSERT(sched);
    ggml_backend_sched_fit_graph(sched, measure_graph);
    ggml_backend_sched_split_cache_scope split_cache_scope;

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
        return false;
    }

    ggml_backend_sched_reset(sched);
    sched->reserved = true;

    return true;
}

ggml_backend_sched_t ggml_backend_sched_new_child(
        ggml_backend_sched_t parent,
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(parent && n_backends == parent->n_backends);

    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, n_backends, graph_size, parallel, op_offload);

    for (int i = 0; i < n_backends; i++) {
        GGML_ASSERT(ggml_backend_get_device(sched->backends[i]) == ggml_backend_get_device(parent->backends[i]));
        GGML_ASSERT(sched->bufts[i] == parent->bufts[i]);
    }

    ggml_gallocr_free(sched->galloc);
    sched->galloc = ggml_gallocr_new_child(parent->galloc);

    return sched;
}

bool ggml_backend_sched_can_reuse(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->is_alloc && ggml_gallocr_can_reuse(sched->galloc);
}

bool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    ggml_backend_sched_fit_graph(sched, graph);
    GGML_ASSERT(!sched->is_alloc);
    ggml_backend_sched_split_cache_scope split_cache_scope;

    sched->cur_copy = sched->next_copy;
    sched->next_copy = (sched->next_copy + 1) % sched->n_copies;
    sched->reshape_bytes->clear();

    // another user of the shared compute buffers reallocated or reset them: the tensors move, which the node
    //   signatures of the uid reuse do not see
    if (ggml_gallocr_buf_pool_shared(sched->galloc) && !ggml_gallocr_can_reuse(sched->galloc)) {
        ggml_backend_sched_renew_uids(sched);
    }

    ggml_backend_sched_split_graph(sched, graph);

    if (!ggml_backend_sched_alloc_splits(sched)) {
        return false;
    }

    sched->is_alloc = true;

    return true;
}

void ggml_backend_sched_renew_uids(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    sched->prev_n_node_sig   = 0;
    sched->prev_n_split_uids = 0;
}

int ggml_backend_sched_reshape(ggml_backend_sched_t sched, int n, struct ggml_tensor ** tensors, const int * dims, const int64_t * sizes) {
    GGML_ASSERT(sched);
    if (!sched->is_alloc) {
        return 0;
    }

    struct layout {
        int64_t ne[GGML_MAX_DIMS];
        size_t  nb[GGML_MAX_DIMS];
        size_t  offs; // view_offs, 0 for a tensor that is not a view
    };
    std::unordered_map<const ggml_tensor *, layout> fresh;
    std::vector<ggml_tensor *> changed; // roots and their copies first, then the nodes in graph order
    std::vector<ggml_tensor *> readers;

    auto layout_of = [](const ggml_tensor * t) {
        layout l;
        for (int k = 0; k < GGML_MAX_DIMS; k++) {
            l.ne[k] = t->ne[k];
            l.nb[k] = t->nb[k];
        }
        l.offs = t->view_offs;
        return l;
    };
    auto contiguous = [](ggml_type type, const int64_t * ne, size_t offs) {
        layout l;
        for (int k = 0; k < GGML_MAX_DIMS; k++) {
            l.ne[k] = ne[k];
        }
        l.nb[0] = ggml_type_size(type);
        l.nb[1] = l.nb[0]*(l.ne[0]/ggml_blck_size(type));
        for (int k = 2; k < GGML_MAX_DIMS; k++) {
            l.nb[k] = l.nb[k - 1]*l.ne[k - 1];
        }
        l.offs = offs;
        return l;
    };
    // the stride of dim k when it follows dim k - 1 without a gap
    auto next_nb = [](ggml_type type, const int64_t * ne, const size_t * nb, int k) {
        return k == 1 ? nb[0]*(ne[0]/ggml_blck_size(type)) : nb[k - 1]*ne[k - 1];
    };
    // the layout a tensor has after this call
    auto cur = [&](const ggml_tensor * t) {
        const auto it = fresh.find(t);
        return it != fresh.end() ? it->second : layout_of(t);
    };
    auto is_fresh = [&](const ggml_tensor * t) {
        return t != nullptr && fresh.count(t) != 0;
    };
    auto add = [&](ggml_tensor * t, const layout & l) {
        if (fresh.emplace(t, l).second) {
            changed.push_back(t);
        }
    };
    // ggml_nbytes for a layout
    auto nbytes_of = [](ggml_type type, const layout & l) {
        for (int k = 0; k < GGML_MAX_DIMS; k++) {
            if (l.ne[k] <= 0) {
                return (size_t) 0;
            }
        }
        const int64_t blck = ggml_blck_size(type);
        size_t nbytes = blck == 1 ? ggml_type_size(type) : l.ne[0]*l.nb[0]/blck;
        for (int k = blck == 1 ? 0 : 1; k < GGML_MAX_DIMS; k++) {
            nbytes += (l.ne[k] - 1)*l.nb[k];
        }
        return nbytes;
    };

    bool any = false;
    for (int i = 0; i < n; i++) {
        ggml_tensor * t = tensors[i];
        GGML_ASSERT(dims[i] >= 0 && dims[i] < GGML_MAX_DIMS && sizes[i] > 0);
        if (!ggml_hash_contains(&sched->hash_set, t)) {
            return 0;
        }
        layout l = layout_of(t);
        any = any || l.ne[dims[i]] != sizes[i];
        l.ne[dims[i]] = sizes[i];
        if (t->view_src == nullptr) {
            if (!ggml_is_contiguous(t)) {
                return 0;
            }
            l = contiguous(t->type, l.ne, 0);
        }
        add(t, l);
        const size_t id = ggml_hash_find(&sched->hash_set, t);
        for (int b = 0; b < sched->n_backends; b++) {
            for (int c = 0; c < sched->n_copies; c++) {
                ggml_tensor * cpy = tensor_id_copy(id, b, c);
                if (cpy != nullptr && cpy != t) {
                    add(cpy, l);
                }
            }
        }
    }
    if (!any) {
        return 1;
    }

    auto same_ne = [](const int64_t * a, const int64_t * b) {
        for (int k = 0; k < GGML_MAX_DIMS; k++) {
            if (a[k] != b[k]) {
                return false;
            }
        }
        return true;
    };
    // an op whose output has the shape of src[0] and reads no other changed tensor than src[1] (broadcast into it)
    auto follow_src0 = [&](const ggml_tensor * node, bool binary, layout & l) {
        const ggml_tensor * a = node->src[0];
        if (!is_fresh(a) || !same_ne(node->ne, a->ne)) {
            return false;
        }
        for (int s = binary ? 2 : 1; s < GGML_MAX_SRC; s++) {
            if (is_fresh(node->src[s]) && node->src[s] != node) {
                return false;
            }
        }
        const layout la = cur(a);
        if (binary) {
            const layout lb = cur(node->src[1]);
            for (int k = 0; k < GGML_MAX_DIMS; k++) {
                if (lb.ne[k] <= 0 || la.ne[k] % lb.ne[k] != 0) {
                    return false;
                }
            }
        }
        if (node->view_src == nullptr) {
            l = contiguous(node->type, la.ne, 0);
            return true;
        }
        // in place: a view of src[0] with its layout
        const layout old = layout_of(a);
        if (node->view_src != (a->view_src ? a->view_src : a) || node->view_offs != old.offs) {
            return false;
        }
        for (int k = 0; k < GGML_MAX_DIMS; k++) {
            if (node->nb[k] != old.nb[k]) {
                return false;
            }
        }
        l = la;
        return true;
    };
    // a reshape keeps the order of the elements: the dims of src[0] and of the result group into runs of the same size,
    //   and a run of the result follows the one of src[0] when it is one dim or when the run of src[0] did not change
    auto follow_reshape = [&](const ggml_tensor * node, layout & l) {
        const ggml_tensor * a = node->src[0];
        const layout la_old = layout_of(a);
        const layout la     = cur(a);
        const layout la_c   = contiguous(a->type, la.ne, 0);
        for (int k = 0; k < GGML_MAX_DIMS; k++) {
            if (la.ne[k] > 1 && la.nb[k] != la_c.nb[k]) {
                return false;
            }
        }
        int din[GGML_MAX_DIMS], dout[GGML_MAX_DIMS];
        int nin = 0, nout = 0;
        for (int k = 0; k < GGML_MAX_DIMS; k++) {
            if (la_old.ne[k] > 1) {
                din[nin++] = k;
            } else if (la.ne[k] != la_old.ne[k]) {
                return false;
            }
            if (node->ne[k] > 1) {
                dout[nout++] = k;
            }
        }
        int64_t ne[GGML_MAX_DIMS];
        for (int k = 0; k < GGML_MAX_DIMS; k++) {
            ne[k] = node->ne[k];
        }
        int i = 0, o = 0;
        while (i < nin || o < nout) {
            int64_t pi = 1, po = 1, pi_new = 1;
            int i0 = i, o0 = o;
            do {
                if (pi <= po && i < nin) {
                    pi     *= la_old.ne[din[i]];
                    pi_new *= la.ne[din[i]];
                    i++;
                } else if (o < nout) {
                    po *= node->ne[dout[o]];
                    o++;
                } else {
                    return false;
                }
            } while (pi != po);
            if (pi_new != pi) {
                if (o - o0 != 1) {
                    return false;
                }
                ne[dout[o0]] = pi_new;
            }
            GGML_UNUSED(i0);
        }
        l = contiguous(node->type, ne, a->view_src ? la.offs : 0);
        return true;
    };
    // a view takes the dims and the offset it has in src[0] to the new layout of src[0]: a dim of the view is a dim of
    //   src[0] with the same stride, whole or in part, or a run of contiguous dims; the offset counts elements per dim
    auto follow_view = [&](const ggml_tensor * node, layout & l) {
        const ggml_tensor * a = node->src[0];
        const layout la_old = layout_of(a);
        const layout la     = cur(a);
        size_t rel = 0;
        memcpy(&rel, node->op_params, sizeof(rel));

        // the offset in elements along the dims of src[0], largest stride first
        int order[GGML_MAX_DIMS];
        int n_order = 0;
        for (int k = 0; k < GGML_MAX_DIMS; k++) {
            if (la_old.ne[k] > 1) {
                order[n_order++] = k;
            }
        }
        std::sort(order, order + n_order, [&](int x, int y) { return la_old.nb[x] > la_old.nb[y]; });
        size_t rem = rel, rel_new = 0;
        for (int q = 0; q < n_order; q++) {
            const int    k = order[q];
            const size_t c = rem/la_old.nb[k];
            if ((int64_t) c >= la_old.ne[k] || (int64_t) c >= la.ne[k]) {
                return false;
            }
            rem     -= c*la_old.nb[k];
            rel_new += c*la.nb[k];
        }
        if (rem != 0) {
            return false;
        }

        bool used[GGML_MAX_DIMS] = {};
        for (int k = 0; k < GGML_MAX_DIMS; k++) {
            if (node->ne[k] == 1) {
                // its stride is not read: keep it as the same stride of src[0], or as following the dim before it
                l.ne[k] = 1;
                l.nb[k] = node->nb[k];
                if (k > 0 && node->nb[k] == next_nb(node->type, node->ne, node->nb, k)) {
                    l.nb[k] = next_nb(node->type, l.ne, l.nb, k);
                    continue;
                }
                for (int m = 0; m < GGML_MAX_DIMS; m++) {
                    if (la_old.nb[m] == node->nb[k]) {
                        l.nb[k] = la.nb[m];
                        break;
                    }
                }
                continue;
            }
            int j = -1;
            for (int m = 0; m < GGML_MAX_DIMS && j < 0; m++) {
                if (!used[m] && la_old.ne[m] > 1 && la_old.nb[m] == node->nb[k]) {
                    j = m;
                }
            }
            if (j < 0) {
                return false;
            }
            used[j] = true;
            l.nb[k] = la.nb[j];
            if (node->ne[k] == la_old.ne[j]) {
                l.ne[k] = la.ne[j];
            } else if (node->ne[k] < la_old.ne[j]) {
                if (la.ne[j] != la_old.ne[j]) {
                    return false;
                }
                l.ne[k] = node->ne[k];
            } else {
                int64_t prod = la_old.ne[j], prod_new = la.ne[j];
                int last = j;
                while (prod < node->ne[k]) {
                    int m2 = -1;
                    const size_t nb_old = last == 0 ? la_old.nb[0]*(la_old.ne[0]/ggml_blck_size(a->type)) : la_old.nb[last]*la_old.ne[last];
                    const size_t nb_new = last == 0 ? la.nb[0]*(la.ne[0]/ggml_blck_size(a->type))         : la.nb[last]*la.ne[last];
                    for (int m = 0; m < GGML_MAX_DIMS && m2 < 0; m++) {
                        if (!used[m] && la_old.ne[m] > 1 && la_old.nb[m] == nb_old) {
                            m2 = m;
                        }
                    }
                    if (m2 < 0 || la.nb[m2] != nb_new) {
                        return false;
                    }
                    used[m2] = true;
                    prod     *= la_old.ne[m2];
                    prod_new *= la.ne[m2];
                    last = m2;
                }
                if (prod != node->ne[k]) {
                    return false;
                }
                l.ne[k] = prod_new;
            }
        }
        l.offs = (a->view_src ? la.offs : 0) + rel_new;
        return true;
    };

    // the nodes that follow the new shapes, and the ones that read them
    struct ggml_cgraph * graph = &sched->graph;
    for (int i = 0; i < graph->n_nodes; i++) {
        ggml_tensor * node = graph->nodes[i];
        if (node->op == GGML_OP_NONE || fresh.count(node)) {
            continue;
        }
        bool reads = false;
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            reads = reads || (node->src[s] != nullptr && fresh.count(node->src[s]));
        }
        if (!reads) {
            continue;
        }
        auto stop = [&]() {
            GGML_LOG_DEBUG("%s: %s (%s) cannot follow the new shapes\n", __func__, node->name, ggml_op_desc(node));
            return 0;
        };
        layout l;
        switch (node->op) {
            case GGML_OP_UNARY:
            case GGML_OP_SCALE:
            case GGML_OP_CLAMP:
            case GGML_OP_FILL:
            case GGML_OP_CONT:
            case GGML_OP_DUP: {
                if (!follow_src0(node, false, l)) {
                    return stop();
                }
                add(node, l);
            } break;
            case GGML_OP_CPY: {
                // a cast writes a new tensor (src[1] is the result itself), a copy into another tensor would have to move it
                if (node->src[1] != node || !follow_src0(node, false, l)) {
                    return stop();
                }
                add(node, l);
            } break;
            case GGML_OP_ADD:
            case GGML_OP_SUB:
            case GGML_OP_MUL:
            case GGML_OP_DIV: {
                if (!follow_src0(node, true, l)) {
                    return stop();
                }
                add(node, l);
            } break;
            case GGML_OP_MUL_MAT: {
                const layout la = cur(node->src[0]);
                const layout lb = cur(node->src[1]);
                if (node->view_src != nullptr || la.ne[0] != lb.ne[0] || lb.ne[2] % la.ne[2] != 0 || lb.ne[3] % la.ne[3] != 0) {
                    return stop();
                }
                const int64_t ne[GGML_MAX_DIMS] = { la.ne[1], lb.ne[1], lb.ne[2], lb.ne[3] };
                add(node, contiguous(node->type, ne, 0));
            } break;
            case GGML_OP_REPEAT: {
                const ggml_tensor * a = node->src[0];
                if (!is_fresh(a) || node->view_src != nullptr) {
                    return stop();
                }
                const layout la = cur(a);
                int64_t ne[GGML_MAX_DIMS];
                for (int k = 0; k < GGML_MAX_DIMS; k++) {
                    if (node->ne[k] % a->ne[k] != 0) {
                        return stop();
                    }
                    ne[k] = node->ne[k]/a->ne[k]*la.ne[k];
                }
                add(node, contiguous(node->type, ne, 0));
            } break;
            case GGML_OP_RESHAPE: {
                if (!follow_reshape(node, l)) {
                    return stop();
                }
                add(node, l);
            } break;
            case GGML_OP_VIEW: {
                if (!follow_view(node, l)) {
                    return stop();
                }
                add(node, l);
            } break;
            case GGML_OP_KQ_MASK: {
                // the block bias of ggml_kq_block_bias: one column per index of src[0]
                const ggml_tensor * a = node->src[0];
                if (!is_fresh(a) || is_fresh(node->src[1]) || node->view_src != nullptr) {
                    return stop();
                }
                const layout la = cur(a);
                if (la.ne[1] != 1 || la.ne[2] != 1 || la.ne[3] != a->ne[3]) {
                    return stop();
                }
                const int64_t ne[GGML_MAX_DIMS] = { la.ne[0], node->ne[1], node->ne[2], node->ne[3] };
                add(node, contiguous(node->type, ne, 0));
            } break;
            case GGML_OP_SET_ROWS: {
                // the result is a view of the destination
                const ggml_tensor * dst = node->src[2];
                if (!is_fresh(dst) || is_fresh(node->src[0]) || is_fresh(node->src[1])) {
                    return stop();
                }
                const layout ld = cur(dst);
                if (ld.ne[0] != node->src[0]->ne[0] || ld.ne[2] != node->src[0]->ne[2] || ld.ne[3] != node->src[0]->ne[3]) {
                    return stop();
                }
                l = ld;
                l.offs = dst->view_src ? ld.offs : 0;
                add(node, l);
            } break;
            case GGML_OP_GET_ROWS:
            case GGML_OP_GET_ROWS_MEAN: {
                const ggml_tensor * a = node->src[0];
                const ggml_tensor * b = node->src[1];
                const layout la = cur(a);
                const layout lb = cur(b);
                if (la.ne[2] != lb.ne[1] || la.ne[3] != lb.ne[2]) {
                    return stop();
                }
                if (!is_fresh(b)) {
                    // more or fewer rows to pick from: the result keeps its shape
                    if (la.ne[0] != a->ne[0]) {
                        return stop();
                    }
                    readers.push_back(node);
                    break;
                }
                const int64_t n_group = node->op == GGML_OP_GET_ROWS_MEAN ? ggml_get_op_params_i32(node, 0) : 1;
                if (n_group <= 0 || lb.ne[0] % n_group != 0) {
                    return stop();
                }
                const int64_t ne[GGML_MAX_DIMS] = { la.ne[0], lb.ne[0]/n_group, lb.ne[1], lb.ne[2] };
                add(node, contiguous(node->type, ne, 0));
            } break;
            case GGML_OP_TOP_K: {
                const ggml_tensor * a = node->src[0];
                const layout la = cur(a);
                if (la.ne[0] < node->ne[0] || la.ne[1] != a->ne[1] || la.ne[2] != a->ne[2] || la.ne[3] != a->ne[3]) {
                    return stop();
                }
                readers.push_back(node);
            } break;
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE: {
                if (node->src[0] == nullptr || !fresh.count(node->src[0])) {
                    return stop();
                }
                const layout & ls = fresh.at(node->src[0]);
                l = ls;
                if (node->op == GGML_OP_PERMUTE) {
                    const int32_t * axes = (const int32_t *) node->op_params;
                    for (int k = 0; k < GGML_MAX_DIMS; k++) {
                        l.ne[axes[k]] = ls.ne[k];
                        l.nb[axes[k]] = ls.nb[k];
                    }
                } else {
                    std::swap(l.ne[0], l.ne[1]);
                    std::swap(l.nb[0], l.nb[1]);
                }
                add(node, l);
            } break;
            case GGML_OP_FLASH_ATTN_EXT: {
                // the output takes its shape from q and the row length of v, not from the kv length
                if (fresh.count(node->src[0])) {
                    return stop();
                }
                auto ne_of = [&](const ggml_tensor * t, int k) {
                    const auto it = fresh.find(t);
                    return it != fresh.end() ? it->second.ne[k] : t->ne[k];
                };
                const ggml_tensor * k = node->src[1];
                const ggml_tensor * v = node->src[2];
                const ggml_tensor * m = node->src[3];
                if (v != nullptr && ne_of(v, 1) != ne_of(k, 1)) {
                    return stop();
                }
                if (m != nullptr && ne_of(m, 0) < ne_of(k, 1)) {
                    return stop();
                }
                readers.push_back(node);
            } break;
            case GGML_OP_PAGE_STATS: {
                // refreshes the pages it is given from the k view in place: its output (the statistics cache) keeps its
                //   shape, the pages lie inside the n_kv of the ubatch
                if (node->src[0] == nullptr || !fresh.count(node->src[0]) || fresh.count(node->src[1])) {
                    return stop();
                }
                readers.push_back(node);
            } break;
            default:
                return stop();
        }
        if (is_fresh(node)) {
            // the scheduler's copies of it for other backends have its layout (ggml_dup_tensor_layout)
            layout lc = fresh.at(node);
            lc.offs = 0;
            const size_t id = ggml_hash_find(&sched->hash_set, node);
            for (int b = 0; b < sched->n_backends; b++) {
                for (int c = 0; c < sched->n_copies; c++) {
                    ggml_tensor * cpy = tensor_id_copy(id, b, c);
                    if (cpy != nullptr && cpy != node) {
                        add(cpy, lc);
                    }
                }
            }
        }
    }

    // a view must stay inside its source as it is after this call, any other tensor inside the bytes it was allocated with
    for (ggml_tensor * t : changed) {
        const layout & l = fresh.at(t);
        const size_t nbytes = nbytes_of(t->type, l);
        if (t->view_src != nullptr) {
            const size_t src_bytes = is_fresh(t->view_src) ? nbytes_of(t->view_src->type, fresh.at(t->view_src)) : ggml_nbytes(t->view_src);
            if (l.offs + nbytes > src_bytes) {
                return 0;
            }
        } else {
            const auto it = sched->reshape_bytes->find(t);
            if (nbytes > (it != sched->reshape_bytes->end() ? it->second : ggml_nbytes(t))) {
                return 0;
            }
        }
    }

    for (ggml_tensor * t : changed) {
        if (t->view_src == nullptr) {
            sched->reshape_bytes->emplace(t, ggml_nbytes(t)); // the first time since the allocation: its size then
        }
        const layout & l = fresh.at(t);
        for (int k = 0; k < GGML_MAX_DIMS; k++) {
            t->ne[k] = l.ne[k];
            t->nb[k] = l.nb[k];
        }
        if (t->view_src != nullptr && t->view_offs != l.offs) {
            // a view whose offset counts elements of a dim that changed: moved with it (the srcs come first in changed)
            if (t->op == GGML_OP_VIEW) {
                const ggml_tensor * a = t->src[0];
                const size_t rel = l.offs - (a->view_src ? a->view_offs : 0);
                memcpy(t->op_params, &rel, sizeof(rel));
            }
            t->view_offs = l.offs;
            if (t->view_src->data != nullptr) {
                t->data = (char *) t->view_src->data + t->view_offs;
            }
        }
    }
    for (ggml_tensor * t : changed) {
        if (t->buffer != nullptr && ggml_backend_buffer_is_meta(t->buffer) && !ggml_backend_meta_buffer_reshape_tensor(t)) {
            return -1;
        }
    }
    for (ggml_tensor * t : readers) {
        if (t->buffer != nullptr && ggml_backend_buffer_is_meta(t->buffer) && !ggml_backend_meta_buffer_reshape_tensor(t)) {
            return -1;
        }
    }

    // a backend that caches what it derives from a split by its uid must look at the split again; the meta backend
    //   keeps its per-device graphs, the tensors in them were rewritten in place, and retires their uids itself
    for (int s = 0; s < sched->n_splits; s++) {
        struct ggml_backend_sched_split * split = &sched->splits[s];
        if (ggml_backend_is_meta(sched->backends[split->backend_id])) {
            continue;
        }
        bool touched = false;
        for (int i = 0; !touched && i < split->graph.n_nodes; i++) {
            const ggml_tensor * node = split->graph.nodes[i];
            touched = fresh.count(node) || std::find(readers.begin(), readers.end(), node) != readers.end();
        }
        for (int i = 0; !touched && i < split->n_inputs; i++) {
            touched = fresh.count(split->inputs[i]) != 0;
        }
        if (touched) {
            split->graph.uid = ggml_graph_next_uid();
        }
    }
    return 1;
}

enum ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    enum ggml_status err = ggml_backend_sched_graph_compute_async(sched, graph);
    ggml_backend_sched_synchronize(sched);
    return err;
}

enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    if (!sched->is_reset && !sched->is_alloc) {
        ggml_backend_sched_reset(sched);
    }

    if (!sched->is_alloc) {
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    const enum ggml_status status = ggml_backend_sched_compute_splits(sched);

    // no split on that backend: what is queued there next still comes after the event
    if (sched->wait_event != NULL) {
        ggml_backend_event_wait(sched->wait_backend, sched->wait_event);
        sched->wait_event = NULL;
    }

    return status;
}

void ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
    if (!sched->is_alloc) {
        // if the graph is not already allocated, always use copy 0 after a synchronization
        // this ensures that during generation the same copy is used every time,
        // which avoids changes in the graph that could cause CUDA or other graphs to be disabled
        sched->next_copy = 0;
    }
}

void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_eval = callback;
    sched->callback_eval_user_data = user_data;
}

void ggml_backend_sched_set_copy_callback(ggml_backend_sched_t sched, ggml_backend_sched_copy_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_copy = callback;
    sched->callback_copy_user_data = user_data;
}

void ggml_backend_sched_set_realloc_callback(ggml_backend_sched_t sched, ggml_backend_sched_realloc_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_realloc = callback;
    sched->callback_realloc_user_data = user_data;
}

void ggml_backend_sched_set_wait_event(ggml_backend_sched_t sched, ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(sched);
    sched->wait_backend = backend;
    sched->wait_event   = event;
}

int ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_splits;
}

int ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_copies;
}

int ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_backends;
}

ggml_backend_t ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i) {
    GGML_ASSERT(sched);
    GGML_ASSERT(i >= 0 && i < sched->n_backends);
    return sched->backends[i];
}

ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return sched->bufts[backend_index];
}

size_t ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return ggml_gallocr_get_buffer_size(sched->galloc, backend_index);
}

void ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    tensor_backend_id(node) = backend_index;
    SET_CAUSE(node, "usr");
    sched->is_reset = false;
}

ggml_backend_t ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node) {
    GGML_ASSERT(sched);
    int backend_index = tensor_backend_id(node);
    if (backend_index == -1) {
        return NULL;
    }
    return sched->backends[backend_index];
}

// utils

bool ggml_op_alloc_size_may_expand(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_CUMSUM:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_ARGMAX:
        case GGML_OP_CONV_2D:
        // CUDA pads the rows of a quantized dst, so a quantized concat expands too
        case GGML_OP_CONCAT:
            return true;
        default:
            return false;
    }
}

enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->view_src != NULL);
    GGML_ASSERT(tensor->view_src->buffer != NULL);
    GGML_ASSERT(tensor->view_src->data != NULL);

    tensor->buffer = tensor->view_src->buffer;
    tensor->data = (char *)tensor->view_src->data + tensor->view_offs;
    return ggml_backend_buffer_init_tensor(tensor->buffer, tensor);
}

enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->data == NULL);
    GGML_ASSERT(tensor->view_src == NULL);
    GGML_ASSERT(addr >= ggml_backend_buffer_get_base(buffer));
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer) ||
        (char *) addr + ggml_backend_buffer_get_alloc_size(buffer, tensor) <=
        (char *) ggml_backend_buffer_get_base(buffer) + ggml_backend_buffer_get_size(buffer));

    tensor->buffer = buffer;
    tensor->data = addr;
    return ggml_backend_buffer_init_tensor(buffer, tensor);
}

static struct ggml_tensor * graph_copy_dup_tensor(struct ggml_hash_set hash_set, struct ggml_tensor ** node_copies,
    struct ggml_context * ctx_allocated, struct ggml_context * ctx_unallocated, struct ggml_tensor * src) {

    GGML_ASSERT(src != NULL);
    GGML_ASSERT(src->data && "graph must be allocated");

    size_t id = ggml_hash_insert(&hash_set, src);
    if (id == GGML_HASHSET_ALREADY_EXISTS) {
        return node_copies[ggml_hash_find(&hash_set, src)];
    }

    struct ggml_tensor * dst = ggml_dup_tensor_layout(src->data && !src->view_src ? ctx_allocated : ctx_unallocated, src);
    if (src->view_src != NULL) {
        dst->view_src = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, src->view_src);
        dst->view_offs = src->view_offs;
    }
    dst->op = src->op;
    dst->flags = src->flags;
    memcpy(dst->op_params, src->op_params, sizeof(dst->op_params));
    ggml_set_name(dst, src->name);

    // copy src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        dst->src[i] = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, s);
    }

    node_copies[id] = dst;
    return dst;
}

static void graph_copy_init_tensor(struct ggml_hash_set * hash_set, struct ggml_tensor ** node_copies, bool * node_init, struct ggml_tensor * src) {
    size_t id = ggml_hash_find(hash_set, src);
    if (node_init[id]) {
        return;
    }
    node_init[id] = true;

    struct ggml_tensor * dst = node_copies[id];
    if (dst->view_src != NULL) {
        graph_copy_init_tensor(hash_set, node_copies, node_init, src->view_src);
        enum ggml_status status = ggml_backend_view_init(dst);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    }
    else {
        ggml_backend_tensor_copy(src, dst);
    }

    // init src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        graph_copy_init_tensor(hash_set, node_copies, node_init, s);
    }
}

struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph) {
    GGML_ASSERT(graph);
    struct ggml_hash_set hash_set = ggml_hash_set_new(graph->visited_hash_set.size);
    struct ggml_tensor ** node_copies = (ggml_tensor **) calloc(hash_set.size, sizeof(node_copies[0])); // NOLINT
    bool * node_init = (bool *) calloc(hash_set.size, sizeof(node_init[0]));

    struct ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead()*hash_set.size + ggml_graph_overhead_custom(graph->size, false),
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true
    };

    struct ggml_context * ctx_allocated = ggml_init(params);
    struct ggml_context * ctx_unallocated = ggml_init(params);

    if (ctx_allocated == NULL || ctx_unallocated == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate context for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    // dup nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, node);
    }

    // allocate nodes
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx_allocated, backend);
    if (buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    //printf("copy buffer size: %zu MB\n", ggml_backend_buffer_get_size(buffer) / 1024 / 1024);

    // copy data and init views
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_init_tensor(&hash_set, node_copies, node_init, node);
    }

    // build graph copy
    struct ggml_cgraph * graph_copy = ggml_new_graph_custom(ctx_allocated, graph->size, false);
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct ggml_tensor * node_copy = node_copies[ggml_hash_find(&hash_set, node)];
        graph_copy->nodes[i] = node_copy;
    }
    graph_copy->n_nodes = graph->n_nodes;

    ggml_hash_set_free(&hash_set);
    free(node_copies);
    free(node_init);

    return {
        /* .buffer           = */ buffer,
        /* .ctx_allocated    = */ ctx_allocated,
        /* .ctx_unallocated  = */ ctx_unallocated,
        /* .graph            = */ graph_copy,
    };
}

void ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy) {
    ggml_backend_buffer_free(copy.buffer);
    ggml_free(copy.ctx_allocated);
    ggml_free(copy.ctx_unallocated);
}

bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes) {
    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(backend2, graph);
    if (copy.buffer == NULL) {
        return false;
    }

    struct ggml_cgraph * g1 = graph;
    struct ggml_cgraph * g2 = copy.graph;

    assert(g1->n_nodes == g2->n_nodes);

    if (num_test_nodes != 0) {
        GGML_ASSERT(test_nodes);
        // Compute the whole graph and only test the output for specific tensors
        ggml_backend_graph_compute(backend1, g1);
        ggml_backend_graph_compute(backend2, g2);

        bool verified = false;
        for (int i = 0; i < g1->n_nodes; i++) {
            for (size_t j = 0; j < num_test_nodes; ++j) {
                if (g1->nodes[i] == test_nodes[j]) {
                    callback(i, g1->nodes[i], g2->nodes[i], user_data);
                    verified = true;
                }
            }
        }
        GGML_ASSERT(verified);
    } else {
        for (int i = 0; i < g1->n_nodes; i++) {
            struct ggml_tensor * t1 = g1->nodes[i];
            struct ggml_tensor * t2 = g2->nodes[i];

            assert(t1->op == t2->op && ggml_are_same_layout(t1, t2));

            struct ggml_cgraph g1v = ggml_graph_view(g1, i, i + 1);
            struct ggml_cgraph g2v = ggml_graph_view(g2, i, i + 1);

            ggml_backend_graph_compute(backend1, &g1v);
            ggml_backend_graph_compute(backend2, &g2v);

            if (ggml_is_view_op(t1->op)) {
                continue;
            }

            // compare results, calculate rms etc
            if (!callback(i, t1, t2, user_data)) {
                break;
            }
        }
    }
    ggml_backend_graph_copy_free(copy);

    return true;
}

// CPU backend - buffer

static void * ggml_backend_cpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    uintptr_t data = (uintptr_t)buffer->context;

    // align the buffer
    if (data % TENSOR_ALIGNMENT != 0) {
        data = GGML_PAD(data, TENSOR_ALIGNMENT);
    }

    return (void *)data;
}

static void ggml_backend_cpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_aligned_free(buffer->context, buffer->size);
}

static void ggml_backend_cpu_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memset((char *)tensor->data + offset, value, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy((char *)tensor->data + offset, data, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy(data, (const char *)tensor->data + offset, size);

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cpu_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(src);
    if (ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    memset(buffer->context, value, buffer->size);
}

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_i = {
    /* .free_buffer     = */ ggml_backend_cpu_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_from_ptr_i = {
    /* .free_buffer     = */ NULL, // ptr is not owned by the buffer, so it does not need to be freed
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// CPU backend buffer type

// this buffer type is defined here to make it available to all backends

static const char * ggml_backend_cpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = ggml_aligned_malloc(size);

    if (data == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer of size %zu\n", __func__, size);
        return NULL;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_cpu_buffer_i, data, size);
}

static size_t ggml_backend_cpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

static bool ggml_backend_cpu_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

static const char * ggml_backend_cpu_buffer_from_ptr_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_Mapped";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_cpu_buffer_from_ptr_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_from_ptr_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

ggml_backend_buffer_t ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size) {
    GGML_ASSERT((uintptr_t)ptr % TENSOR_ALIGNMENT == 0 && "buffer pointer must be aligned");
    return ggml_backend_buffer_init(ggml_backend_cpu_buffer_from_ptr_type(), ggml_backend_cpu_buffer_from_ptr_i, ptr, size);
}

// parking, see ggml-alloc.h

struct ggml_backend_park {
    ggml_backend_buffer_t                         host = nullptr; // the data of all parked tensors
    std::vector<std::pair<ggml_tensor *, size_t>> entries;        // tensor, offset of its data in host
};

ggml_backend_park_t ggml_backend_park_ctx_tensors(struct ggml_context * ctx, ggml_backend_buffer_type_t host_buft) {
    GGML_ASSERT(ctx && host_buft);
    auto park = std::make_unique<ggml_backend_park>();
    const size_t align = std::max<size_t>(64, ggml_backend_buft_get_alignment(host_buft));
    size_t total = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->data == nullptr || t->buffer == nullptr || t->view_src != nullptr) {
            continue;
        }
        park->entries.emplace_back(t, total);
        total += GGML_PAD(ggml_nbytes(t), align);
    }
    park->host = ggml_backend_buft_alloc_buffer(host_buft, std::max<size_t>(total, align));
    if (park->host == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate %.2f MiB of %s to park the tensors\n", __func__, total/1048576.0,
            ggml_backend_buft_name(host_buft));
        return nullptr;
    }
    GGML_ASSERT(ggml_backend_buffer_is_host(park->host));
    char * base = (char *) ggml_backend_buffer_get_base(park->host);
    for (const auto & [t, off] : park->entries) {
        ggml_backend_tensor_get(t, base + off, 0, ggml_nbytes(t));
    }
    return park.release();
}

void ggml_backend_park_clear_ctx_tensors(struct ggml_context * ctx) {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        t->data   = nullptr;
        t->buffer = nullptr;
        t->extra  = nullptr;
    }
}

ggml_backend_buffer_t ggml_backend_park_restore_ctx_tensors(ggml_backend_park_t park, struct ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(park && ctx && buft);
    for (const auto & [t, off] : park->entries) {
        GGML_ASSERT(t->data == nullptr && t->buffer == nullptr && "restoring a tensor that is still allocated");
        GGML_UNUSED(off);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buf == nullptr) {
        return nullptr;
    }
    const char * base = (const char *) ggml_backend_buffer_get_base(park->host);
    for (const auto & [t, off] : park->entries) {
        ggml_backend_tensor_set(t, base + off, 0, ggml_nbytes(t));
    }
    return buf;
}

size_t ggml_backend_park_size(ggml_backend_park_t park) {
    return park && park->host ? ggml_backend_buffer_get_size(park->host) : 0;
}

void ggml_backend_park_free(ggml_backend_park_t park) {
    if (park == nullptr) {
        return;
    }
    ggml_backend_buffer_free(park->host);
    delete park;
}
