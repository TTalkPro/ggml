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
#include "ggml-alloc.h"
#include "ggml-impl.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
// keelson S-81:排查用(GGML_SCHED_DEBUG=1)——compute_splits 里每一处等 GPU 的地方打一行(哪一处、等了多久)。
//   prefill 流水调查用:找「异步发图却还在主机上等」的那一处。
static bool ggml_sched_debug_on() {
    static const bool on = getenv("GGML_SCHED_DEBUG") != nullptr;
    return on;
}
#include <cstdint>
#include <list>
#include <mutex>
#include <map>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#endif

// Weight tier disk layer (B3). mmap is used so tier2 copy-ins stream from disk via page
// faults; Windows can fall back to plain file reads later if needed.
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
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
        assert(size >= ggml_nbytes(tensor));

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
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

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

bool ggml_backend_event_query(ggml_backend_event_t event) {
    // returns false if the device cannot tell (no event_query implementation)
    if (event == NULL || event->device->iface.event_query == NULL) {
        return false;
    }

    return event->device->iface.event_query(event->device, event);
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

struct ggml_backend_sched_split_input {
    struct ggml_tensor * tensor;
    struct ggml_tensor * copy; // copy of tensor when n_copies == 1, a host weight can have a copy in each split
    bool is_split_copy;        // true if this split owns its own copy (not shared across splits)
    bool requires_copy;        // for split-local copies, true if a computed node in this split reads it
};

struct ggml_backend_sched_split {
    int backend_id;
    int i_start;
    int i_end;
    struct ggml_backend_sched_split_input * inputs;
    int n_inputs;
    int inputs_capacity;
    // graph view of this split
    struct ggml_cgraph graph;

    // while this split computes, the host weights of the next split (same backend) are uploaded on a copy
    // stream; which inputs is decided by ggml_backend_sched_is_prefetch_input, and they were allocated one
    // split ahead so that the upload does not touch memory this split uses, see ggml_backend_sched_split_graph
    bool prefetches_next;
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
    int                 * hv_tensor_backend_ids;   // [hash_set.size]
    struct ggml_tensor ** hv_tensor_copies;        // [hash_set.size][n_backends][n_copies]
    bool                * hv_tensor_requires_copy; // [hash_set.size] decides if input needs to be copied to each split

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
    bool local_sync;  // keelson S-81:这块 sched 的计算缓冲只给它自己的图用(流水槽位)⇒ 等它算完只等它自己的事件,不整卡同步
    bool pipe;        // keelson S-83:流水模式 —— 输入拷贝不做主机侧等待(见 ggml_backend_sched_set_pipe)
    ggml_backend_event_t copy_done[GGML_SCHED_MAX_BACKENDS];  // S-83:该后端上一次 compute 的输入上传完成事件
    struct ggml_backend_sched_launcher * launcher;  // S-83:发射线程(流水模式下最后一段图交给它发;懒建,见 ggml_backend_sched_launch_post)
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

    char * context_buffer;
    size_t context_buffer_size;

    bool op_offload;

    bool op_offload_all;

    int debug;

    // graph size of the current and the previous scheduling, used by the realloc callback and for debugging
    // graph reallocations [GGML_SCHED_DEBUG_REALLOC]
    // ref: https://github.com/ggml-org/llama.cpp/pull/17617
    int graph_size;
    int prev_graph_size;

    size_t nodes_capacity; // size of node_backend_ids, leaf_backend_ids and their prev_ copies

    int debug_realloc;

    // inputs of the next split read from the backend of the current split before it computes, see ggml_backend_sched_prefetch_inputs
    ggml_backend_event_t prefetch_events[GGML_SCHED_MAX_BACKENDS]; // created on first use, NULL if the backend has no events
    bool                 prefetch_tried [GGML_SCHED_MAX_BACKENDS];

    // backends that take host inputs with set_tensor_async, see ggml_backend_dev_caps
    bool fast_async_host_input[GGML_SCHED_MAX_BACKENDS];

    // overlap host-weight uploads for split + 1 with the compute of split on the same backend
    bool host_weight_prefetch;
    // run_done: everything the backend computed before the current split; uploads are ordered after it
    ggml_backend_event_t weight_prefetch_run_done[GGML_SCHED_MAX_BACKENDS];
    // done: recorded on the backend's copy stream after the pending uploads; the consuming split waits for it
    ggml_backend_event_t weight_prefetch_done[GGML_SCHED_MAX_BACKENDS];
    struct ggml_tensor * weight_prefetched[GGML_SCHED_MAX_SPLIT_INPUTS];
    int n_weight_prefetched;
    struct ggml_backend_sched_split * weight_prefetch_split;

    struct ggml_tensor * prefetched[GGML_SCHED_MAX_SPLIT_INPUTS];
    int n_prefetched;
    int prefetch_split;     // the split that reads the prefetched inputs
    int prefetch_backend_id; // the backend that copies them
};

// keelson S-83:发射线程。两卡按层切的 prefill 里,每块的最后一段图(第二张卡的半栈,~2500 节点)由主机逐节点发射;
//   CUDA 的待发队列只有 1024 个位置(micro:queue.cu —— 第 1028 个 launch 开始被堵),发满之后主机就被锁在这张卡的消费速度上,
//   这段时间里主机发不出下一块的第一张卡半栈 ⇒ 第一张卡每块空转 ~80–110 ms(nsys:dev0 每轮饿 662 ms,期间主机都在 dev1 的 launch 里)。
//   把这最后一段交给发射线程,主机回头去建图 / 发下一块的第一张卡半栈;两张卡就都不断粮。
//   作业按序排队(同一条线程 ⇒ 同一张卡上流的先后 = 作业先后);调用方在动这块 sched 的状态(分段 / 输入 / 释放)之前 ggml_backend_sched_launch_join。
struct ggml_backend_sched_launcher {
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;      // 新作业 / 停机
    std::condition_variable done_cv; // 作业发完
    ggml_backend_t backend = nullptr;
    struct ggml_cgraph * graph = nullptr;
    ggml_backend_event_t done_event = nullptr;  // 发完在这段图后面记的事件(sched->events[id][copy]),由这条线程记
    bool has_job = false;            // 待发或在发
    bool stop = false;
    enum ggml_status status = GGML_STATUS_SUCCESS;  // 最近一次作业的返回值(join 时交给调用方)

    void run() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [this] { return stop || has_job; });
            if (stop) {
                return;
            }
            ggml_backend_t be = backend;
            struct ggml_cgraph * g = graph;
            ggml_backend_event_t ev = done_event;
            lk.unlock();
            const enum ggml_status st = ggml_backend_graph_compute_async(be, g);  // 被队列深度节流就节流 —— 这是开这条线程的原因
            if (ev != NULL) {
                ggml_backend_event_record(ev, be);
            }
            lk.lock();
            status = st;
            has_job = false;
            done_cv.notify_all();
        }
    }

    explicit ggml_backend_sched_launcher() : th([this] { run(); }) {}

    void post(ggml_backend_t be, struct ggml_cgraph * g, ggml_backend_event_t ev) {
        // ⚠️ 必须先把作业字段填好再拿锁置 has_job(线程可能正空转等)
        std::lock_guard<std::mutex> lk(mu);
        GGML_ASSERT(!has_job && "keelson S-83: launcher busy —— 调用方发新作业前要先 join");
        backend = be;
        graph = g;
        done_event = ev;
        has_job = true;
        cv.notify_all();
    }

    // 等在飞的作业发完(发完 ≠ 算完;算完由调用方按事件等)
    enum ggml_status join() {
        std::unique_lock<std::mutex> lk(mu);
        done_cv.wait(lk, [this] { return !has_job; });
        const enum ggml_status st = status;
        status = GGML_STATUS_SUCCESS;
        return st;
    }

    ~ggml_backend_sched_launcher() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        if (th.joinable()) {
            th.join();  // 还有作业在发就让它发完(run 看到 stop 才退)
        }
    }
};

// keelson S-83:等这块 sched 上交给发射线程的作业发完,把它的返回值交给调用方。
//   谁调:任何要改写 sched 状态(分段 / 输入拷贝槽 / 释放)或要等图算完的入口。
static enum ggml_status ggml_backend_sched_launch_join(ggml_backend_sched_t sched) {
    if (sched->launcher == nullptr) {
        return GGML_STATUS_SUCCESS;
    }
    return sched->launcher->join();
}

// keelson S-83:这段图要不要交给发射线程 —— 流水模式 + 不是 CPU 段 + 没有逐节点回调 + 没有主机权重预取(那段的事件得在发射后由主机记)。
//   GGML_SCHED_LAUNCH_THREAD=0 关掉(对照用)。
static bool ggml_backend_sched_launch_defer(ggml_backend_sched_t sched, ggml_backend_t backend) {
    static const int opt = [] {
        const char * s = getenv("GGML_SCHED_LAUNCH_THREAD");
        return s != nullptr ? atoi(s) : 1;
    }();
    return opt != 0 && sched->pipe && !sched->callback_eval && !sched->host_weight_prefetch &&
           ggml_backend_dev_type(ggml_backend_get_device(backend)) != GGML_BACKEND_DEVICE_TYPE_CPU;
}

#define hash_id(tensor) ggml_hash_find_or_insert(&sched->hash_set, tensor)
#define tensor_backend_id(tensor) sched->hv_tensor_backend_ids[hash_id(tensor)]
#define tensor_id_copy(id, backend_id, copy_id) sched->hv_tensor_copies[(id) * sched->n_backends * sched->n_copies + (backend_id) * sched->n_copies + (copy_id)]
#define tensor_copy(tensor, backend_id, copy_id) tensor_id_copy(hash_id(tensor), backend_id, copy_id)

// keelson S-81:等「这块 sched 上一次发出的图」算完。local_sync(流水槽位:计算缓冲只给自己的图用)⇒ 只等它每个后端末尾
//   记的事件;否则(缺省)整卡同步 —— 同一张卡上别的图可能还在读这块 sched 的缓冲(例如与别的 sched 共用缓冲池)。
static void ggml_backend_sched_wait_done(ggml_backend_sched_t sched) {
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->local_sync && sched->events[i][sched->cur_copy] != NULL) {
            ggml_backend_event_synchronize(sched->events[i][sched->cur_copy]);
        } else {
            ggml_backend_synchronize(sched->backends[i]);
        }
    }
}

void ggml_backend_sched_set_local_sync(ggml_backend_sched_t sched, bool on) {
    GGML_ASSERT(sched);
    sched->local_sync = on;
    // S-81:同样的前提(缓冲只给自己的图用)⇒ 换下来的旧缓冲不在原地 free(cudaFree 会同步整张卡,卡上别的图还在飞)
    ggml_gallocr_set_defer_free(sched->galloc, on);
    if (!on) {
        return;
    }
    for (int b = 0; b < sched->n_backends; b++) {
        bool have = false;
        for (int c = 0; c < GGML_SCHED_MAX_COPIES; c++) {
            have = have || sched->events[b][c] != NULL;
        }
        if (!have) {
            sched->events[b][sched->cur_copy] = ggml_backend_event_new(sched->backends[b]->device);
        }
    }
}

// keelson S-83:流水模式(见 ggml-backend.h)
void ggml_backend_sched_set_pipe(ggml_backend_sched_t sched, bool on) {
    GGML_ASSERT(sched);
    sched->pipe = on;
}

void ggml_backend_sched_wait_copies(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    for (int b = 0; b < sched->n_backends; b++) {
        if (sched->copy_done[b] != NULL) {
            ggml_backend_event_synchronize(sched->copy_done[b]);
        }
    }
}

void ggml_backend_sched_free_retired(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    ggml_gallocr_free_retired(sched->galloc);
}

// keelson S-82:计算缓冲留余量(见 ggml-alloc.h / ggml-backend.h 的说明)
void ggml_backend_sched_set_headroom(ggml_backend_sched_t sched, double factor) {
    GGML_ASSERT(sched);
    ggml_gallocr_set_headroom(sched->galloc, factor);
}

static void ggml_backend_sched_split_inputs_grow(struct ggml_backend_sched_split * split) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (split->inputs_capacity > 0) {
        new_cap = 2*split->inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing split inputs capacity from %d to %d\n", __func__, split->inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_backend_sched_split_input *) realloc((void *) split->inputs, new_cap * sizeof(struct ggml_backend_sched_split_input));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_backend_sched_split_input));
        GGML_ABORT("failed to grow split inputs container");
    }
    split->inputs = pnew;
    split->inputs_capacity = new_cap;
}

static struct ggml_tensor * ggml_backend_sched_split_input_copy(ggml_backend_sched_t sched, const struct ggml_backend_sched_split * split, int i) {
    if (sched->n_copies == 1) {
        return split->inputs[i].copy;
    }
    return tensor_copy(split->inputs[i].tensor, split->backend_id, sched->cur_copy);
}

static bool ggml_backend_sched_split_input_requires_copy(ggml_backend_sched_t sched, const struct ggml_backend_sched_split_input * split_input) {
    if (split_input->is_split_copy) {
        return split_input->requires_copy;
    }
    return sched->hv_tensor_requires_copy[hash_id(split_input->tensor)];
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
                        if (ggml_backend_supports_op(sched->backends[b], tensor) &&
                            (sched->op_offload_all || ggml_backend_offload_op(sched->backends[b], tensor))) {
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
                GGML_LOG_DEBUG("[%s (%5.5s)] ", sched->splits[cur_split].inputs[j].tensor->name,
                    fmt_size(ggml_nbytes(sched->splits[cur_split].inputs[j].tensor)));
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

// split `split_id` computes while the host weights of split `split_id + 1` (same backend) are uploaded on a copy
// stream; only without pipeline parallelism, which has its own copy slots and events
static bool ggml_backend_sched_split_prefetches(struct ggml_backend_sched * sched, int split_id) {
    if (!sched->host_weight_prefetch || sched->n_copies != 1 || sched->callback_copy != NULL ||
            split_id + 1 >= sched->n_splits) {
        return false;
    }
    const struct ggml_backend_sched_split * split = &sched->splits[split_id];
    const struct ggml_backend_sched_split * next  = &sched->splits[split_id + 1];
    return next->backend_id == split->backend_id &&
           sched->backends[next->backend_id]->iface.cpy_host_weight_async != NULL;
}

// `input` (an input of split `split_id + 1`) is one of the host weights uploaded while split `split_id` computes.
// a weight that split `split_id` reads as well keeps the synchronous copy: its slot is in use meanwhile
static bool ggml_backend_sched_is_prefetch_input(const struct ggml_backend_sched * sched, int split_id,
        const struct ggml_backend_sched_split_input * split_input) {
    const struct ggml_tensor * input = split_input->tensor;
    if (!ggml_backend_sched_split_input_requires_copy((ggml_backend_sched_t) sched, split_input) ||
            !ggml_backend_sched_is_host_weight(input) || ggml_nbytes(input) == 0) {
        return false;
    }
    const struct ggml_backend_sched_split * split = &sched->splits[split_id];
    for (int i = 0; i < split->n_inputs; i++) {
        if (split->inputs[i].tensor == input) {
            return false;
        }
    }
    return true;
}

// add an input of `split` to the graph copy: a dependency on its source, and the copy that ggml-alloc places here
static void ggml_backend_sched_graph_copy_add_input(struct ggml_backend_sched * sched,
        struct ggml_backend_sched_split * split, int input_index) {
    struct ggml_cgraph * graph_copy = &sched->graph;

    assert(graph_copy->size > (graph_copy->n_nodes + 1));

    struct ggml_tensor * input = split->inputs[input_index].tensor;
    const size_t input_id = hash_id(input);
    struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, split, input_index);

    // add a dependency to the input source so that it is not freed before the copy is done
    struct ggml_tensor * input_dep = ggml_view_tensor(sched->ctx, input);
    input_dep->src[0] = input;
    sched->node_backend_ids[graph_copy->n_nodes] = sched->hv_tensor_backend_ids[input_id];
    graph_copy->nodes[graph_copy->n_nodes++] = input_dep;

    // add a dependency to the input copy so that it is allocated at this point of the split
    sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
    graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
}

// assigns backends to ops and splits the graph into subgraphs that can be computed on the same backend
void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    // keelson S-73 P8d:诊断——主解码图到底走没走 sched(split/alloc 只在这里发生)。
    static const bool sched_log = [] {
        const char * env = getenv("GGML_SCHED_LOG");
        return env != nullptr && atoi(env) == 1;
    }();
    if (sched_log) {
        static int n = 0;
        if (n++ < 40) {
            fprintf(stderr, "[sched-log] split: n_nodes=%d n_backends=%d\n", graph->n_nodes, sched->n_backends);
        }
    }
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

    graph->uid = ggml_graph_next_uid();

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

    // pass 4b: row-lookup tables live on the host (weights with a host buffer, e.g. a mapped token
    //   embedding used only via get_rows). Running those get_rows nodes on a compute backend makes
    //   the scheduler materialize the whole table in the backend's compute buffer (a 151936x4096
    //   BF16 table => ~1.2 GB, H3-Image-PE's 248320x5120 => 2.4 GB => OOM on a 16 GB card).
    //   Running them on the backend that owns the source buffer instead only moves the [d, n]
    //   result. The gathered rows are identical on every backend (pure row copy), so this only
    //   changes where the copy happens.
    {
        int host_backend_id = -1;
        for (int b = 0; b < sched->n_backends; b++) {
            if (ggml_backend_dev_type(ggml_backend_get_device(sched->backends[b])) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                host_backend_id = b;
                break;
            }
        }
        if (host_backend_id != -1) {
            for (int i = 0; i < graph->n_nodes; i++) {
                struct ggml_tensor * node = graph->nodes[i];
                if (node->op != GGML_OP_GET_ROWS || node->src[0] == NULL) {
                    continue;
                }
                struct ggml_tensor * src = node->src[0]->view_src ? node->src[0]->view_src : node->src[0];
                if (src->buffer == NULL || src->op != GGML_OP_NONE) {
                    continue;  // views of compute tensors / graph-internal tensors keep their own assignment
                }
                ggml_backend_buffer_type_t src_buft = ggml_backend_buffer_get_type(src->buffer);
                bool host_buffer = true;
                for (int b = 0; b < sched->n_backends; b++) {
                    if (b != host_backend_id && ggml_backend_get_device(sched->backends[b]) == ggml_backend_buft_get_device(src_buft)) {
                        host_buffer = false;
                        break;
                    }
                }
                if (host_buffer) {
                    tensor_backend_id(node) = host_backend_id;
                    tensor_backend_id(node->src[0]) = host_backend_id;
                }
            }
        }
        // a view of a row-lookup result (reshape / permute / transpose / cont-free slice of the get_rows output) was
        //   already assigned in pass 4 to the backend the get_rows node had *before* this pass moved it to the host.
        //   A view is a pointer into its view_src's buffer, so it has to follow: left on the compute backend the
        //   scheduler sees "same backend as the consumer, no copy needed" and the consumer reads host memory from the
        //   GPU (keelson S-77 T7b: DSpark on CUDA, GGML_OP_REPEAT of the reshaped embedding => illegal address).
        //   view_src of a view of a view is the base tensor, so one pass over the graph is enough.
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (!ggml_is_view_op(node->op) || node->view_src == NULL) {
                continue;
            }
            if (tensor_backend_id(node->view_src) == host_backend_id && tensor_backend_id(node) != host_backend_id) {
                tensor_backend_id(node) = host_backend_id;
                SET_CAUSE(node, "4b.view");
            }
        }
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
        bool split_has_nodes = false;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];

            if (ggml_is_view_op(node->op)) {
                continue;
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
                        if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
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

                if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                    const bool is_split_host_copy = sched->n_copies == 1 && ggml_backend_sched_is_host_weight(src);
                    bool new_copy = tensor_id_copy(src_id, cur_backend_id, 0) == NULL;
                    int split_input_id = -1;
                    // a host weight read by several splits (e.g. a looped layer) gets a new copy in each split
                    // so the copy is freed after the split and the copy callback runs for each split
                    if (!new_copy && is_split_host_copy) {
                        new_copy = true;
                        for (int k = 0; k < split->n_inputs; k++) {
                            if (split->inputs[k].tensor == src) {
                                split_input_id = k;
                                new_copy = false;
                                break;
                            }
                        }
                    }
                    // create a copy of the input in the split's backend
                    if (new_copy) {
                        ggml_backend_t backend = sched->backends[cur_backend_id];
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                            if (is_split_host_copy) {
                                ggml_format_name(tensor_copy, "s%d#%s#%s", i_split, ggml_backend_name(backend), src->name);
                            } else {
                                ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                            }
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
                        split->inputs[n_inputs] = { src, tensor_id_copy(src_id, cur_backend_id, 0), is_split_host_copy, false };
                        split_input_id = n_inputs;
                    }
                    // inputs of nodes that are not computed (e.g. the unselected branches of ggml_build_forward_select)
                    // stay in the split so that the allocation does not change, but they do not need to be copied
                    if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                        if (is_split_host_copy) {
                            GGML_ASSERT(split_input_id >= 0);
                            split->inputs[split_input_id].requires_copy = true;
                        } else {
                            sched->hv_tensor_requires_copy[src_id] = true;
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

        if (sched_log) {
            static int m = 0;
            if (m++ < 40) {
                fprintf(stderr, "[sched-log] split %d: range=[%d,%d) view_nodes=%d backend=%s\n",
                        i, split->i_start, split->i_end, split->graph.n_nodes, ggml_backend_name(sched->backends[split->backend_id]));
            }
        }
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

        split->prefetches_next = ggml_backend_sched_split_prefetches(sched, i);

        // the host weights that the next split reads while this one computes are allocated here, one split ahead:
        // ggml-alloc then never places a tensor of this split over them, so the upload does not have to wait for it
        if (split->prefetches_next) {
            struct ggml_backend_sched_split * next = &sched->splits[i + 1];
            for (int j = 0; j < next->n_inputs; j++) {
                if (ggml_backend_sched_is_prefetch_input(sched, i, &next->inputs[j])) {
                    ggml_backend_sched_graph_copy_add_input(sched, next, j);
                }
            }
        }

        // add inputs to the graph copy so that they are allocated by ggml-alloc at the start of the split
        // (those allocated one split ahead are left where they are)
        for (int j = 0; j < split->n_inputs; j++) {
            if (i > 0 && sched->splits[i - 1].prefetches_next &&
                    ggml_backend_sched_is_prefetch_input(sched, i - 1, &split->inputs[j])) {
                continue;
            }
            ggml_backend_sched_graph_copy_add_input(sched, split, j);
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
                struct ggml_tensor * input = split->inputs[j].tensor;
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

    // set ids for all splits
    for (int i = 0; i < sched->n_splits; ++i) {
        sched->splits[i].graph.uid = ggml_graph_next_uid();
    }
}

static void ggml_backend_sched_on_realloc(ggml_backend_sched_t sched, bool backend_ids_changed, bool graph_size_changed) {
    if (sched->callback_realloc != NULL) {
        sched->callback_realloc(sched, &sched->graph, backend_ids_changed, graph_size_changed, sched->callback_realloc_user_data);
    }

    if (sched->debug_realloc > 0) {
        // we are interested only in situations where the graph was reallocated even though its size remained the same [GGML_SCHED_DEBUG_REALLOC]
        // example: https://github.com/ggml-org/llama.cpp/pull/17143
        const bool unexpected = !backend_ids_changed && !graph_size_changed;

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
        const auto dbg_t0 = std::chrono::steady_clock::now();
        const bool dbg = ggml_sched_debug_on();
        if (dbg)  // keelson S-81:排查 —— 为什么要走重新预留这条路
            std::fprintf(stderr, "[sched-realloc] backend_ids_changed=%d alloc_failed=%d graph_size_changed=%d n_nodes=%d n_leafs=%d\n",
                         (int)backend_ids_changed, (int)!backend_ids_changed, (int)graph_size_changed, sched->graph.n_nodes,
                         sched->graph.n_leafs);
        auto dbg_ms = [&dbg_t0]() {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dbg_t0).count();
        };

        // a scheduler that shares its buffers plans each new graph in buffers sized for the graphs of all its users,
        // so only a growth of the buffers is a reallocation
        const bool shared = ggml_gallocr_buf_pool_shared(sched->galloc);
        if (!shared) {
            ggml_backend_sched_on_realloc(sched, backend_ids_changed, graph_size_changed);
        }

        // the re-allocation may cause the split inputs to be moved to a different address
        // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
        if (sched->local_sync) {
            ggml_backend_sched_wait_done(sched);  // S-81:流水槽位只等自己(别的 sched 的图可以同时在飞)
        } else {
            for (int i = 0; i < sched->n_backends; i++) {
                ggml_backend_synchronize(sched->backends[i]);
            }
        }

        const size_t size_prev = shared ? ggml_backend_sched_get_buffers_size(sched) : 0;
        double dbg_t_wait = 0;
        if (dbg) {
            dbg_t_wait = dbg_ms();
        }

        if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
            GGML_LOG_ERROR("%s: failed to reserve graph buffers\n", __func__);
            return false;
        }
        if (dbg) std::fprintf(stderr, "[sched-realloc]   wait=%.1f ms reserve=%.1f ms", dbg_t_wait, dbg_ms() - dbg_t_wait);

        if (shared && ggml_backend_sched_get_buffers_size(sched) > size_prev) {
            ggml_backend_sched_on_realloc(sched, backend_ids_changed, graph_size_changed);
        }
        if (!ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
            GGML_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            return false;
        }
        if (dbg) std::fprintf(stderr, " alloc=%.1f ms\n", dbg_ms());
    }

    return true;
}

// returns true if the copy is reading asynchronously from host memory, to safely write to the memory a synchronization on the split backend is then needed
static bool ggml_backend_sched_copy_input(ggml_backend_sched_t sched, struct ggml_backend_sched_split * split, int input_id) {
    const int split_backend_id = split->backend_id;
    ggml_backend_t split_backend = sched->backends[split_backend_id];
    struct ggml_tensor * input = split->inputs[input_id].tensor;
    ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, input);
    struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, split, input_id);

    // already uploaded asynchronously while the previous split was computing
    if (split == sched->weight_prefetch_split) {
        for (int i = 0; i < sched->n_weight_prefetched; i++) {
            if (sched->weight_prefetched[i] == input) {
                return false;
            }
        }
    }

    // read before the previous split, wait for the copy only
    if (split == &sched->splits[sched->prefetch_split]) {
        for (int i = 0; i < sched->n_prefetched; i++) {
            if (sched->prefetched[i] == input) {
                ggml_backend_event_synchronize(sched->prefetch_events[sched->prefetch_backend_id]);
                return false;
            }
        }
    }

    // keelson S-83:流水模式下,主机内存(用户输入 / CPU 段算出的)直接异步上传,不做任何主机侧等待:
    //   调用方保证主机内存在这块 sched 的下一次 compute 之前不被改写(改写前 wait_copies),且放在锁页内存里
    //   (pageable 的异步上传在流里挂着跨卡等待时会把主机堵到那段算完)。
    ggml_backend_buffer_t input_buf = input->view_src ? input->view_src->buffer : input->buffer;
    const bool from_host = ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
            ggml_backend_buffer_is_host(input_buf) && !ggml_backend_sched_is_host_weight(input) && ggml_nbytes(input) > 0;
    if (sched->pipe && from_host) {
        ggml_backend_tensor_set_async(split_backend, input_cpy, input->data, 0, ggml_nbytes(input));
        return false;
    }

    // without pipeline parallelism the input copy has a single slot, so it can be written in order on the split backend
    if (sched->fast_async_host_input[split_backend_id] && sched->events[split_backend_id][sched->cur_copy] == NULL && from_host) {
        ggml_backend_tensor_set_async(split_backend, input_cpy, input->data, 0, ggml_nbytes(input));
        return true;
    }

    if (input->flags & GGML_TENSOR_FLAG_INPUT) {
        // inputs from the user must be copied immediately to prevent the user overwriting the data before the copy is done
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
        } else {
            ggml_backend_synchronize(split_backend);
        }
        ggml_backend_tensor_copy(input, input_cpy);
        return false;
    }

    // wait for the split backend to finish using the input before overwriting it
    // S-83:流水模式下 input_cpy 只给自己的图用,拷贝排在这条流上按序 ⇒ 不必在主机上等(有事件就只排一次流内等待)
    if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
        ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
    } else if (!sched->pipe) {
        ggml_backend_synchronize(split_backend);
    }

    if (sched->callback_copy != NULL && ggml_backend_sched_is_host_weight(input) &&
        sched->callback_copy(split_backend, input, input_cpy, &split->graph, sched->callback_copy_user_data)) {
        return false;
    }

    // try async copy, but if not possible, we can still use a sync copy without synchronizing the dst backend, since we handle the synchronization here with multiple copies and events
    // TODO: add public function to facilitate this, since applications do not have direct access to the backend interface
    if (!split_backend->iface.cpy_tensor_async || !split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy)) {
        ggml_backend_synchronize(input_backend);
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
        } else {
            ggml_backend_synchronize(split_backend);
        }
        ggml_backend_tensor_copy(input, input_cpy);
    }
    return false;
}

// the inputs of the next split that are computed on the backend of this split before it, and copied to host memory,
// are copied before this split computes, so that the next split waits for these copies instead of this split
// e.g. a CPU split runs while a GPU split computes, if it reads only the results of the earlier splits
static void ggml_backend_sched_prefetch_inputs(ggml_backend_sched_t sched, int split_id) {
    sched->n_prefetched = 0;
    if (split_id + 1 >= sched->n_splits) {
        return;
    }
    struct ggml_backend_sched_split * split = &sched->splits[split_id];
    struct ggml_backend_sched_split * next  = &sched->splits[split_id + 1];
    const int backend_id = split->backend_id;
    ggml_backend_t backend = sched->backends[backend_id];
    if (backend->iface.get_tensor_async == NULL) {
        return;
    }

    for (int i = 0; i < next->n_inputs && sched->n_prefetched < GGML_SCHED_MAX_SPLIT_INPUTS; i++) {
        struct ggml_tensor * input = next->inputs[i].tensor;
        if ((input->flags & GGML_TENSOR_FLAG_INPUT) || tensor_backend_id(input) != backend_id) {
            continue;
        }
        struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, next, i);
        if (input_cpy->buffer == NULL || !ggml_backend_buffer_is_host(input_cpy->buffer)) {
            continue;
        }

        // only results of earlier splits, the copy callback of this split runs later and can write other tensors (e.g. the MoE cache)
        const struct ggml_tensor * base = input->view_src ? input->view_src : input;
        if (base->buffer == NULL || ggml_backend_buffer_get_usage(base->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            continue;
        }

        // not if this split computes or writes the input
        bool written = false;
        for (int j = 0; j < split->graph.n_nodes && !written; j++) {
            const struct ggml_tensor * node = split->graph.nodes[j];
            written = !ggml_is_view_op(node->op) && (node == base || node->view_src == base);
        }
        if (written) {
            continue;
        }

        if (!sched->prefetch_tried[backend_id]) {
            sched->prefetch_tried[backend_id]  = true;
            sched->prefetch_events[backend_id] = ggml_backend_event_new(backend->device);
        }
        if (sched->prefetch_events[backend_id] == NULL) {
            return;
        }

        ggml_backend_tensor_get_async(backend, input, input_cpy->data, 0, ggml_nbytes(input));
        sched->prefetched[sched->n_prefetched++] = input;
    }

    if (sched->n_prefetched > 0) {
        sched->prefetch_split      = split_id + 1;
        sched->prefetch_backend_id = backend_id;
        ggml_backend_event_record(sched->prefetch_events[backend_id], backend);
    }
}

// upload the host weights of split `split_id + 1` before split `split_id` computes, on the backend's copy stream:
// ordered after everything the backend computed so far (the slot's previous readers), and overlapped with split
// `split_id`. the consuming split waits for the uploads on its compute stream, see ggml_backend_sched_compute_splits
static void ggml_backend_sched_prefetch_host_weights(ggml_backend_sched_t sched, int split_id) {
    sched->n_weight_prefetched = 0;
    sched->weight_prefetch_split = NULL;

    struct ggml_backend_sched_split * split = &sched->splits[split_id];
    struct ggml_backend_sched_split * next  = &sched->splits[split_id + 1];
    const int backend_id = split->backend_id;
    ggml_backend_t backend = sched->backends[backend_id];

    if (sched->weight_prefetch_run_done[backend_id] == NULL || sched->weight_prefetch_done[backend_id] == NULL) {
        return;
    }

    for (int i = 0; i < next->n_inputs && sched->n_weight_prefetched < GGML_SCHED_MAX_SPLIT_INPUTS; i++) {
        struct ggml_tensor * input = next->inputs[i].tensor;
        if (!ggml_backend_sched_is_prefetch_input(sched, split_id, &next->inputs[i])) {
            continue;
        }

        // the copy of the next split's input, the one that is allocated one split ahead
        struct ggml_tensor * input_cpy = ggml_backend_sched_split_input_copy(sched, next, i);
        backend->iface.cpy_host_weight_async(backend, input, input_cpy,
            sched->weight_prefetch_run_done[backend_id], sched->weight_prefetch_done[backend_id]);
        sched->weight_prefetched[sched->n_weight_prefetched++] = input;
    }

    if (sched->n_weight_prefetched > 0) {
        sched->weight_prefetch_split = next;
    }
}

static enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    struct ggml_backend_sched_split * splits = sched->splits;

    // forget what a previous graph compute prefetched: its tensors may be gone and their memory reused
    sched->n_weight_prefetched = 0;
    sched->weight_prefetch_split = NULL;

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

        const auto dbg_tc0 = std::chrono::steady_clock::now();  // S-83:排查 —— 输入拷贝阶段的主机墙钟
        // copy the input tensors to the split backend
        // the weights in host memory are copied last, so that the copy callback can read the other inputs of the split
        bool host_read_pending = false;
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            struct ggml_tensor * input = split->inputs[input_id].tensor;
            if (!ggml_backend_sched_is_host_weight(input) && ggml_backend_sched_split_input_requires_copy(sched, &split->inputs[input_id])) {
                host_read_pending |= ggml_backend_sched_copy_input(sched, split, input_id);
            }
        }
        // the host data of async copies can be overwritten by later splits or by the user after this function returns
        if (host_read_pending) {
            ggml_backend_synchronize(split_backend);
        }
        // after the copies above, which may read host memory reused by the copies of the next split
        // before the weights, whose copy callback may queue large uploads
        ggml_backend_sched_prefetch_inputs(sched, split_id);
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            struct ggml_tensor * input = split->inputs[input_id].tensor;
            if (ggml_backend_sched_is_host_weight(input) && ggml_backend_sched_split_input_requires_copy(sched, &split->inputs[input_id])) {
                ggml_backend_sched_copy_input(sched, split, input_id);
            }
        }

        // the host weights uploaded while the previous split computed
        if (split->n_inputs > 0 && split_id > 0 && sched->splits[split_id - 1].prefetches_next &&
                sched->weight_prefetch_done[split_backend_id] != NULL) {
            ggml_backend_event_wait(split_backend, sched->weight_prefetch_done[split_backend_id]);
        }
        // queue the next split's host-weight uploads before this split computes, so they overlap with it
        // (after the synchronous input copies above, which wait for the whole device)
        if (split->prefetches_next) {
            ggml_backend_sched_prefetch_host_weights(sched, split_id);
        }

        if (ggml_sched_debug_on())
            std::fprintf(stderr, "[split] id=%d backend=%d inputs=%d cb=%p copy_wall=%.1f ms\n", split_id, split_backend_id,
                         split->n_inputs, (void*)sched->callback_eval,
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dbg_tc0).count());
        // S-83:流水模式 —— 这一段的输入都已排进 split_backend 的流;记一个事件,槽位被复用、要改写它的主机输入时只等这个
        //   (不等计算;计算缓冲的复用靠同一条流的先后)。
        if (sched->pipe) {
            if (sched->copy_done[split_backend_id] == NULL) {
                sched->copy_done[split_backend_id] = ggml_backend_event_new(split_backend->device);
            }
            if (sched->copy_done[split_backend_id] != NULL) {
                ggml_backend_event_record(sched->copy_done[split_backend_id], split_backend);
            }
        }

        // keelson S-83:流水模式下,最后一段图交给发射线程(见 ggml_backend_sched_launcher);它的事件由发射线程在发完之后记
        const bool deferred = split_id == sched->n_splits - 1 && ggml_backend_sched_launch_defer(sched, split_backend);
        if (deferred) {
            if (sched->launcher == nullptr) {
                sched->launcher = new ggml_backend_sched_launcher();
            }
            const enum ggml_status pj = ggml_backend_sched_launch_join(sched);  // 上一块留下的作业(通常早发完了)
            if (pj != GGML_STATUS_SUCCESS) {
                return pj;
            }
            sched->launcher->post(split_backend, &split->graph, sched->events[split_backend_id][sched->cur_copy]);
        } else if (!sched->callback_eval) {
            const auto dbg_lt0 = std::chrono::steady_clock::now();
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            if (ggml_sched_debug_on())
                std::fprintf(stderr, "[split-launch] backend=%d nodes=%d wall=%.1f ms\n", split_backend_id,
                             split->graph.n_nodes, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dbg_lt0).count());
            if (ec != GGML_STATUS_SUCCESS) {
                if (sched->weight_prefetch_done[split_backend_id] != NULL) {
                    ggml_backend_event_synchronize(sched->weight_prefetch_done[split_backend_id]);
                }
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
                    if (sched->weight_prefetch_done[split_backend_id] != NULL) {
                        ggml_backend_event_synchronize(sched->weight_prefetch_done[split_backend_id]);
                    }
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

        // the next split's host-weight uploads are ordered after this split
        if (!deferred && sched->host_weight_prefetch && sched->weight_prefetch_run_done[split_backend_id] != NULL) {
            ggml_backend_event_record(sched->weight_prefetch_run_done[split_backend_id], split_backend);
        }

        // record the event of this split
        if (!deferred && sched->events[split_backend_id][sched->cur_copy] != NULL) {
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

    int                 * backend_ids   = (int *) malloc(hash_set.size * sizeof(int));
    struct ggml_tensor ** copies        = (ggml_tensor **) malloc(hash_set.size * n_copies * sizeof(struct ggml_tensor *));
    bool                * requires_copy = (bool *) malloc(hash_set.size * sizeof(bool));
    GGML_ASSERT(backend_ids != NULL && copies != NULL && requires_copy != NULL);

    memset(backend_ids,   -1, hash_set.size * sizeof(int));
    memset(copies,         0, hash_set.size * n_copies * sizeof(struct ggml_tensor *));
    memset(requires_copy,  0, hash_set.size * sizeof(bool));

    for (size_t i = 0; i < sched->hash_set.size; i++) {
        if (!ggml_bitset_get(sched->hash_set.used, i)) {
            continue;
        }
        const size_t j = ggml_hash_insert(&hash_set, sched->hash_set.keys[i]);
        backend_ids[j]   = sched->hv_tensor_backend_ids[i];
        requires_copy[j] = sched->hv_tensor_requires_copy[i];
    }

    ggml_hash_set_free(&sched->hash_set);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_copies);
    free(sched->hv_tensor_requires_copy);

    sched->hash_set                = hash_set;
    sched->hv_tensor_backend_ids   = backend_ids;
    sched->hv_tensor_copies        = copies;
    sched->hv_tensor_requires_copy = requires_copy;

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

        sched->weight_prefetch_run_done[b] = ggml_backend_event_new(backends[b]->device);
        sched->weight_prefetch_done[b]     = ggml_backend_event_new(backends[b]->device);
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
    delete sched->launcher;  // S-83:停发射线程(还有作业在发就让它发完)—— 要在放 events / splits 之前
    for (int b = 0; b < sched->n_backends; b++) {
        for (int c = 0; c < sched->n_copies; c++) {
            ggml_backend_event_free(sched->events[b][c]);
        }
        ggml_backend_event_free(sched->prefetch_events[b]);
        ggml_backend_event_free(sched->weight_prefetch_run_done[b]);
        ggml_backend_event_free(sched->weight_prefetch_done[b]);
        ggml_backend_event_free(sched->copy_done[b]);  // S-83
    }
    ggml_gallocr_free(sched->galloc);
    ggml_free(sched->ctx);
    ggml_hash_set_free(&sched->hash_set);
    for (int i = 0; i < sched->splits_capacity; i++) {
        free(sched->splits[i].inputs);
    }
    free(sched->splits);
    free(sched->graph_inputs);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_copies);
    free(sched->hv_tensor_requires_copy);
    free(sched->node_backend_ids);
    free(sched->leaf_backend_ids);
    free(sched->prev_node_backend_ids);
    free(sched->prev_leaf_backend_ids);
    free(sched->context_buffer);
    free(sched->graph.nodes);
    free(sched->graph.leafs);
    free(sched);
}

void ggml_backend_sched_set_op_offload_all(ggml_backend_sched_t sched, bool op_offload_all) {
    if (sched == NULL) {
        return;
    }
    sched->op_offload_all = op_offload_all;
}

void ggml_backend_sched_set_weight_prefetch(ggml_backend_sched_t sched, bool weight_prefetch) {
    if (sched == NULL) {
        return;
    }
    // takes effect when a graph is next split; already split graphs keep their layout and behavior
    sched->host_weight_prefetch = weight_prefetch;
}

void ggml_backend_sched_reset(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    ggml_backend_sched_launch_join(sched);  // S-83:发射线程还在用这块 sched 的分段 ⇒ 先等它发完
    // reset state for the next run
    if (!sched->is_reset) {
        ggml_hash_set_reset(&sched->hash_set);
        memset(sched->hv_tensor_backend_ids,  -1, sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
        memset(sched->hv_tensor_copies,        0, sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
        memset(sched->hv_tensor_requires_copy, 0, sched->hash_set.size * sizeof(sched->hv_tensor_requires_copy[0]));
        sched->is_reset = true;
    }
    sched->is_alloc = false;
}

void ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes) {
    GGML_ASSERT(sched);
    ggml_backend_sched_launch_join(sched);  // S-83:发射线程还在用这块 sched 的分段 ⇒ 先等它发完
    GGML_ASSERT(sizes);
    ggml_backend_sched_fit_graph(sched, measure_graph);

    ggml_backend_sched_reset(sched);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    ggml_gallocr_reserve_n_size(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes);
}

bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph) {
    GGML_ASSERT(sched);
    ggml_backend_sched_launch_join(sched);  // S-83:发射线程还在用这块 sched 的分段 ⇒ 先等它发完
    ggml_backend_sched_fit_graph(sched, measure_graph);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
        return false;
    }

    ggml_backend_sched_reset(sched);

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
    ggml_backend_sched_launch_join(sched);  // S-83:发射线程还在用这块 sched 的分段 ⇒ 先等它发完
    ggml_backend_sched_fit_graph(sched, graph);
    GGML_ASSERT(!sched->is_alloc);

    sched->cur_copy = sched->next_copy;
    sched->next_copy = (sched->next_copy + 1) % sched->n_copies;

    ggml_backend_sched_split_graph(sched, graph);

    if (!ggml_backend_sched_alloc_splits(sched)) {
        return false;
    }

    sched->is_alloc = true;

    return true;
}

enum ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    enum ggml_status err = ggml_backend_sched_graph_compute_async(sched, graph);
    ggml_backend_sched_synchronize(sched);
    return err;
}

enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    ggml_backend_sched_launch_join(sched);  // S-83:发射线程还在用这块 sched 的分段 ⇒ 先等它发完
    if (!sched->is_reset && !sched->is_alloc) {
        ggml_backend_sched_reset(sched);
    }

    if (!sched->is_alloc) {
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    return ggml_backend_sched_compute_splits(sched);
}

void ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    ggml_backend_sched_launch_join(sched);  // S-83:发射线程还在用这块 sched 的分段 ⇒ 先等它发完
    if (sched->local_sync) {  // S-81:流水槽位 —— 只等这块 sched 自己的图
        ggml_backend_sched_wait_done(sched);
        if (!sched->is_alloc) {
            sched->next_copy = 0;
        }
        return;
    }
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

// Weight tier buffer type (S-71 B1)
//
// This type tracks tensor admission for three-tier weight residency. It deliberately does not
// plug into the dynamic graph allocator: weights are registered explicitly (or with
// alloc_buffer_n), while compute buffers remain allocated with the backend's normal buft.
//
// B1 only performs admission accounting. Tier0 and tier1 use their configured backing bufts so
// that tensors are valid after registration; tier2 is metadata-only until the B3 disk layer
// supplies mmap and copy-in primitives. The callback below is the load-time hook around which
// B2 can add prefetch/evict state and instrumentation.

struct ggml_weight_tier_context {
    std::mutex mutex;
    ggml_backend_buffer_type_t vram_buft = NULL;
    ggml_backend_buffer_type_t host_buft = NULL;
    size_t vram_limit = 0;
    size_t host_limit = 0;
    size_t cache_reserve = 0;
    size_t vram_used = 0;
    size_t host_used = 0;
    size_t disk_used = 0;

    void (*on_tensor_assigned)(const struct ggml_tensor * tensor,
                               const struct ggml_weight_tier_info * info, void * user_data) = NULL;
    void * user_data = NULL;

    std::unordered_map<const struct ggml_tensor *, size_t> pending_disk_offsets;
    std::unordered_map<const struct ggml_tensor *, struct ggml_weight_tier_info> infos;

    // B2 runtime cache in a single bounded pool carved out of vram_limit (below any
    // cache_reserve). Entries live in an LRU list (front = most recently used) and occupy
    // contiguous pool ranges tracked in by_offset for first-fit allocation.
    struct cache_entry {
        struct ggml_tensor * tensor;
        size_t offset;
        size_t size;        // pool bytes occupied (padded alloc size)
        void * home_data;   // tier1: host pool pointer; tier2: NULL
        ggml_backend_buffer_t home_buffer; // tier1: host backing buffer; tier2: mmap-backed CPU buffer
    };
    ggml_backend_buffer_t cache_buffer = NULL;
    char * cache_base = NULL;
    size_t cache_capacity = 0;
    size_t cache_used = 0;
    std::list<cache_entry> lru;
    std::map<size_t, std::list<cache_entry>::iterator> by_offset;
    std::unordered_map<const struct ggml_tensor *, std::list<cache_entry>::iterator> resident;

    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t evictions = 0;
    uint64_t disk_reads = 0;

    // S-71 B6:the group the consumer is about to read (pinned). Pinned entries are never
    // evicted: the prefetch of the next group must not overwrite the slots the current
    // graph is reading.
    std::unordered_set<const struct ggml_tensor *> pinned;

    // B3 disk layer: read-only mapping of the backing file. Copy-in reads
    // map + disk_offset, so page faults stream tensor bytes from disk.
    //
    // B5: 不止一个文件。宿主可以把某张张量的原始字节(type + 数据)写进自己的
    //   spill 文件,再用 set_disk_blob 报 (path, offset, size);每个文件一份 mmap,
    //   读的时候缺页流式。旧 API(set_disk_offset + set_disk_path)仍旧是
    //   「整份 GGUF 文件的一次 mmap + 文件内偏移」,语义不变。
    struct disk_file {
        std::string path;
#ifndef _WIN32
        int fd = -1;
#else
        HANDLE h_file = INVALID_HANDLE_VALUE;
        HANDLE h_map = NULL;
#endif
        void * map = NULL;
        size_t size = 0;
        ggml_backend_buffer_t home_buffer = NULL;
    };
    std::vector<disk_file> disk_files;
    std::unordered_map<std::string, size_t> disk_file_ids;
    size_t primary_disk_file = SIZE_MAX; // set_disk_path 设的那份(旧 API 的落点)

    // B5: 每张张量自己的落盘位置(宿主写的 spill 文件)。
    struct disk_blob {
        std::string path;
        size_t offset = 0;
        size_t size = 0;
    };
    std::unordered_map<const struct ggml_tensor *, struct disk_blob> blobs;
    std::unordered_map<const struct ggml_tensor *, struct disk_blob> pending_disk_blobs;

    // B4 async residency. Uploads go through async_backend's cpy_host_weight_async (a
    // dedicated copy stream), ordered after copy_wait_event, which the caller records via
    // notify_graph_done once the graph reading the previous slot contents has been enqueued.
    // A single "done" event is re-recorded after every copy: cudaEventRecord overwrites, so
    // it always refers to the latest upload; wait() synchronizes on it.
    ggml_backend_t async_backend = NULL;
    bool owns_async_backend = false;
    ggml_backend_event_t copy_wait_event = NULL;
    ggml_backend_event_t copy_done_event = NULL;
    uint64_t async_copies = 0;
    uint64_t inflight = 0;
    // Tensors whose upload is in flight (needed by wait_tensor).
    std::unordered_set<const struct ggml_tensor *> inflight_tensors;
};

static struct ggml_weight_tier_context * ggml_backend_weight_tier_context(
        ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft != NULL);
    return (struct ggml_weight_tier_context *)buft->context;
}

static const char * ggml_backend_weight_tier_get_name(ggml_backend_buffer_type_t buft) {
    return "WEIGHT_TIER";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_weight_tier_alloc_buffer(
        ggml_backend_buffer_type_t buft, size_t size) {
    // Single-buffer allocation has no per-tensor admission information. Callers must use
    // ggml_backend_weight_tier_register_tensor or ggml_backend_buft_alloc_buffer_n.
    if (size != 0) {
        GGML_LOG_ERROR("%s: size %zu requires tensor registration\n", __func__, size);
        return NULL;
    }
    return ggml_backend_buffer_init(buft, {}, NULL, 0);

    GGML_UNUSED(buft);
}

static size_t ggml_backend_weight_tier_get_alignment(ggml_backend_buffer_type_t buft) {
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    if (ctx->vram_buft != NULL) {
        return ggml_backend_buft_get_alignment(ctx->vram_buft);
    }
    if (ctx->host_buft != NULL) {
        return ggml_backend_buft_get_alignment(ctx->host_buft);
    }
    return TENSOR_ALIGNMENT;
}

static size_t ggml_backend_weight_tier_padded_size(
        ggml_backend_buffer_type_t buft, struct ggml_tensor * tensor) {
    ggml_backend_buffer_type_t backing = buft != NULL ? buft : ggml_backend_cpu_buffer_type();
    const size_t alignment = ggml_backend_buft_get_alignment(backing);
    return GGML_PAD(ggml_backend_buft_get_alloc_size(backing, tensor), alignment);
}

static void ggml_backend_weight_tier_fill_info(
        struct ggml_weight_tier_info * info, const struct ggml_tensor * tensor,
        enum ggml_weight_tier tier, size_t tier_offset, size_t disk_offset, size_t size) {
    *info = {};
    info->tier = tier;
    info->type = tensor->type;
    info->tier_offset = tier_offset;
    info->disk_offset = disk_offset;
    info->size = size;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        info->ne[i] = tensor->ne[i];
    }
}

static bool ggml_backend_weight_tier_insert_info(
        struct ggml_weight_tier_context * ctx, struct ggml_tensor * tensor,
        const struct ggml_weight_tier_info * info) {
    if (ctx->infos.find(tensor) != ctx->infos.end()) {
        return false;
    }
    ctx->infos.emplace(tensor, *info);
    return true;
}

static size_t ggml_backend_weight_tier_vram_budget(
        const struct ggml_weight_tier_context * ctx) {
    // Load-time tier0 admission must leave the B2 cache reserve untouched; otherwise the
    // runtime cache pool would have no room and tier1/tier2 tensors could never be pulled in.
    return ctx->vram_limit > ctx->cache_reserve ? ctx->vram_limit - ctx->cache_reserve : 0;
}

static void ggml_backend_weight_tier_notify(
        struct ggml_weight_tier_context * ctx, struct ggml_tensor * tensor,
        const struct ggml_weight_tier_info * info) {
    if (ctx->on_tensor_assigned != NULL) {
        ctx->on_tensor_assigned(tensor, info, ctx->user_data);
    }
}

// B2 runtime cache. All helpers below assume ctx->mutex is held.

static bool ggml_backend_weight_tier_cache_alloc(
        struct ggml_weight_tier_context * ctx, size_t size, size_t * offset) {
    // First fit in the gaps between the resident ranges. Entries are cached weights with
    // roughly uniform sizes (per-block DiT/LLM weights), so fragmentation stays bounded.
    size_t prev_end = 0;
    for (const auto & entry : ctx->by_offset) {
        if (entry.first >= prev_end + size) {
            *offset = prev_end;
            return true;
        }
        prev_end = entry.first + entry.second->size;
    }
    if (ctx->cache_capacity >= prev_end + size) {
        *offset = prev_end;
        return true;
    }
    return false;
}

// The LRU entry that may be evicted: the oldest one that is not pinned (the current
// consumer's group). ctx->mutex is held.
static std::list<struct ggml_weight_tier_context::cache_entry>::iterator
ggml_backend_weight_tier_find_evictable(struct ggml_weight_tier_context * ctx) {
    for (auto it = ctx->lru.rbegin(); it != ctx->lru.rend(); ++it) {
        if (ctx->pinned.count(it->tensor) == 0) {
            return std::prev(it.base());
        }
    }
    return ctx->lru.end();
}

// B4: block until every in-flight upload has landed. The single done event is re-recorded
// after each copy on the same copy stream, so synchronizing on it covers all of them.
static void ggml_backend_weight_tier_drain(struct ggml_weight_tier_context * ctx) {
    if (ctx->inflight == 0) {
        return;
    }
    if (ctx->copy_done_event != NULL) {
        ggml_backend_event_synchronize(ctx->copy_done_event);
    }
    ctx->inflight = 0;
    ctx->inflight_tensors.clear();
}

static void ggml_backend_weight_tier_drop_entry(
        struct ggml_weight_tier_context * ctx, std::list<struct ggml_weight_tier_context::cache_entry>::iterator it,
        bool prefetch = false) {
    // No write-back: weights are read-only after load, so the home-tier copy (host pool or
    // disk) stays authoritative. Eviction is just dropping the pool copy.
    // A slot whose upload is still in flight cannot be handed to another tensor yet --
    // unless the caller is only prefetching on the same in-order copy stream: there the new
    // upload is already ordered after both the old upload and the previous compute graph
    // (copy_wait_event), and the consumer waits on copy_done_event. Waiting here would just
    // serialize the CPU behind the copy stream it is trying to keep busy.
    if (!prefetch) {
        ggml_backend_weight_tier_drain(ctx);
    }
    struct ggml_tensor * tensor = it->tensor;
    tensor->data = it->home_data;
    tensor->buffer = it->home_buffer;
    ctx->cache_used -= it->size;
    ctx->by_offset.erase(it->offset);
    ctx->resident.erase(tensor);
    ctx->lru.erase(it);
    ctx->evictions++;
}

static bool ggml_backend_weight_tier_ensure_pool(
        struct ggml_weight_tier_context * ctx, size_t size) {
    if (ctx->cache_buffer != NULL) {
        if (ctx->cache_capacity >= size) {
            return true;
        }
        GGML_LOG_ERROR("%s: cache pool (%zu bytes) is smaller than the %zu bytes needed\n",
            __func__, ctx->cache_capacity, size);
        return false;
    }
    // The pool is everything admission did not consume, i.e. at least cache_reserve.
    const size_t capacity = ctx->vram_limit - ctx->vram_used;
    if (capacity < size) {
        GGML_LOG_ERROR("%s: no cache capacity for %zu bytes (vram_limit %zu, tier0 %zu bytes)\n",
            __func__, size, ctx->vram_limit, ctx->vram_used);
        return false;
    }
    ctx->cache_buffer = ggml_backend_buft_alloc_buffer(ctx->vram_buft, capacity);
    if (ctx->cache_buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate weight cache pool of %zu bytes\n",
            __func__, capacity);
        return false;
    }
    // The pool holds weight copies only. CUDA's MMQ picks its constant-weight path by
    // buffer usage (mmq_few_is_constant / ggml-cuda.cu), so an unmarked pool would make a
    // paged-in weight take a different kernel branch than the same weight in a regular
    // weight buffer (observed as a ~20% numeric deviation on the first consumer).
    ggml_backend_buffer_set_usage(ctx->cache_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ctx->cache_base = (char *)ggml_backend_buffer_get_base(ctx->cache_buffer);
    ctx->cache_capacity = capacity;
    return true;
}

// B5: 磁盘文件的登记与映射。文件按路径去重(同一份 spill 文件只映射一次)。
// ctx->mutex is held.
static size_t ggml_backend_weight_tier_disk_file_id(
        struct ggml_weight_tier_context * ctx, const std::string & path) {
    auto it = ctx->disk_file_ids.find(path);
    if (it != ctx->disk_file_ids.end()) {
        return it->second;
    }
    const size_t id = ctx->disk_files.size();
    ctx->disk_files.push_back(ggml_weight_tier_context::disk_file());
    ctx->disk_files[id].path = path;
    ctx->disk_file_ids[path] = id;
    return id;
}

// 打开 + mmap(只读)。文件在映射之后又变大了就重映射(宿主边写边追加的情形);
// need_end > 0 时顺带校验 [0, need_end) 在文件里。
// ctx->mutex is held.
static bool ggml_backend_weight_tier_map_disk_file(
        struct ggml_weight_tier_context * ctx, size_t id, size_t need_end) {
    if (id >= ctx->disk_files.size()) {
        return false;
    }
    struct ggml_weight_tier_context::disk_file & file = ctx->disk_files[id];
#ifndef _WIN32
    if (file.fd < 0) {
        file.fd = open(file.path.c_str(), O_RDONLY);
        if (file.fd < 0) {
            GGML_LOG_ERROR("%s: failed to open '%s'\n", __func__, file.path.c_str());
            return false;
        }
    }
    struct stat st;
    if (fstat(file.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        GGML_LOG_ERROR("%s: '%s' is not a readable regular file\n", __func__, file.path.c_str());
        return false;
    }
    const size_t size = (size_t)st.st_size;
#else
    if (file.h_file == INVALID_HANDLE_VALUE) {
        // 路径是 UTF-8 ⇒ 转 UTF-16 再开；共享读写：宿主可能边写边追加(装载期重映射要看到新长度)
        const int wn = MultiByteToWideChar(CP_UTF8, 0, file.path.c_str(), -1, NULL, 0);
        std::wstring w(wn > 1 ? (size_t)wn - 1 : 0, L'\0');
        if (wn > 1) MultiByteToWideChar(CP_UTF8, 0, file.path.c_str(), -1, &w[0], wn);
        file.h_file = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, NULL);
        if (file.h_file == INVALID_HANDLE_VALUE) {
            GGML_LOG_ERROR("%s: failed to open '%s'\n", __func__, file.path.c_str());
            return false;
        }
    }
    LARGE_INTEGER li;
    if (!GetFileSizeEx(file.h_file, &li) || li.QuadPart <= 0) {
        GGML_LOG_ERROR("%s: '%s' is not a readable regular file\n", __func__, file.path.c_str());
        return false;
    }
    const size_t size = (size_t)li.QuadPart;
#endif
    if (file.map == NULL || file.size != size) {
        if (file.map != NULL && file.home_buffer != NULL) {
            GGML_LOG_ERROR("%s: cannot remap in-use tier2 file '%s' (%zu -> %zu bytes)\n",
                __func__, file.path.c_str(), file.size, size);
            return false;
        }
        if (file.map != NULL) {
#ifndef _WIN32
            munmap(file.map, file.size);
#else
            UnmapViewOfFile(file.map);
            if (file.h_map != NULL) {
                CloseHandle(file.h_map);
                file.h_map = NULL;
            }
#endif
            file.map = NULL;
            file.size = 0;
        }
#ifndef _WIN32
        void * map = mmap(NULL, size, PROT_READ, MAP_PRIVATE, file.fd, 0);
        if (map == MAP_FAILED) {
            GGML_LOG_ERROR("%s: failed to mmap '%s' (%zu bytes)\n", __func__,
                file.path.c_str(), size);
            return false;
        }
#else
        // 整份文件从偏移 0 映射 ⇒ 无分配粒度对齐问题
        const uint64_t bytes = size;
        file.h_map = CreateFileMappingW(file.h_file, NULL, PAGE_READONLY,
            (DWORD)(bytes >> 32), (DWORD)(bytes & 0xffffffffu), NULL);
        if (file.h_map == NULL) {
            GGML_LOG_ERROR("%s: failed to create mapping for '%s' (%zu bytes)\n", __func__,
                file.path.c_str(), size);
            return false;
        }
        void * map = MapViewOfFile(file.h_map, FILE_MAP_READ, 0, 0, (SIZE_T)size);
        if (map == NULL) {
            GGML_LOG_ERROR("%s: failed to map view of '%s' (%zu bytes)\n", __func__,
                file.path.c_str(), size);
            return false;
        }
#endif
#ifdef MADV_RANDOM
        // Tensor reads are random relative to the file; readahead would waste page cache.
        madvise(map, size, MADV_RANDOM);
#endif
        file.map = map;
        file.size = size;
    }
    if (need_end > file.size) {
        GGML_LOG_ERROR("%s: '%s' is too short (%zu bytes, need %zu)\n", __func__,
            file.path.c_str(), file.size, need_end);
        return false;
    }
    return true;
}

// Resolve the authoritative tier2 bytes and expose the whole mapped file as a host
// weight buffer. A tier cache can hold only a subset of a graph's working set. Tier1
// falls back to its home host buffer when it is evicted; without this CPU-backed view
// an evicted tier2 tensor would have NULL data and the scheduler would allocate garbage.
// ctx->mutex is held.
static enum ggml_status ggml_backend_weight_tier_resolve_disk(
        struct ggml_weight_tier_context * ctx, struct ggml_tensor * tensor,
        const struct ggml_weight_tier_info * info, size_t * file_id,
        void ** data, ggml_backend_buffer_t * home_buffer) {
    const size_t nbytes = ggml_nbytes(tensor);
    if (ctx->blobs.find(tensor) != ctx->blobs.end()) {
        const struct ggml_weight_tier_context::disk_blob & blob = ctx->blobs[tensor];
        const size_t id = ggml_backend_weight_tier_disk_file_id(ctx, blob.path);
        if (!ggml_backend_weight_tier_map_disk_file(ctx, id, blob.offset + nbytes)) {
            GGML_LOG_ERROR("%s: cannot map tier2 blob file '%s' for tensor %s\n",
                __func__, blob.path.c_str(), tensor->name);
            return GGML_STATUS_FAILED;
        }
        struct ggml_weight_tier_context::disk_file & file = ctx->disk_files[id];
        if (file.home_buffer == NULL) {
            file.home_buffer = ggml_backend_cpu_buffer_from_ptr(file.map, file.size);
            if (file.home_buffer == NULL) {
                GGML_LOG_ERROR("%s: cannot create host view of '%s'\n", __func__, file.path.c_str());
                return GGML_STATUS_FAILED;
            }
            ggml_backend_buffer_set_usage(file.home_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        *file_id = id;
        *data = (char *)file.map + blob.offset;
        *home_buffer = file.home_buffer;
        return GGML_STATUS_SUCCESS;
    }

    if (ctx->primary_disk_file == SIZE_MAX) {
        GGML_LOG_ERROR("%s: tensor %s is tier2 but no disk file was set\n", __func__, tensor->name);
        return GGML_STATUS_FAILED;
    }
    const size_t id = ctx->primary_disk_file;
    if (!ggml_backend_weight_tier_map_disk_file(ctx, id, info->disk_offset + nbytes)) {
        return GGML_STATUS_FAILED;
    }
    struct ggml_weight_tier_context::disk_file & file = ctx->disk_files[id];
    if (info->disk_offset > file.size || nbytes > file.size - info->disk_offset) {
        GGML_LOG_ERROR("%s: tensor %s disk range [%zu, %zu) exceeds mapped file (%zu bytes)\n",
            __func__, tensor->name, info->disk_offset, info->disk_offset + nbytes, file.size);
        return GGML_STATUS_FAILED;
    }
    if (file.home_buffer == NULL) {
        file.home_buffer = ggml_backend_cpu_buffer_from_ptr(file.map, file.size);
        if (file.home_buffer == NULL) {
            GGML_LOG_ERROR("%s: cannot create host view of tier2 disk file\n", __func__);
            return GGML_STATUS_FAILED;
        }
        ggml_backend_buffer_set_usage(file.home_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    *file_id = id;
    *data = (char *)file.map + info->disk_offset;
    *home_buffer = file.home_buffer;
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_backend_weight_tier_copy_in(
        struct ggml_weight_tier_context * ctx, struct ggml_tensor * tensor,
        const struct ggml_weight_tier_info * info, size_t offset) {
    const void * src = NULL;
    size_t disk_file_id = SIZE_MAX;
    ggml_backend_buffer_t unused_home = NULL;
    if (info->tier == GGML_WEIGHT_TIER_1_HOST) {
        src = tensor->data; // home copy in the host pool, still intact here
    } else {
        const enum ggml_status status = ggml_backend_weight_tier_resolve_disk(
            ctx, tensor, info, &disk_file_id, const_cast<void **>(&src), &unused_home);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
        ctx->disk_reads++;
    }

    // Copy through the real tensor so the backing backend dispatches the copy (CUDA H2D).
    struct ggml_tensor tmp = *tensor;
    tmp.buffer = ctx->cache_buffer;
    tmp.data = ctx->cache_base + offset;
    tmp.view_src = NULL;
    ggml_backend_tensor_set(&tmp, src, 0, ggml_nbytes(tensor));
    return GGML_STATUS_SUCCESS;
}

// B4: upload a tier1 tensor into its pool slot on the copy stream without waiting.
// Returns false when the async path is not available (caller falls back to copy_in).
// ctx->mutex is held.
static bool ggml_backend_weight_tier_copy_in_async(
        struct ggml_weight_tier_context * ctx, struct ggml_tensor * tensor,
        const struct ggml_weight_tier_info * info, size_t offset) {
    if (info->tier != GGML_WEIGHT_TIER_1_HOST) {
        return false; // tier2 has no host buffer to copy from; synchronous copy-in
    }
    if (ctx->async_backend == NULL) {
        ggml_backend_dev_t dev = ctx->vram_buft != NULL ? ctx->vram_buft->device : NULL;
        if (dev == NULL) {
            return false;
        }
        ctx->async_backend = ggml_backend_dev_init(dev, NULL);
        if (ctx->async_backend == NULL) {
            return false;
        }
        ctx->owns_async_backend = true;
    }
    ggml_backend_t backend = ctx->async_backend;
    if (backend->iface.cpy_host_weight_async == NULL || backend->device == NULL ||
            backend->device->iface.event_new == NULL) {
        return false;
    }
    ggml_backend_buffer_t src_buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    ggml_backend_buffer_t dst_buf = ctx->cache_buffer;
    if (src_buf == NULL || !ggml_backend_buffer_is_host(src_buf) ||
            dst_buf == NULL || dst_buf->buft != ctx->vram_buft) {
        return false;
    }
    if (ctx->copy_wait_event == NULL) {
        ctx->copy_wait_event = ggml_backend_event_new(backend->device);
        ctx->copy_done_event = ggml_backend_event_new(backend->device);
        if (ctx->copy_wait_event == NULL || ctx->copy_done_event == NULL) {
            return false;
        }
    }

    struct ggml_tensor tmp = *tensor;
    tmp.buffer = ctx->cache_buffer;
    tmp.data = ctx->cache_base + offset;
    tmp.view_src = NULL;
    backend->iface.cpy_host_weight_async(backend, tensor, &tmp, ctx->copy_wait_event, ctx->copy_done_event);
    ctx->async_copies++;
    ctx->inflight++;
    ctx->inflight_tensors.insert(tensor);
    return true;
}

static ggml_backend_buffer_t ggml_backend_weight_tier_alloc_buffer_n_impl(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors,
        bool atomic_group) {
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    std::lock_guard<std::mutex> lock(ctx->mutex);

    if (n_tensors < 0 || (n_tensors > 0 && tensors == NULL)) {
        GGML_LOG_ERROR("%s: invalid tensor list\n", __func__);
        return NULL;
    }
    if ((ctx->vram_limit > 0 && ctx->vram_buft == NULL) ||
        (ctx->host_limit > 0 && ctx->host_buft == NULL)) {
        GGML_LOG_ERROR("%s: missing backing buffer type for a bounded tier\n", __func__);
        return NULL;
    }

    struct admission {
        struct ggml_tensor * tensor;
        enum ggml_weight_tier tier;
        size_t size;
        size_t disk_offset;
    };

    std::vector<struct admission> admissions;
    admissions.reserve(n_tensors);
    size_t vram_size = 0;
    size_t host_size = 0;
    size_t disk_size = 0;
    size_t total_vram = 0;
    size_t total_host = 0;

    for (int i = 0; i < n_tensors; i++) {
        struct ggml_tensor * tensor = tensors[i];
        if (tensor == NULL || tensor->data != NULL || tensor->view_src != NULL ||
            tensor->buffer != NULL) {
            GGML_LOG_ERROR("%s: tensor %d is invalid or already initialized\n", __func__, i);
            return NULL;
        }
        if (ctx->infos.find(tensor) != ctx->infos.end()) {
            GGML_LOG_ERROR("%s: tensor %s is already registered\n", __func__, tensor->name);
            return NULL;
        }

        const size_t vram_tensor_size = ggml_backend_weight_tier_padded_size(ctx->vram_buft, tensor);
        const size_t host_tensor_size = ggml_backend_weight_tier_padded_size(ctx->host_buft, tensor);
        if (atomic_group) {
            // whole group in one tier (S-71 B6): a block group must not be split across
            // tiers, otherwise the part on the host is staged by the scheduler into a
            // non-WEIGHTS buffer and the CUDA MMQ path takes another branch (the numbers
            // stop matching the resident path).
            total_vram += vram_tensor_size;
            total_host += host_tensor_size;
        } else if (ctx->vram_used + vram_size + vram_tensor_size <=
                ggml_backend_weight_tier_vram_budget(ctx)) {
            vram_size += vram_tensor_size;
            admissions.push_back({ tensor, GGML_WEIGHT_TIER_0_VRAM, vram_tensor_size, SIZE_MAX });
        } else if (ctx->host_used + host_size + host_tensor_size <= ctx->host_limit) {
            host_size += host_tensor_size;
            admissions.push_back({ tensor, GGML_WEIGHT_TIER_1_HOST, host_tensor_size, SIZE_MAX });
        } else {
            disk_size += ggml_nbytes(tensor);
            admissions.push_back({ tensor, GGML_WEIGHT_TIER_2_DISK, ggml_nbytes(tensor), SIZE_MAX });
        }
    }

    if (atomic_group) {
        // the decision is taken once for the whole group
        enum ggml_weight_tier tier = GGML_WEIGHT_TIER_2_DISK;
        if (ctx->vram_used + total_vram <= ggml_backend_weight_tier_vram_budget(ctx)) {
            tier = GGML_WEIGHT_TIER_0_VRAM;
            vram_size = total_vram;
        } else if (ctx->host_used + total_host <= ctx->host_limit) {
            tier = GGML_WEIGHT_TIER_1_HOST;
            host_size = total_host;
        } else {
            disk_size = 0;
            for (struct ggml_tensor ** t = tensors; t != tensors + n_tensors; t++) {
                disk_size += ggml_nbytes(*t);
            }
        }
        for (int i = 0; i < n_tensors; i++) {
            struct ggml_tensor * tensor = tensors[i];
            const size_t vram_tensor_size = ggml_backend_weight_tier_padded_size(ctx->vram_buft, tensor);
            const size_t host_tensor_size = ggml_backend_weight_tier_padded_size(ctx->host_buft, tensor);
            switch (tier) {
                case GGML_WEIGHT_TIER_0_VRAM:
                    admissions.push_back({ tensor, GGML_WEIGHT_TIER_0_VRAM, vram_tensor_size, SIZE_MAX });
                    break;
                case GGML_WEIGHT_TIER_1_HOST:
                    admissions.push_back({ tensor, GGML_WEIGHT_TIER_1_HOST, host_tensor_size, SIZE_MAX });
                    break;
                default:
                    admissions.push_back({ tensor, GGML_WEIGHT_TIER_2_DISK, ggml_nbytes(tensor), SIZE_MAX });
                    break;
            }
        }
    }

    for (struct admission & admission : admissions) {
        auto it = ctx->pending_disk_offsets.find(admission.tensor);
        if (it != ctx->pending_disk_offsets.end()) {
            admission.disk_offset = it->second;
        }
        // B5: 宿主报过的 spill 文件落点。落在 tier2 就用它;落在 tier0/tier1 就丢掉
        // (那份字节不权威,权威份在显存 / 主机池里)。
        auto bit = ctx->pending_disk_blobs.find(admission.tensor);
        if (bit != ctx->pending_disk_blobs.end()) {
            if (admission.tier == GGML_WEIGHT_TIER_2_DISK) {
                admission.disk_offset = bit->second.offset;
                ctx->blobs[admission.tensor] = bit->second;
            }
            ctx->pending_disk_blobs.erase(bit);
        }
    }

    ggml_backend_buffer_t vram_buffer = NULL;
    ggml_backend_buffer_t host_buffer = NULL;
    if (vram_size > 0) {
        vram_buffer = ggml_backend_buft_alloc_buffer(ctx->vram_buft, vram_size);
        if (vram_buffer == NULL) {
            GGML_LOG_ERROR("%s: failed to allocate tier0 pool of %zu bytes\n", __func__, vram_size);
            return NULL;
        }
    }
    if (host_size > 0) {
        host_buffer = ggml_backend_buft_alloc_buffer(ctx->host_buft, host_size);
        if (host_buffer == NULL) {
            GGML_LOG_ERROR("%s: failed to allocate tier1 pool of %zu bytes\n", __func__, host_size);
            if (vram_buffer != NULL) {
                ggml_backend_buffer_free(vram_buffer);
            }
            return NULL;
        }
    }

    struct ggml_tallocr vram_alloc;
    struct ggml_tallocr host_alloc;
    if (vram_buffer != NULL) {
        vram_alloc = ggml_tallocr_new(vram_buffer);
    }
    if (host_buffer != NULL) {
        host_alloc = ggml_tallocr_new(host_buffer);
    }

    std::vector<struct ggml_weight_tier_info> infos;
    infos.reserve(admissions.size());
    bool failed = false;
    for (struct admission & admission : admissions) {
        struct ggml_weight_tier_info info = {};
        if (admission.tier == GGML_WEIGHT_TIER_0_VRAM) {
            enum ggml_status status = ggml_tallocr_alloc(&vram_alloc, admission.tensor);
            if (status != GGML_STATUS_SUCCESS) {
                GGML_LOG_ERROR("%s: failed to allocate tier0 tensor %s\n", __func__, admission.tensor->name);
                failed = true;
                break;
            }
            void * base = ggml_backend_buffer_get_base(vram_buffer);
            const size_t tier_offset = (char *)admission.tensor->data - (char *)base;
            ggml_backend_weight_tier_fill_info(&info, admission.tensor, admission.tier,
                                               tier_offset, admission.disk_offset, admission.size);
        } else if (admission.tier == GGML_WEIGHT_TIER_1_HOST) {
            enum ggml_status status = ggml_tallocr_alloc(&host_alloc, admission.tensor);
            if (status != GGML_STATUS_SUCCESS) {
                GGML_LOG_ERROR("%s: failed to allocate tier1 tensor %s\n", __func__, admission.tensor->name);
                failed = true;
                break;
            }
            void * base = ggml_backend_buffer_get_base(host_buffer);
            const size_t tier_offset = (char *)admission.tensor->data - (char *)base;
            ggml_backend_weight_tier_fill_info(&info, admission.tensor, admission.tier,
                                               tier_offset, admission.disk_offset, admission.size);
        } else {
            ggml_backend_weight_tier_fill_info(&info, admission.tensor, admission.tier,
                                               SIZE_MAX, admission.disk_offset, admission.size);
        }
        infos.push_back(info);
    }

    if (failed) {
        if (vram_buffer != NULL) {
            ggml_backend_buffer_free(vram_buffer);
        }
        if (host_buffer != NULL) {
            ggml_backend_buffer_free(host_buffer);
        }
        return NULL;
    }

    for (size_t i = 0; i < infos.size(); i++) {
        struct ggml_tensor * tensor = admissions[i].tensor;
        if (!ggml_backend_weight_tier_insert_info(ctx, tensor, &infos[i])) {
            GGML_LOG_ERROR("%s: duplicate registration for tensor %s\n", __func__, tensor->name);
            continue;
        }
        ctx->pending_disk_offsets.erase(tensor);
        ggml_backend_weight_tier_notify(ctx, tensor, &infos[i]);
    }
    ctx->vram_used += vram_size;
    ctx->host_used += host_size;
    ctx->disk_used += disk_size;
    GGML_LOG_INFO("%s: admitted %d tensors (vram %zu/%zu, host %zu/%zu, disk %zu bytes)\n",
        __func__, n_tensors, ctx->vram_used, ctx->vram_limit, ctx->host_used,
        ctx->host_limit, disk_size);

    ggml_backend_buffer_t buffers[2] = { vram_buffer, host_buffer };
    int n_buffers = (vram_buffer != NULL) + (host_buffer != NULL);
    if (n_buffers == 1) {
        // Only one pool exists: it may be the host pool alone (tier0 budget 0, everything
        // is tier1/tier2) -- return whichever was allocated.
        return vram_buffer != NULL ? vram_buffer : host_buffer;
    }
    if (n_buffers == 2) {
        return ggml_backend_multi_buffer_alloc_buffer(buffers, n_buffers);
    }
    return ggml_backend_buffer_init(buft, {}, NULL, 0);
}

static ggml_backend_buffer_t ggml_backend_weight_tier_alloc_buffer_n(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    return ggml_backend_weight_tier_alloc_buffer_n_impl(buft, tensors, n_tensors, false);
}

// S-71 B6:admit a whole block group into one tier (tier0 if the group fits in the vram
// budget, else tier1, else tier2). Never splits a group across tiers.
ggml_backend_buffer_t ggml_backend_weight_tier_alloc_buffer_n_atomic(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    return ggml_backend_weight_tier_alloc_buffer_n_impl(buft, tensors, n_tensors, true);
}

static bool ggml_backend_weight_tier_is_host(ggml_backend_buffer_type_t buft) {
    return false;

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_weight_tier_buffer_type(
        const struct ggml_weight_tier_params * params) {
    if (params == NULL || (params->vram_limit > 0 && params->vram_buft == NULL) ||
        (params->host_limit > 0 && params->host_buft == NULL)) {
        GGML_LOG_ERROR("%s: invalid weight tier parameters\n", __func__);
        return NULL;
    }

    auto * context = new ggml_weight_tier_context();
    context->vram_buft = params->vram_buft;
    context->host_buft = params->host_buft;
    context->vram_limit = params->vram_limit;
    context->host_limit = params->host_limit;
    context->cache_reserve = params->cache_reserve;
    context->on_tensor_assigned = params->on_tensor_assigned;
    context->user_data = params->user_data;
    context->async_backend = params->async_backend;

    auto * buft = new ggml_backend_buffer_type();
    *buft = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_weight_tier_get_name,
            /* .alloc_buffer        = */ ggml_backend_weight_tier_alloc_buffer,
            /* .alloc_buffer_n      = */ ggml_backend_weight_tier_alloc_buffer_n,
            /* .get_alignment       = */ ggml_backend_weight_tier_get_alignment,
            /* .get_max_size        = */ NULL, // overflow falls to the next tier
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_weight_tier_is_host,
        },
        /* .device  = */ params->vram_buft != NULL ? params->vram_buft->device : NULL,
        /* .context = */ context,
    };
    return buft;
}

bool ggml_backend_weight_tier_set_disk_offset(
        ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor, size_t disk_offset) {
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->infos.find(tensor) != ctx->infos.end()) {
        return false;
    }
    ctx->pending_disk_offsets[tensor] = disk_offset;
    return true;
}

enum ggml_status ggml_backend_weight_tier_register_tensor(
        ggml_backend_buffer_type_t buft, struct ggml_tensor * tensor, size_t disk_offset) {
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    std::lock_guard<std::mutex> lock(ctx->mutex);

    if (tensor == NULL || tensor->data != NULL || tensor->view_src != NULL ||
        tensor->buffer != NULL) {
        GGML_LOG_ERROR("%s: tensor is invalid or already initialized\n", __func__);
        return GGML_STATUS_FAILED;
    }
    if (ctx->infos.find(tensor) != ctx->infos.end()) {
        GGML_LOG_ERROR("%s: tensor %s is already registered\n", __func__, tensor->name);
        return GGML_STATUS_FAILED;
    }

    const size_t vram_tensor_size = ggml_backend_weight_tier_padded_size(ctx->vram_buft, tensor);
    const size_t host_tensor_size = ggml_backend_weight_tier_padded_size(ctx->host_buft, tensor);

    enum ggml_weight_tier tier;
    ggml_backend_buffer_type_t backing_buft = NULL;
    ggml_backend_buffer_t backing = NULL;
    size_t backing_size = 0;
    if (ctx->vram_used + vram_tensor_size <= ggml_backend_weight_tier_vram_budget(ctx)) {
        tier = GGML_WEIGHT_TIER_0_VRAM;
        backing_buft = ctx->vram_buft;
        backing_size = vram_tensor_size;
    } else if (ctx->host_used + host_tensor_size <= ctx->host_limit) {
        tier = GGML_WEIGHT_TIER_1_HOST;
        backing_buft = ctx->host_buft;
        backing_size = host_tensor_size;
    } else {
        tier = GGML_WEIGHT_TIER_2_DISK;
        ctx->disk_used += ggml_nbytes(tensor);
    }

    struct ggml_weight_tier_info info = {};
    if (tier != GGML_WEIGHT_TIER_2_DISK) {
        backing = ggml_backend_buft_alloc_buffer(backing_buft, backing_size);
        if (backing == NULL) {
            GGML_LOG_ERROR("%s: failed to allocate tier backing buffer of %zu bytes\n",
                __func__, backing_size);
            return GGML_STATUS_ALLOC_FAILED;
        }
        struct ggml_tallocr alloc = ggml_tallocr_new(backing);
        enum ggml_status status = ggml_tallocr_alloc(&alloc, tensor);
        if (status != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(backing);
            return status;
        }
        void * base = ggml_backend_buffer_get_base(backing);
        const size_t tier_offset = (char *)tensor->data - (char *)base;
        ggml_backend_weight_tier_fill_info(&info, tensor, tier, tier_offset,
                                           disk_offset, backing_size);
        ctx->infos.emplace(tensor, info);
        if (tier == GGML_WEIGHT_TIER_0_VRAM) {
            ctx->vram_used += backing_size;
        } else {
            ctx->host_used += backing_size;
        }
        ggml_backend_weight_tier_notify(ctx, tensor, &info);
        return GGML_STATUS_SUCCESS;
    }

    ggml_backend_weight_tier_fill_info(&info, tensor, tier, SIZE_MAX, disk_offset,
                                       ggml_nbytes(tensor));
    // B5: 宿主报过的 spill 文件落点(注册前挂起的)。
    {
        auto bit = ctx->pending_disk_blobs.find(tensor);
        if (bit != ctx->pending_disk_blobs.end()) {
            if (tier == GGML_WEIGHT_TIER_2_DISK) {
                info.disk_offset = bit->second.offset;
                ctx->blobs[tensor] = bit->second;
            }
            ctx->pending_disk_blobs.erase(bit);
        }
    }
    ctx->infos.emplace(tensor, info);
    ggml_backend_weight_tier_notify(ctx, tensor, &info);
    return GGML_STATUS_SUCCESS;
}

bool ggml_backend_weight_tier_get_info(
        ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor,
        struct ggml_weight_tier_info * info) {
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    std::lock_guard<std::mutex> lock(ctx->mutex);
    auto it = ctx->infos.find(tensor);
    if (it == ctx->infos.end() || info == NULL) {
        return false;
    }
    *info = it->second;
    return true;
}

bool ggml_backend_weight_tier_set_disk_path(
        ggml_backend_buffer_type_t buft, const char * path) {
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    std::lock_guard<std::mutex> lock(ctx->mutex);

    if (path == NULL || path[0] == '\0') {
        GGML_LOG_ERROR("%s: empty disk path\n", __func__);
        return false;
    }

    const size_t id = ggml_backend_weight_tier_disk_file_id(ctx, path);
    if (!ggml_backend_weight_tier_map_disk_file(ctx, id, 0)) {
        return false;
    }
    ctx->primary_disk_file = id;
    GGML_LOG_INFO("%s: tier2 disk layer mapped '%s' (%zu bytes)\n",
        __func__, path, ctx->disk_files[id].size);
    return true;
}

// B5: 宿主写入的磁盘 spill 文件。宿主把某张张量的原始字节(type + 数据)写进
//   自己的文件,再把 (path, offset, size) 报给池;换入时池从那份文件回填
//   (mmap + 缺页流式,语义与旧的 GGUF mmap 一致)。
//
//   可以在注册前调用(挂起,注册时按落点填进 info),也可以在注册后调用
//   (改一张已经落在 tier2 的张量的落点)。size 必须等于张量的字节数
//   (ggml_nbytes),这样换入时的拷贝长度与落盘时写出的字节完全一致 ⇒ 逐位不变。
//
//   文件本身不在这里打开:宿主可能边写边追加(装载期),映射推迟到第一次换入
//   (前向之前),那时文件已经是最终大小。
bool ggml_backend_weight_tier_set_disk_blob(
        ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor,
        const char * path, size_t offset, size_t size) {
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    std::lock_guard<std::mutex> lock(ctx->mutex);

    if (tensor == NULL || path == NULL || path[0] == '\0') {
        GGML_LOG_ERROR("%s: invalid tensor or path\n", __func__);
        return false;
    }
    const size_t nbytes = ggml_nbytes(tensor);
    if (size != nbytes) {
        GGML_LOG_ERROR("%s: tensor %s blob size %zu does not match the tensor size %zu\n",
            __func__, tensor->name, size, nbytes);
        return false;
    }

    struct ggml_weight_tier_context::disk_blob blob;
    blob.path   = path;
    blob.offset = offset;
    blob.size   = size;

    auto it = ctx->infos.find(tensor);
    if (it == ctx->infos.end()) {
        // 还没注册:先挂着,注册时按落点填进 info。
        ctx->pending_disk_blobs[tensor] = blob;
        return true;
    }
    if (it->second.tier != GGML_WEIGHT_TIER_2_DISK) {
        GGML_LOG_ERROR("%s: tensor %s is not a tier2 tensor (tier %d)\n",
            __func__, tensor->name, (int)it->second.tier);
        return false;
    }
    ctx->blobs[tensor] = blob;
    it->second.disk_offset = offset;
    it->second.size = size;
    return true;
}

// Shared by ensure_resident (async = false) and the B4 async entry points (async = true,
// ctx->mutex held by the caller). Async falls back to the synchronous copy when the copy
// stream path is unavailable (tier2, CPU vram_buft, backend without cpy_host_weight_async).
static enum ggml_status ggml_backend_weight_tier_ensure_resident_impl(
        struct ggml_weight_tier_context * ctx, struct ggml_tensor * tensor, bool async, bool prefetch = false) {
    if (tensor == NULL) {
        return GGML_STATUS_FAILED;
    }
    auto info_it = ctx->infos.find(tensor);
    if (info_it == ctx->infos.end()) {
        GGML_LOG_ERROR("%s: tensor %s was not registered\n", __func__, tensor->name);
        return GGML_STATUS_FAILED;
    }
    const struct ggml_weight_tier_info & info = info_it->second;
    if (info.tier == GGML_WEIGHT_TIER_0_VRAM) {
        return GGML_STATUS_SUCCESS; // permanent tier0 resident, nothing to do
    }

    auto rit = ctx->resident.find(tensor);
    if (rit != ctx->resident.end()) {
        ctx->lru.splice(ctx->lru.begin(), ctx->lru, rit->second);
        ctx->cache_hits++;
        return GGML_STATUS_SUCCESS;
    }

    // Runtime copies always occupy the backing backend's padded allocation size. Tier2's
    // authoritative bytes are exact, but cache slots must preserve backend alignment: the
    // next resident tensor starts after this slot, and CUDA kernels assume aligned data.
    const size_t slot = ggml_backend_weight_tier_padded_size(ctx->vram_buft, tensor);
    if (!ggml_backend_weight_tier_ensure_pool(ctx, slot)) {
        return GGML_STATUS_ALLOC_FAILED;
    }

    size_t offset = 0;
    while (!ggml_backend_weight_tier_cache_alloc(ctx, slot, &offset)) {
        auto victim = ggml_backend_weight_tier_find_evictable(ctx);
        if (victim == ctx->lru.end()) {
            GGML_LOG_ERROR("%s: cache pool (%zu bytes) cannot fit %s (%zu bytes) without evicting a pinned group\n",
                __func__, ctx->cache_capacity, tensor->name, slot);
            return GGML_STATUS_ALLOC_FAILED;
        }
        ggml_backend_weight_tier_drop_entry(ctx, victim, prefetch);
    }

    // Capture the home pointers before they are replaced by the pool copy. Tier2's home
    // is its mmap-backed CPU view, so eviction remains a valid host weight just like tier1.
    void * home_data = NULL;
    ggml_backend_buffer_t home_buffer = NULL;
    size_t disk_file_id = SIZE_MAX;
    if (info.tier == GGML_WEIGHT_TIER_1_HOST) {
        home_data = tensor->data;
        home_buffer = tensor->buffer;
    } else {
        const enum ggml_status resolve_status = ggml_backend_weight_tier_resolve_disk(
            ctx, tensor, &info, &disk_file_id, &home_data, &home_buffer);
        if (resolve_status != GGML_STATUS_SUCCESS) {
            return resolve_status;
        }
    }

    enum ggml_status status;
    if (async && ggml_backend_weight_tier_copy_in_async(ctx, tensor, &info, offset)) {
        status = GGML_STATUS_SUCCESS;
    } else {
        status = ggml_backend_weight_tier_copy_in(ctx, tensor, &info, offset);
    }
    if (status != GGML_STATUS_SUCCESS) {
        return status;
    }

    // The quantized-weight padding (the bytes between ggml_nbytes and the end of the
    // backend's allocation) must be zero, exactly like ggml_backend_cuda_buffer_init_tensor
    // does for a regular weight buffer: the CUDA MMQ kernels read whole 16 byte chunks and
    // therefore touch that padding. A cache pool slot is a bare buft_alloc_buffer (it never
    // goes through init_tensor) and is reused after an eviction, so its padding still holds
    // the previous occupant's bytes -> the kernel reads wrong values (observed: NVFP4 weights
    // paged in through the pool give a wrong result, while the same weights in a regular
    // weight buffer are bitwise correct). Zero [nbytes, slot) on the backend, ordered before
    // the consumer kernel (same stream as the copy when async).
    {
        const size_t nbytes = ggml_nbytes(tensor);
        // S-71 B6 debug switch: SEXTANT_TIER_NO_PADFIX=1 keeps the old behaviour (no
        // padding zeroing) so the fix can be A/B tested on the same binary.
        static const bool no_padfix = [] {
            const char * e = getenv("SEXTANT_TIER_NO_PADFIX");
            return e != NULL && e[0] == '1';
        }();
        if (slot > nbytes) {
            const size_t pad = slot - nbytes;
            const char * dump = getenv("SEXTANT_TIER_DUMP_NVFP4");
            if (dump && dump[0] == '1') {
                // what is in the padding of the slot right now? (before we zero it)
                std::vector<uint8_t> pad_bytes(pad, 0);
                struct ggml_tensor tmp_read = *tensor;
                tmp_read.buffer = ctx->cache_buffer;
                tmp_read.data   = ctx->cache_base + offset + nbytes;
                tmp_read.view_src = NULL;
                ggml_backend_tensor_get(&tmp_read, pad_bytes.data(), 0, pad);
                size_t nonzero = 0;
                for (size_t i = 0; i < pad; ++i) {
                    nonzero += pad_bytes[i] != 0 ? 1 : 0;
                }
                GGML_LOG_INFO("[tier-pad] %s nbytes=%zu slot=%zu pad=%zu nonzero_before=%zu first=%02x%02x%02x%02x\n",
                    tensor->name, nbytes, slot, pad, nonzero,
                    pad > 0 ? pad_bytes[0] : 0, pad > 1 ? pad_bytes[1] : 0,
                    pad > 2 ? pad_bytes[2] : 0, pad > 3 ? pad_bytes[3] : 0);
            }
            if (!no_padfix) {
                std::vector<uint8_t> zeros(pad, 0);
                struct ggml_tensor tmp_pad = *tensor;
                tmp_pad.buffer = ctx->cache_buffer;
                tmp_pad.data   = ctx->cache_base + offset + nbytes;
                tmp_pad.view_src = NULL;
                ggml_backend_tensor_set(&tmp_pad, zeros.data(), 0, pad);
            }
        }
    }

    tensor->data = ctx->cache_base + offset;
    tensor->buffer = ctx->cache_buffer;

    struct ggml_weight_tier_context::cache_entry entry = {
        /* .tensor      = */ tensor,
        /* .offset      = */ offset,
        /* .size        = */ slot,
        /* .home_data   = */ home_data,
        /* .home_buffer = */ home_buffer,
    };
    ctx->lru.push_front(entry);
    ctx->resident[tensor] = ctx->lru.begin();
    ctx->by_offset[offset] = ctx->lru.begin();
    ctx->cache_used += slot;
    ctx->cache_misses++;
    GGML_LOG_DEBUG("%s: cached %s (tier %d, %zu bytes at pool offset %zu)\n",
        __func__, tensor->name, (int)info.tier, slot, offset);
    return GGML_STATUS_SUCCESS;
}

enum ggml_status ggml_backend_weight_tier_ensure_resident(
        ggml_backend_buffer_type_t buft, struct ggml_tensor * tensor) {
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    std::lock_guard<std::mutex> lock(ctx->mutex);
    return ggml_backend_weight_tier_ensure_resident_impl(ctx, tensor, false);
}

enum ggml_status ggml_backend_weight_tier_ensure_resident_async(
        ggml_backend_buffer_type_t buft, struct ggml_tensor * tensor) {
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    std::lock_guard<std::mutex> lock(ctx->mutex);
    return ggml_backend_weight_tier_ensure_resident_impl(ctx, tensor, true);
}

enum ggml_status ggml_backend_weight_tier_ensure_resident_group_async(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    std::lock_guard<std::mutex> lock(ctx->mutex);
    for (int i = 0; i < n_tensors; i++) {
        enum ggml_status status = ggml_backend_weight_tier_ensure_resident_impl(ctx, tensors[i], true);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
    }
    return GGML_STATUS_SUCCESS;
}

// S-71 B6:pin the group the consumer is about to read. Pinned entries are not evictable, so
// the prefetch of the next group cannot overwrite the slots the running graph reads.
void ggml_backend_weight_tier_pin_group(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    std::lock_guard<std::mutex> lock(ctx->mutex);
    ctx->pinned.clear();
    for (int i = 0; i < n_tensors; i++) {
        if (tensors[i] != NULL) {
            ctx->pinned.insert(tensors[i]);
        }
    }
}

// S-71 B6:start the upload of the NEXT group without waiting for it. The copies run on the
// pool's copy stream, so they overlap with the graph the consumer is about to run (the same
// trick ggml-sched uses for host weights). Tensors that do not fit (every free slot is
// pinned) are left alone: the consumer's ensure call will pull them in.
//
// Unlike ensure_resident_group_async this never fails: a group that cannot be placed is
// simply not prefetched.
void ggml_backend_weight_tier_prefetch_group(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    std::lock_guard<std::mutex> lock(ctx->mutex);
    for (int i = 0; i < n_tensors; i++) {
        struct ggml_tensor * tensor = tensors[i];
        if (tensor == NULL) {
            continue;
        }
        auto info_it = ctx->infos.find(tensor);
        if (info_it == ctx->infos.end()) {
            continue; // not registered (tier0 / unknown): nothing to page in
        }
        if (info_it->second.tier == GGML_WEIGHT_TIER_0_VRAM) {
            continue; // permanent
        }
        if (ctx->resident.find(tensor) != ctx->resident.end()) {
            continue; // already in the pool
        }
        const enum ggml_status status = ggml_backend_weight_tier_ensure_resident_impl(ctx, tensor, true, true);
        if (status != GGML_STATUS_SUCCESS) {
            GGML_LOG_DEBUG("%s: prefetch of %s skipped (status %d)\n",
                __func__, tensor->name, (int)status);
        }
    }
}

// S-71 B6: the graph that owned the pinned group has finished (its compute is enqueued and
// the copy stream is ordered behind it) ⇒ release the pin so the next group can evict.
void ggml_backend_weight_tier_unpin(ggml_backend_buffer_type_t buft) {
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    std::lock_guard<std::mutex> lock(ctx->mutex);
    ctx->pinned.clear();
}

ggml_backend_event_t ggml_backend_weight_tier_get_event(ggml_backend_buffer_type_t buft) {
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    std::lock_guard<std::mutex> lock(ctx->mutex);
    return ctx->inflight > 0 ? ctx->copy_done_event : NULL;
}

void ggml_backend_weight_tier_wait(ggml_backend_buffer_type_t buft) {
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    std::lock_guard<std::mutex> lock(ctx->mutex);
    ggml_backend_weight_tier_drain(ctx);
}

void ggml_backend_weight_tier_wait_tensor(
        ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->inflight_tensors.count(tensor) > 0) {
        ggml_backend_weight_tier_drain(ctx);
    }
}

void ggml_backend_weight_tier_notify_graph_done(
        ggml_backend_buffer_type_t buft, ggml_backend_t compute_backend) {
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->copy_wait_event != NULL && compute_backend != NULL) {
        ggml_backend_event_record(ctx->copy_wait_event, compute_backend);
    }
}

bool ggml_backend_weight_tier_is_resident(
        ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    std::lock_guard<std::mutex> lock(ctx->mutex);
    auto it = ctx->infos.find(tensor);
    if (it == ctx->infos.end()) {
        return false;
    }
    if (it->second.tier == GGML_WEIGHT_TIER_0_VRAM) {
        return true;
    }
    return ctx->resident.find(tensor) != ctx->resident.end();
}

bool ggml_backend_weight_tier_evict(
        ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    std::lock_guard<std::mutex> lock(ctx->mutex);
    auto rit = ctx->resident.find(tensor);
    if (rit == ctx->resident.end()) {
        return false;
    }
    ggml_backend_weight_tier_drop_entry(ctx, rit->second);
    return true;
}

bool ggml_backend_weight_tier_get_stats(
        ggml_backend_buffer_type_t buft, struct ggml_weight_tier_stats * stats) {
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (stats == NULL) {
        return false;
    }
    *stats = {};
    stats->vram_used      = ctx->vram_used + ctx->cache_used;
    stats->vram_permanent = ctx->vram_used;
    stats->cache_used     = ctx->cache_used;
    stats->cache_capacity = ctx->cache_capacity;
    stats->vram_limit     = ctx->vram_limit;
    stats->host_used      = ctx->host_used;
    stats->host_limit     = ctx->host_limit;
    stats->disk_used      = ctx->disk_used;
    stats->cache_hits     = ctx->cache_hits;
    stats->cache_misses   = ctx->cache_misses;
    stats->evictions      = ctx->evictions;
    stats->disk_reads     = ctx->disk_reads;
    stats->async_copies    = ctx->async_copies;
    stats->inflight        = ctx->inflight;
    return true;
}

void ggml_backend_weight_tier_buffer_type_free(
        ggml_backend_buffer_type_t buft) {
    if (buft == NULL) {
        return;
    }
    struct ggml_weight_tier_context * ctx = ggml_backend_weight_tier_context(buft);
    ggml_backend_weight_tier_drain(ctx);
    if (ctx->cache_buffer != NULL) {
        ggml_backend_buffer_free(ctx->cache_buffer);
    }
    if (ctx->copy_wait_event != NULL) {
        ggml_backend_event_free(ctx->copy_wait_event);
    }
    if (ctx->copy_done_event != NULL) {
        ggml_backend_event_free(ctx->copy_done_event);
    }
    if (ctx->owns_async_backend && ctx->async_backend != NULL) {
        ggml_backend_free(ctx->async_backend);
    }
    // B5: 所有磁盘文件(旧 API 的那一份 + 宿主的 spill 文件)。
    for (struct ggml_weight_tier_context::disk_file & file : ctx->disk_files) {
        if (file.home_buffer != NULL) {
            ggml_backend_buffer_free(file.home_buffer);
            file.home_buffer = NULL;
        }
        if (file.map != NULL) {
#ifndef _WIN32
            munmap(file.map, file.size);
#else
            UnmapViewOfFile(file.map);
            if (file.h_map != NULL) {
                CloseHandle(file.h_map);
                file.h_map = NULL;
            }
#endif
            file.map = NULL;
            file.size = 0;
        }
#ifndef _WIN32
        if (file.fd >= 0) {
            close(file.fd);
            file.fd = -1;
        }
#else
        if (file.h_file != INVALID_HANDLE_VALUE) {
            CloseHandle(file.h_file);
            file.h_file = INVALID_HANDLE_VALUE;
        }
#endif
    }
    ctx->disk_files.clear();
    ctx->disk_file_ids.clear();
    delete ctx;
    delete buft;
}
