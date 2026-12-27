#pragma once

#include "ggml.h"
#include "ggml-alloc.h"

#ifdef GGML_BACKEND_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef GGML_BACKEND_BUILD
#            define GGML_BACKEND_API __declspec(dllexport) extern
#        else
#            define GGML_BACKEND_API __declspec(dllimport) extern
#        endif
#    else
#        define GGML_BACKEND_API __attribute__ ((visibility ("default"))) extern
#    endif
#else
#    define GGML_BACKEND_API extern
#endif

#ifdef  __cplusplus
extern "C" {
#endif

    typedef struct ggml_backend_buffer_type * ggml_backend_buffer_type_t;
    typedef struct ggml_backend_buffer * ggml_backend_buffer_t;
    typedef struct ggml_backend_event * ggml_backend_event_t;
    typedef struct ggml_backend * ggml_backend_t;
    typedef void * ggml_backend_graph_plan_t;
    typedef struct ggml_backend_reg * ggml_backend_reg_t;
    typedef struct ggml_backend_device * ggml_backend_dev_t;


    //
    // Backend buffer type
    //

    GGML_API const char *          ggml_backend_buft_name            (ggml_backend_buffer_type_t buft);
    GGML_API ggml_backend_buffer_t ggml_backend_buft_alloc_buffer    (ggml_backend_buffer_type_t buft, size_t size);
    GGML_API ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n  (ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);
    GGML_API size_t                ggml_backend_buft_get_alignment   (ggml_backend_buffer_type_t buft);
    GGML_API size_t                ggml_backend_buft_get_max_size    (ggml_backend_buffer_type_t buft);
    GGML_API size_t                ggml_backend_buft_get_alloc_size  (ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor);
    GGML_API size_t                ggml_backend_buft_get_alloc_size_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);
    GGML_API bool                  ggml_backend_buft_is_host         (ggml_backend_buffer_type_t buft);
    GGML_API ggml_backend_dev_t    ggml_backend_buft_get_device      (ggml_backend_buffer_type_t buft);

    //
    // Backend buffer
    //

    enum ggml_backend_buffer_usage {
        GGML_BACKEND_BUFFER_USAGE_ANY = 0,
        GGML_BACKEND_BUFFER_USAGE_WEIGHTS = 1,
        GGML_BACKEND_BUFFER_USAGE_COMPUTE = 2,
    };

    GGML_API const char *                   ggml_backend_buffer_name          (ggml_backend_buffer_t buffer);
    GGML_API void                           ggml_backend_buffer_free          (ggml_backend_buffer_t buffer);
    GGML_API void *                         ggml_backend_buffer_get_base      (ggml_backend_buffer_t buffer);
    GGML_API size_t                         ggml_backend_buffer_get_size      (ggml_backend_buffer_t buffer);
    GGML_API enum ggml_status               ggml_backend_buffer_init_tensor   (ggml_backend_buffer_t buffer, struct ggml_tensor * tensor);
    GGML_API size_t                         ggml_backend_buffer_get_alignment (ggml_backend_buffer_t buffer);
    GGML_API size_t                         ggml_backend_buffer_get_max_size  (ggml_backend_buffer_t buffer);
    GGML_API size_t                         ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor);
    GGML_API void                           ggml_backend_buffer_clear         (ggml_backend_buffer_t buffer, uint8_t value);
    GGML_API bool                           ggml_backend_buffer_is_host       (ggml_backend_buffer_t buffer);
    GGML_API void                           ggml_backend_buffer_set_usage     (ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage);
    GGML_API enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage     (ggml_backend_buffer_t buffer);
    GGML_API ggml_backend_buffer_type_t     ggml_backend_buffer_get_type      (ggml_backend_buffer_t buffer);
    GGML_API void                           ggml_backend_buffer_reset         (ggml_backend_buffer_t buffer);

    // tensor copy between different backends
    GGML_API void ggml_backend_tensor_copy  (const struct ggml_tensor * src, struct ggml_tensor * dst);
    GGML_API void ggml_backend_tensor_copy_n(const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors);

    //
    // Backend (stream)
    //

    GGML_API ggml_guid_t  ggml_backend_guid(ggml_backend_t backend);
    GGML_API const char * ggml_backend_name(ggml_backend_t backend);
    GGML_API void         ggml_backend_free(ggml_backend_t backend);

    GGML_API ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend);
    GGML_API ggml_backend_buffer_t      ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size);
    GGML_API size_t                     ggml_backend_get_alignment(ggml_backend_t backend);
    GGML_API size_t                     ggml_backend_get_max_size(ggml_backend_t backend);

    GGML_API void ggml_backend_tensor_set_async   (ggml_backend_t backend,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_tensor_get_async   (ggml_backend_t backend, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_tensor_set_2d_async(ggml_backend_t backend,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    GGML_API void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);

    // "offset" refers to the offset in tensor->data for setting/getting data
    GGML_API void ggml_backend_tensor_set   (      struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_tensor_get   (const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_tensor_set_2d(      struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    GGML_API void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    GGML_API void ggml_backend_tensor_set_n (      struct ggml_tensor * const * tensors, const void * data, const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors);
    GGML_API void ggml_backend_tensor_get_n (const struct ggml_tensor * const * tensors,       void * data, const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors);
    GGML_API void ggml_backend_tensor_memset(      struct ggml_tensor * tensor,     uint8_t value, size_t offset, size_t size);

    GGML_API void ggml_backend_synchronize(ggml_backend_t backend);

    GGML_API ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph);
    GGML_API void                      ggml_backend_graph_plan_free  (ggml_backend_t backend, ggml_backend_graph_plan_t plan);

    GGML_API enum ggml_status ggml_backend_graph_plan_compute (ggml_backend_t backend, ggml_backend_graph_plan_t plan);
    GGML_API enum ggml_status ggml_backend_graph_compute      (ggml_backend_t backend, struct ggml_cgraph * cgraph);
    GGML_API enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph);

    // NOTE: will be removed, use device version instead
    GGML_API bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op);
    GGML_API bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft);
    GGML_API bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op);

    // asynchronous copy
    // the copy is performed after all the currently queued operations in backend_src
    // backend_dst will wait for the copy to complete before performing other operations
    // automatic fallback to sync copy if async is not supported
    GGML_API void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst);

    GGML_API ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend);

    //
    // Events
    //

    GGML_API ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device);
    GGML_API void                 ggml_backend_event_free(ggml_backend_event_t event);
    GGML_API void                 ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend);
    GGML_API void                 ggml_backend_event_synchronize(ggml_backend_event_t event);
    // non-blocking: true if the event was recorded and has completed (false if unknown)
    GGML_API bool                 ggml_backend_event_query(ggml_backend_event_t event);
    GGML_API void                 ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event);

    //
    // Backend device
    //

    enum ggml_backend_dev_type {
        // CPU device using system memory
        GGML_BACKEND_DEVICE_TYPE_CPU,
        // GPU device using dedicated memory
        GGML_BACKEND_DEVICE_TYPE_GPU,
        // integrated GPU device using host memory
        GGML_BACKEND_DEVICE_TYPE_IGPU,
        // accelerator devices intended to be used together with the CPU backend (e.g. BLAS or AMX)
        GGML_BACKEND_DEVICE_TYPE_ACCEL,
        // "meta" device wrapping multiple other devices for tensor parallelism
        GGML_BACKEND_DEVICE_TYPE_META,
    };

    // functionality supported by the device
    struct ggml_backend_dev_caps {
        // asynchronous operations
        bool async;
        // pinned host buffer
        bool host_buffer;
        // creating buffers from host ptr
        bool buffer_from_host_ptr;
        // event synchronization
        bool events;
        // mmap is supported for loading
        bool mmap_support;
        // set_tensor_async from host memory can be ordered with the graph computation and can therefore be faster than a blocking write
        bool fast_async_host_input;
    };

    // all the device properties
    struct ggml_backend_dev_props {
        // device name
        const char * name;
        // device description
        const char * description;
        // device free memory in bytes
        size_t memory_free;
        // device total memory in bytes
        size_t memory_total;
        // device type
        enum ggml_backend_dev_type type;
        // device id
        //   for PCI devices, this should be the lower-case PCI bus id formatted as "domain:bus:device.function" (e.g. "0000:c1:00.0")
        //   if the id is unknown, this should be NULL
        const char * device_id;
        // device capabilities
        struct ggml_backend_dev_caps caps;
    };

    GGML_API const char *                  ggml_backend_dev_name(ggml_backend_dev_t device);
    GGML_API const char *                  ggml_backend_dev_description(ggml_backend_dev_t device);
    GGML_API void                          ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total);
    GGML_API enum ggml_backend_dev_type    ggml_backend_dev_type(ggml_backend_dev_t device);
    GGML_API void                          ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props);
    GGML_API ggml_backend_reg_t            ggml_backend_dev_backend_reg(ggml_backend_dev_t device);
    GGML_API ggml_backend_t                ggml_backend_dev_init(ggml_backend_dev_t device, const char * params);
    GGML_API ggml_backend_buffer_type_t    ggml_backend_dev_buffer_type(ggml_backend_dev_t device);
    GGML_API ggml_backend_buffer_type_t    ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device);
    GGML_API ggml_backend_buffer_t         ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size);

    GGML_API bool                          ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op);
    GGML_API bool                          ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft);
    GGML_API bool                          ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op);

    //
    // Backend (reg)
    //

    GGML_API const char *       ggml_backend_reg_name(ggml_backend_reg_t reg);
    GGML_API size_t             ggml_backend_reg_dev_count(ggml_backend_reg_t reg);
    GGML_API ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index);
    GGML_API void *             ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name);

    // Common functions that may be obtained using ggml_backend_reg_get_proc_address

    // Context management and operations for faster communication between backends, used for tensor parallelism (meta backend)
    typedef void * (*ggml_backend_comm_init_t)(ggml_backend_t * backends, size_t n_backends);

    // Builds the communicator for the case where each rank is a separate process, so a process
    // owns one backend of the communicator rather than all of them.
    //
    // The caller provides bootstrap_callback, which moves bytes between the ranks before the
    // communicator exists. Each rank passes size bytes in send_buf, and recv_buf receives
    // world_size * size bytes in rank order. The backend decides what to exchange and how many
    // times to call it, and every rank must make the same calls in the same order.
    // comm_init_rank blocks until all world_size ranks have joined.
    typedef bool   (*ggml_backend_comm_bootstrap_callback)(void * user_data, const void * send_buf, void * recv_buf, size_t size);
    typedef void * (*ggml_backend_comm_init_rank_t)(ggml_backend_t backend, int rank, int world_size, ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data);

    typedef void   (*ggml_backend_comm_free_t)(void * comm_ctx);
    typedef bool   (*ggml_backend_comm_allreduce_tensor_t)(void * comm_ctx, struct ggml_tensor ** tensors);

    // Split buffer type for tensor parallelism (old)
    typedef ggml_backend_buffer_type_t   (*ggml_backend_split_buffer_type_t)(int main_device, const float * tensor_split);
    // Set the number of threads for the backend
    typedef void                         (*ggml_backend_set_n_threads_t)(ggml_backend_t backend, int n_threads);
    // Get additional buffer types provided by the device (returns a NULL-terminated array)
    typedef ggml_backend_buffer_type_t * (*ggml_backend_dev_get_extra_bufts_t)(ggml_backend_dev_t device);
    // Preprocess a graph before scheduling, e.g. to prefetch supports_op results for all nodes so that later calls are cheap
    typedef void                         (*ggml_backend_dev_graph_preprocess_t)(ggml_backend_dev_t device, const struct ggml_cgraph * graph);
    // Set the abort callback for the backend
    typedef void                         (*ggml_backend_set_abort_callback_t)(ggml_backend_t backend, ggml_abort_callback abort_callback, void * abort_callback_data);
    // Get a list of feature flags supported by the backend (returns a NULL-terminated array)
    struct ggml_backend_feature {
        const char * name;
        const char * value;
    };
    typedef struct ggml_backend_feature * (*ggml_backend_get_features_t)(ggml_backend_reg_t reg);

    //
    // Backend registry
    //

    GGML_API void ggml_backend_register(ggml_backend_reg_t reg);

    GGML_API void ggml_backend_device_register(ggml_backend_dev_t device);

    // Backend (reg) enumeration
    GGML_API size_t             ggml_backend_reg_count(void);
    GGML_API ggml_backend_reg_t ggml_backend_reg_get(size_t index);
    GGML_API ggml_backend_reg_t ggml_backend_reg_by_name(const char * name);

    // Device enumeration
    GGML_API size_t             ggml_backend_dev_count(void);
    GGML_API ggml_backend_dev_t ggml_backend_dev_get(size_t index);
    GGML_API ggml_backend_dev_t ggml_backend_dev_by_name(const char * name);
    GGML_API ggml_backend_dev_t ggml_backend_dev_by_type(enum ggml_backend_dev_type type);

    // Direct backend (stream) initialization
    // = ggml_backend_dev_init(ggml_backend_dev_by_name(name), params)
    GGML_API ggml_backend_t ggml_backend_init_by_name(const char * name, const char * params);
    // = ggml_backend_dev_init(ggml_backend_dev_by_type(type), params)
    GGML_API ggml_backend_t ggml_backend_init_by_type(enum ggml_backend_dev_type type, const char * params);
    // = ggml_backend_dev_init(ggml_backend_dev_by_type(GPU) OR ggml_backend_dev_by_type(CPU), NULL)
    GGML_API ggml_backend_t ggml_backend_init_best(void);

    // Load a backend from a dynamic library and register it
    GGML_API ggml_backend_reg_t ggml_backend_load(const char * path);
    // Unload a backend if loaded dynamically and unregister it
    GGML_API void               ggml_backend_unload(ggml_backend_reg_t reg);
    // Load all known backends from dynamic libraries
    GGML_API void               ggml_backend_load_all(void);
    GGML_API void               ggml_backend_load_all_from_path(const char * dir_path);

    //
    // Backend scheduler
    //

    // The backend scheduler allows for multiple backend devices to be used together
    // Handles compute buffer allocation, assignment of tensors to backends, and copying of tensors between backends
    // The backends are selected based on:
    // - the backend that supports the operation
    // - the location of the pre-allocated tensors (e.g. the weights)
    /*
      Example usage:

        // operations that use tensors allocated in a buffer with USAGE_WEIGHTS will be assigned
        // preferably to run on the same backend as the buffer
        ggml_backend_buffer_set_usage(buf_weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        sched = ggml_backend_sched_new({backend_gpu, backend_gpu2, backend_cpu}, NULL, num_backends, GGML_DEFAULT_GRAPH_SIZE, false, true);

        // initialize buffers from a max size graph (optional)
        reserve_graph = build_graph(sched, max_batch_size);

        // manually assign nodes to a backend (optional, should not be needed in most cases)
        struct ggml_tensor * node = ggml_mul_mat(ctx, ...);
        ggml_backend_sched_set_tensor_backend(sched, node, backend_gpu);

        ggml_backend_sched_reserve(sched, reserve_graph);

        // compute
        graph = build_graph(sched); // the graph and its tensors are single-use in terms of allocation, multi-use in terms of computation
        for (int i = 0; i < 10; ++i) {
            ggml_backend_sched_graph_compute(sched, graph); // on the first iteration the graph is allocated automatically
        }

        // if there are graph inputs:
        graph = build_graph(sched); // get a new graph that is not allocated (the metadata for the old graph is freed once ggml_free is called)
        ggml_backend_sched_reset(sched); // clear the allocation of the previous graph
        ggml_backend_sched_alloc_graph(sched, graph); // explicitly allocate the new graph but do not execute it
        ggml_backend_tensor_set(input_tensor, ...); // copy data to the newly allocated graph tensors
        ggml_backend_sched_graph_compute(sched, graph); // execute the graph

        // as an alternative to the above it is also possible to assign the inputs to a dedicated context and
        // allocate them statically via ggml_backend_alloc_ctx_tensors
    }
    */

    typedef struct ggml_backend_sched * ggml_backend_sched_t;

    // Evaluation callback for each node in the graph (set with ggml_backend_sched_set_eval_callback)
    // when ask == true, the scheduler wants to know if the user wants to observe this node
    // this allows the scheduler to batch nodes together in order to evaluate them in a single call
    //
    // when ask == false, the scheduler is passing the node tensor to the user for observation
    // if the user returns false, the scheduler will cancel the graph compute
    //
    typedef bool (*ggml_backend_sched_eval_callback)(struct ggml_tensor * t, bool ask, void * user_data);

    // Callback while copying input weights of a split
    // if the user returns false the scheduler simply copies the entire weight
    // the callback is called only for input weights in host buffers
    // the callback is called after all non-weight inputs of the split have been copied
    // `src` is the tensor in the previous split
    // `dst` is the copy of `src` in the split
    // `graph` is the compute graph of the split
    typedef bool (*ggml_backend_sched_copy_callback)(ggml_backend_t backend, const struct ggml_tensor * src, struct ggml_tensor * dst, struct ggml_cgraph * graph, void * user_data);

    // Callback when the buffers reserved for a graph are not sufficient and have to be reserved again
    // it happens on the graph allocation path and costs a synchronization of the backends
    // `sched` is the scheduler
    // `graph` is the compute graph being allocated
    // `backend_ids_changed` is true if the backend assignment of the graph nodes changed since the last allocation
    // `graph_size_changed` is true if the graph size changed since the last allocation
    typedef void (*ggml_backend_sched_realloc_callback)(ggml_backend_sched_t sched, struct ggml_cgraph * graph, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // Initialize a backend scheduler, backends with low index are given priority over backends with high index
    // graph_size is the initial number of graph nodes, the scheduler grows to fit larger graphs
    GGML_API ggml_backend_sched_t ggml_backend_sched_new(ggml_backend_t * backends, ggml_backend_buffer_type_t * bufts, int n_backends, size_t graph_size, bool parallel, bool op_offload);
    GGML_API void                 ggml_backend_sched_free(ggml_backend_sched_t sched);

    // Consider every host-weight operation for op offload, including operations below the backend's minimum batch.
    // This is for host-resident model blocks whose small non-matmul operations must also stay on the accelerator.
    GGML_API void                 ggml_backend_sched_set_op_offload_all(ggml_backend_sched_t sched, bool op_offload_all);

    // Overlap the host-to-device copy of host-resident weights with the compute of the split before them on the same
    // device. The copy of a split's weights is ordered after everything computed before the preceding split, and the
    // split waits for it on its compute stream, so the result is unchanged.
    // The copy slots of a split are allocated one split ahead, which can raise the peak memory of the scheduler
    // buffers by the host weights of one split. Only without pipeline parallelism (parallel = false); a weight that
    // the preceding split reads as well keeps the synchronous copy. Uploads only overlap with compute when the host
    // weights are in a host buffer of the device (e.g. pinned memory); plain CPU memory is copied through staging.
    // Takes effect when a graph is next split. This is currently implemented by the CUDA backend; other backends
    // keep the synchronous copy behavior.
    GGML_API void                 ggml_backend_sched_set_weight_prefetch(ggml_backend_sched_t sched, bool weight_prefetch);

    // Initialize backend buffers from a measure graph
    GGML_API void                 ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes);
    GGML_API bool                 ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph); // returns success

    // Create a scheduler that allocates its graphs in the compute buffers of parent, the backends must use the same devices and buffer types
    // The buffers grow to fit the graphs of the parent and of all its children, see ggml_gallocr_new_child
    // Schedulers that share buffers must not compute at the same time: the caller synchronizes one before the other uses the buffers
    GGML_API ggml_backend_sched_t ggml_backend_sched_new_child(ggml_backend_sched_t parent, ggml_backend_t * backends, ggml_backend_buffer_type_t * bufts, int n_backends, size_t graph_size, bool parallel, bool op_offload);

    // Returns false if not allocated yet, or if a scheduler that uses the same buffers reallocated them since: build and allocate the graph again
    GGML_API bool                 ggml_backend_sched_can_reuse(ggml_backend_sched_t sched);

    GGML_API int                  ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched);
    GGML_API ggml_backend_t       ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i);

    // Get the number of splits of the last graph
    GGML_API int                  ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched);
    GGML_API int                  ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched);

    GGML_API ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched, ggml_backend_t backend);
    GGML_API size_t                     ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend);

    GGML_API void                 ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend);
    GGML_API ggml_backend_t       ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node);

    // Split graph without allocating it
    GGML_API void                 ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph);

    // Allocate and compute graph on the backend scheduler
    GGML_API bool                 ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph); // returns success
    GGML_API enum ggml_status     ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph);
    GGML_API enum ggml_status     ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph);
    GGML_API void                 ggml_backend_sched_synchronize(ggml_backend_sched_t sched);

    // Reset all assignments and allocators - must be called before changing the node backends or allocating a new graph.
    // This in effect deallocates all tensors that were previously allocated and leaves them with dangling pointers.
    // The correct way to use this API is to discard the deallocated tensors and create new ones.
    GGML_API void                 ggml_backend_sched_reset(ggml_backend_sched_t sched);

    // Set a callback to be called for each resulting node during graph compute
    GGML_API void                 ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data);

    // Set a callback to be called when the inputs weights of a split are being copied
    GGML_API void                 ggml_backend_sched_set_copy_callback(ggml_backend_sched_t sched, ggml_backend_sched_copy_callback callback, void * user_data);

    // keelson S-81: declare that the compute buffers of this scheduler are used by its own graphs only (a prefill
    // pipeline slot). ggml_backend_sched_synchronize and the buffer re-reservation then wait for this scheduler's
    // last compute only (its per-backend events), not for the whole device, so other schedulers' graphs can be in
    // flight on the same GPUs. Each backend gets an event if it has none (n_copies == 1).
    GGML_API void                 ggml_backend_sched_set_local_sync(ggml_backend_sched_t sched, bool on);
    // keelson S-83:流水模式(前提同 set_local_sync:缓冲只给自己的图用;另要求主机侧输入放在锁页内存里)。
    //   copy_input 不再做任何**主机侧**等待:主机输入直接异步上传、不等「上一张图用完 input_cpy」、上传后不整卡同步
    //   ( pageable 内存的 cudaMemcpyAsync 在流里挂着跨卡等待时会把主机堵到那段算完 —— 两卡按层切的 prefill 因此变成
    //   严格串行 )。调用方保证:主机输入内存在这块 sched 的下一次 compute 之前不被改写(改写前先 wait_copies)。
    //   另外:compute_splits 的**最后一段图**(非 CPU、无回调)交给这块 sched 自己的发射线程去发 —— CUDA 待发队列只有 1024 个位置,
    //   发满后主机被锁在那张卡的消费速度上,回头发不出下一块的第一张卡半栈(第一张卡每块空转 ~100 ms)。
    //   GGML_SCHED_LAUNCH_THREAD=0 关掉。sched 的各入口在动自己的状态前会先等发射线程发完。
    GGML_API void                 ggml_backend_sched_set_pipe(ggml_backend_sched_t sched, bool on);
    // keelson S-83:只等这块 sched 上一次 compute 的**输入上传**做完(不等计算)。流水槽位被下一块复用、要改写它的主机
    //   输入之前调;计算缓冲的复用靠同一条流上的先后来保证,不必等整张图。
    GGML_API void                 ggml_backend_sched_wait_copies(ggml_backend_sched_t sched);
    // keelson S-81:释放这块 sched 重新预留时换下来、延迟释放的旧计算缓冲(会等到设备空;调之前先 synchronize)。
    GGML_API void                 ggml_backend_sched_free_retired(ggml_backend_sched_t sched);
    // keelson S-82:计算缓冲留余量(几何增长)—— 形状逐批变大的图(prefill)否则每块都换一次缓冲
    //   (旧缓冲退役占显存 + cudaFree 同步整卡)。factor = 1.0 ⇒ 缺省行为不变。
    GGML_API void                 ggml_backend_sched_set_headroom(ggml_backend_sched_t sched, double factor);

    // Set a callback to be called when the compute buffers of a graph are being reallocated
    GGML_API void                 ggml_backend_sched_set_realloc_callback(ggml_backend_sched_t sched, ggml_backend_sched_realloc_callback callback, void * user_data);

    //
    // Meta backend
    //

#define GGML_BACKEND_META_MAX_DEVICES 16

    enum ggml_backend_meta_split_axis {
        // tensor split by tensor dimensions:
        GGML_BACKEND_SPLIT_AXIS_0 = 0,
        GGML_BACKEND_SPLIT_AXIS_1 = 1,
        GGML_BACKEND_SPLIT_AXIS_2 = 2,
        GGML_BACKEND_SPLIT_AXIS_3 = 3,

        GGML_BACKEND_SPLIT_AXIS_MIRRORED = 10, // all values on all backends
        GGML_BACKEND_SPLIT_AXIS_PARTIAL  = 11, // each backend has a partial sum
        GGML_BACKEND_SPLIT_AXIS_NONE     = 98, // the entire data is on a single device, effectively running without parallelization

        // for internal bookkeeping only:
        GGML_BACKEND_SPLIT_AXIS_UNKNOWN = 99,
    };
    GGML_API const char * ggml_backend_meta_split_axis_name(enum ggml_backend_meta_split_axis split_axis);

    struct ggml_backend_meta_split_state {
        enum ggml_backend_meta_split_axis axis;

        // for tensors with axis >= 0 && axis < GGML_MAX_DIMS:
        //   - each device has a slice of the tensor along the split axis
        //   - most tensors have n_segments == 1 and a contiguous slice of the tensor data
        //   - some tensors have an inhomogenenous data layout along the split axis,
        //     those tensors are divided into segments which are each individually split across devices
        //     (this usually happens when multiple tensors are fused into a single one)
        //   - ne has one entry per segment and device and that segment repeats nr times,
        //     in total when accounting for repetitions the segments add up to ggml_tensor::ne for that axis,
        //     the outer/inner loops are over segments/devices like [seg0_dev0_r0, seg0_dev1_r0, seg0_dev0_r1, seg0_dev1_r1, seg1_dev0_r0, seg1_dev1_r0],
        //   - for example, a transformer may have a fused QKV matrix rather than 3 matrices, those would be 3 separate segments
        //     that each need to be split individually across devices so that each device gets a slice of Q, K, and V,
        //     the Q matrix can be larger than the K and V matrices so this can either be expressed as 3 segments or as 2 segments
        //     where the segment for K/V repeats twice
        // for tensors with axis == MIRRORED || axis == PARTIAL || axis == NONE:
        //   - n_segments == 1
        //   - nr[0] == 1
        // for tensors with axis == NONE:
        //   - ne[i] is nonzero if and only if the ith device holds the data
        int64_t  ne[16*GGML_BACKEND_META_MAX_DEVICES];
        uint32_t nr[16];
        uint32_t n_segments;
    };

    // function to assign split states for statically allocated tensors, compute tensor split states will be assigned to be compatible:
    typedef struct ggml_backend_meta_split_state(*ggml_backend_meta_get_split_state_t)(const struct ggml_tensor * tensor, void * userdata);

    // create a new meta device from "simple" devices, meta buffer type/buffer/backend is then derived from this:
    // TODO: this looks a bit strange - a backend API creates a device. I think we should try
    //       express this as a backend registry functionality instead
    GGML_API ggml_backend_dev_t ggml_backend_meta_device(
        ggml_backend_dev_t * devs, size_t n_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud);

    //
    // Utils
    //

    struct ggml_backend_graph_copy {
        ggml_backend_buffer_t buffer;
        struct ggml_context * ctx_allocated;
        struct ggml_context * ctx_unallocated;
        struct ggml_cgraph * graph;
    };

    // Copy a graph to a different backend
    GGML_API struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph);
    GGML_API void                           ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy);

    typedef bool (*ggml_backend_eval_callback)(int node_index, struct ggml_tensor * t1, struct ggml_tensor * t2, void * user_data);

    // Compare the output of two backends
    GGML_API bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes);

    // Tensor initialization
    GGML_API enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr);
    GGML_API enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor);

    // CPU buffer types are always available
    GGML_API ggml_backend_buffer_t      ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size);
    GGML_API ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void);

    //
    // Weight tier buffer type
    //
    // Registration-only allocator used by three-tier weight residency. Tier selection is done
    // in tensor load order: if the bounded tier0 pool is full the tensor falls through to the
    // bounded tier1 pool, and then to tier2. Tier2 only records disk metadata in B1; B2/B3 add
    // prefetch/evict and the disk mapping/copy primitives.

    enum ggml_weight_tier {
        GGML_WEIGHT_TIER_0_VRAM = 0,
        GGML_WEIGHT_TIER_1_HOST = 1,
        GGML_WEIGHT_TIER_2_DISK = 2,
    };

    struct ggml_weight_tier_info {
        enum ggml_weight_tier tier;
        enum ggml_type        type;
        // Offset relative to the start of the selected tier pool. For tier2 this is SIZE_MAX
        // until the future disk layer maps GGUF/safetensors offsets into an address space.
        size_t                tier_offset;
        // Disk-relative offset supplied by the loader before registration.
        size_t                disk_offset;
        size_t                size;
        int64_t               ne[GGML_MAX_DIMS];
    };

    struct ggml_weight_tier_params {
        ggml_backend_buffer_type_t vram_buft; // backing buft for tier0; can be CPU in tests
        ggml_backend_buffer_type_t host_buft; // backing buft for tier1; should be host/pinned
        size_t                     vram_limit;
        size_t                     host_limit;
        // Bytes of vram_limit kept out of load-time tier0 admission and reserved for the
        // runtime tier1/tier2 cache (B2). 0 keeps the B1 behavior where tier0 admission may
        // consume the whole vram budget.
        size_t                     cache_reserve;
        // Optional B1 admission hook. B2/B3 callbacks should be added around these hooks.
        void (*on_tensor_assigned)(const struct ggml_tensor * tensor,
                                   const struct ggml_weight_tier_info * info, void * user_data);
        void * user_data;
        // B4 async residency. Backend used for the copy-stream uploads of tier1 weights; it must
        // belong to the device of vram_buft. NULL = the pool creates one from vram_buft's device
        // on first async use (and owns it). Backends without cpy_host_weight_async fall back to
        // the synchronous copy.
        ggml_backend_t async_backend;
    };

    // The returned type owns an admission context and must remain valid for the lifetime of all
    // tensors registered through it. It is intended for explicit weight registration, not the
    // graph compute allocator.
    GGML_API ggml_backend_buffer_type_t ggml_backend_weight_tier_buffer_type(
        const struct ggml_weight_tier_params * params);

    // Set the loader-known file offset before batch registration.
    GGML_API bool ggml_backend_weight_tier_set_disk_offset(
        ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor, size_t disk_offset);

    // Register one tensor in load order. Tier0/tier1 tensors get a backing allocation; tier2 is
    // metadata-only in B1. Returns GGML_STATUS_SUCCESS even for a tier2 tensor.
    GGML_API enum ggml_status ggml_backend_weight_tier_register_tensor(
        ggml_backend_buffer_type_t buft, struct ggml_tensor * tensor, size_t disk_offset);

    // Returns false if tensor was not registered with this buffer type.
    GGML_API bool ggml_backend_weight_tier_get_info(
        ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor,
        struct ggml_weight_tier_info * info);

    // B2/B3 runtime residency. Tier1/tier2 tensors keep an authoritative copy at their home
    // tier (host pool / disk file); ensure_resident caches the tensor in the bounded tier0
    // pool, evicting the least recently used cache entries when the pool is full. Eviction
    // never writes back: weights are read-only after load, so dropping the pool copy is
    // enough to "move" the tensor down to its home tier.

    // Backing file for tier2. The whole file is mapped read-only once (mmap); copy-in reads
    // tensor bytes from map + disk_offset so page faults stream from disk.
    GGML_API bool ggml_backend_weight_tier_set_disk_path(
        ggml_backend_buffer_type_t buft, const char * path);

    // B5: host-written disk spill file. The host writes the raw bytes of a tensor (type +
    // data) into a file of its own and reports (path, offset, size) to the pool; the pool
    // refills the tensor from that file on ensure_resident (mmap + page-fault streaming, the
    // same semantics as the GGUF mapping above). The bytes on disk are byte-for-byte the
    // tensor image, so evict/refill cycles are numerically identical.
    //
    // May be called before registration (the blob is then applied when the tensor is
    // admitted) or after it (the blob of an already tier2 tensor is moved). size must equal
    // ggml_nbytes(tensor). The file is not opened here: the host may still be appending to it
    // while the weights load, so the mapping is deferred to the first ensure_resident.
    GGML_API bool ggml_backend_weight_tier_set_disk_blob(
        ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor,
        const char * path, size_t offset, size_t size);

    // Make tensor usable for compute: tier0 tensors are permanent, tier1/tier2 tensors are
    // copied into the bounded cache pool (evicting LRU entries as needed). On success the
    // tensor data/buffer point into the pool; after eviction they are restored to their home
    // tier (tier2 restores to NULL until the next ensure_resident). Returns FAILED if the
    // tensor is not registered, the cache pool is missing/too small, or no disk file is set
    // for a tier2 tensor.
    GGML_API enum ggml_status ggml_backend_weight_tier_ensure_resident(
        ggml_backend_buffer_type_t buft, struct ggml_tensor * tensor);

    // True for tier0 tensors and for tier1/tier2 tensors currently cached in the pool.
    GGML_API bool ggml_backend_weight_tier_is_resident(
        ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor);

    // Drop the pool copy of a cached tensor (restore its home data/buffer). Returns false if
    // the tensor is not registered or not cached (tier0 tensors cannot be evicted).
    GGML_API bool ggml_backend_weight_tier_evict(
        ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor);

    // S-71 B6: admit a whole block group into one tier (tier0 if the group fits in the vram
    // budget, else tier1, else tier2). A group is never split across tiers.
    GGML_API ggml_backend_buffer_t ggml_backend_weight_tier_alloc_buffer_n_atomic(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);

    // B4 async residency (tier1 only; tier2 falls back to the synchronous copy-in).
    //
    // The upload runs on the backend's copy stream (cpy_host_weight_async), ordered after the
    // event recorded by the last ggml_backend_weight_tier_notify_graph_done. On return the
    // tensor points at its pool slot but the data may still be in flight: callers must order
    // the consumer after it with ggml_backend_event_wait(compute_backend,
    // ggml_backend_weight_tier_get_event(buft)) before the graph that reads it, or block with
    // ggml_backend_weight_tier_wait. LRU/eviction bookkeeping is synchronous, like
    // ensure_resident; evicting a slot whose upload is still in flight blocks until it lands
    // (the slot cannot be reused earlier).

    // Request residency of one tier1 tensor without waiting for the copy.
    GGML_API enum ggml_status ggml_backend_weight_tier_ensure_resident_async(
        ggml_backend_buffer_type_t buft, struct ggml_tensor * tensor);

    // Request residency of a block group (same semantics, one lock acquisition, in order).
    GGML_API enum ggml_status ggml_backend_weight_tier_ensure_resident_group_async(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);

    // S-71 B6: pin the group the consumer is about to read. Pinned entries are never evicted,
    // so the prefetch of the next group cannot overwrite a slot the running graph reads.
    GGML_API void ggml_backend_weight_tier_pin_group(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);

    // S-71 B6: release the pin of the graph that just finished. Called after the graph's
    // compute has been enqueued (notify_graph_done): the copy stream re-fills any evicted
    // slot only after the wait event recorded here, so the running graph is still safe.
    GGML_API void ggml_backend_weight_tier_unpin(ggml_backend_buffer_type_t buft);

    // S-71 B6: start the upload of the NEXT group without waiting for it, so that it overlaps
    // with the graph the consumer runs now (the same trick ggml-sched uses for host weights).
    // Never fails: a group that does not fit (every free slot is pinned) is simply not
    // prefetched and is pulled in by the consumer's ensure call.
    GGML_API void ggml_backend_weight_tier_prefetch_group(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);

    // Event recorded after the most recent async copy (NULL if none is in flight). Order the
    // compute stream after it with ggml_backend_event_wait before reading the tensors.
    GGML_API ggml_backend_event_t ggml_backend_weight_tier_get_event(ggml_backend_buffer_type_t buft);

    // Host-side wait for all in-flight uploads.
    GGML_API void ggml_backend_weight_tier_wait(ggml_backend_buffer_type_t buft);

    // Host-side wait for one tensor's upload (no-op if it is not in flight).
    GGML_API void ggml_backend_weight_tier_wait_tensor(
        ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor);

    // The caller's graph on `compute_backend` (which reads cache slots) has been enqueued:
    // records the event that the next async copy is ordered after. Call after enqueueing each
    // graph that may read pool slots, before requesting the next group.
    GGML_API void ggml_backend_weight_tier_notify_graph_done(
        ggml_backend_buffer_type_t buft, ggml_backend_t compute_backend);

    struct ggml_weight_tier_stats {
        size_t   vram_used;      // tier0 permanent + cache pool used bytes
        size_t   vram_permanent; // tier0 tensors admitted at load time
        size_t   cache_used;
        size_t   cache_capacity;
        size_t   vram_limit;
        size_t   host_used;      // tier1 pool bytes (authoritative copy lives here)
        size_t   host_limit;
        size_t   disk_used;      // tier2 tensor bytes (authoritative copy lives on disk)
        uint64_t cache_hits;
        uint64_t cache_misses;
        uint64_t evictions;
        uint64_t disk_reads;     // copy-ins served from the tier2 mmap
        uint64_t async_copies;   // B4 uploads issued on the copy stream
        uint64_t inflight;       // B4 uploads issued but not yet waited for
    };

    GGML_API bool ggml_backend_weight_tier_get_stats(
        ggml_backend_buffer_type_t buft, struct ggml_weight_tier_stats * stats);

    // Release the cache pool, the disk mapping, and the admission context. Registered
    // tensors must not be used afterwards; the caller-owned admission buffer (returned by
    // alloc_buffer_n) stays the caller's responsibility and should be freed first.
    GGML_API void ggml_backend_weight_tier_buffer_type_free(
        ggml_backend_buffer_type_t buft);

#ifdef  __cplusplus
}
#endif
