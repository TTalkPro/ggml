#pragma once

// Keelson S-68: the shared MoE expert pool doorbell.
//
// The channel is allocated by the caller as mapped, page-locked host memory. On CUDA
// ggml_backend_dev_host_buffer_type() can be used; with 64 bit UVA the same pointer is
// valid on the host and the device. The functions below are the single source of truth
// for the layout used by the caller, the CPU reference and the CUDA kernels.

#include "ggml.h"
#include "ggml-tt.h"

#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define GGML_MOE_POOL_FN static inline __host__ __device__
#else
#define GGML_MOE_POOL_FN static inline
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_TT_OP_MOE_ROUTE_PUBLISH  "tt_moe_route_publish"
#define GGML_TT_OP_MOE_WAIT_COMBINE   "tt_moe_wait_combine"
#define GGML_TT_OP_MOE_ROUTE_COUNT    "tt_moe_route_count"

#define GGML_MOE_POOL_MAX_IDS      256
#define GGML_MOE_POOL_TABLE_SIZE   4096
#define GGML_MOE_POOL_DEFAULT_TIMEOUT_US 200000

// flags for tt_moe_route_publish
#define GGML_MOE_PUBLISH_APPLY_TABLE (1u << 0)
#define GGML_MOE_PUBLISH_WRITE_X     (1u << 1)
#define GGML_MOE_PUBLISH_WRITE_TIME  (1u << 2)

// flags for tt_moe_wait_combine
#define GGML_MOE_WAIT_WEIGHTED       (1u << 0)
#define GGML_MOE_WAIT_LOOPBACK       (1u << 1)

// abort codes stored by the waiting kernel
#define GGML_MOE_ABORT_TIMEOUT       1
#define GGML_MOE_ABORT_RELEASE       0xFFFFFFFFu

// A 64 byte header keeps every synchronization word on its own cache line.
typedef struct ggml_moe_pool_word {
    uint64_t value;
    uint8_t  pad[56];
} ggml_moe_pool_word;

typedef struct ggml_moe_pool_change {
    uint16_t layer;
    uint16_t expert;
    int32_t  slot;
} ggml_moe_pool_change;

typedef struct ggml_moe_pool_table {
    uint32_t               n;
    ggml_moe_pool_change   entries[GGML_MOE_POOL_TABLE_SIZE];
} ggml_moe_pool_table;

typedef struct ggml_moe_pool_ring {
    uint32_t n_tok;
    uint32_t layer;
    uint32_t n_miss;
    uint32_t flags;
    uint32_t ids_all[GGML_MOE_POOL_MAX_IDS];  // selected expert id (hits and misses)
    uint32_t ids_cpu[GGML_MOE_POOL_MAX_IDS];  // expert id for misses, otherwise -1
    uint64_t wait_ns;                        // S-68 H2-b: the device-side spin window of the WAIT node (ns; 0 = no wait)
} ggml_moe_pool_ring;

typedef struct ggml_moe_pool_diag {
    uint64_t ring;
    uint64_t layer;
    uint64_t ns;
} ggml_moe_pool_diag;

GGML_MOE_POOL_FN uint64_t ggml_moe_pool_align8(uint64_t n) {
    return (n + 7u) & ~(uint64_t)7u;
}

GGML_MOE_POOL_FN uint64_t ggml_moe_pool_rings_offset(uint32_t n_layers /* unused, for clarity */) {
    GGML_UNUSED(n_layers);
    return 5*sizeof(ggml_moe_pool_word);
}

GGML_MOE_POOL_FN uint64_t ggml_moe_pool_x_offset(uint32_t n_rings, uint32_t t_max, uint32_t d) {
    return ggml_moe_pool_align8(ggml_moe_pool_rings_offset(0) +
                                (uint64_t)n_rings*sizeof(ggml_moe_pool_ring) +
                                (uint64_t)n_rings*t_max*d*sizeof(float));
}

GGML_MOE_POOL_FN uint64_t ggml_moe_pool_y_offset(uint32_t n_rings, uint32_t t_max, uint32_t d) {
    return ggml_moe_pool_align8(ggml_moe_pool_x_offset(n_rings, t_max, d) +
                                (uint64_t)n_rings*t_max*d*sizeof(float));
}

GGML_MOE_POOL_FN uint64_t ggml_moe_pool_table_offset(uint32_t n_rings, uint32_t t_max, uint32_t d) {
    return ggml_moe_pool_align8(ggml_moe_pool_y_offset(n_rings, t_max, d) +
                                (uint64_t)n_rings*GGML_MOE_POOL_MAX_IDS*d*sizeof(float));
}

GGML_MOE_POOL_FN uint64_t ggml_moe_pool_time_offset(uint32_t n_rings, uint32_t t_max, uint32_t d) {
    return ggml_moe_pool_align8(ggml_moe_pool_table_offset(n_rings, t_max, d) +
                                sizeof(ggml_moe_pool_table));
}

GGML_MOE_POOL_FN uint64_t ggml_moe_pool_size(uint32_t n_rings, uint32_t t_max, uint32_t d) {
    return ggml_moe_pool_time_offset(n_rings, t_max, d) + sizeof(ggml_moe_pool_word);
}

GGML_MOE_POOL_FN ggml_moe_pool_word * ggml_moe_pool_seq(const void * pool) {
    return (ggml_moe_pool_word *) (uintptr_t) pool;
}

GGML_MOE_POOL_FN ggml_moe_pool_word * ggml_moe_pool_done(const void * pool) {
    return (ggml_moe_pool_word *) ((uint8_t *) (uintptr_t) pool + sizeof(ggml_moe_pool_word));
}

GGML_MOE_POOL_FN ggml_moe_pool_word * ggml_moe_pool_abort(const void * pool) {
    return (ggml_moe_pool_word *) ((uint8_t *) (uintptr_t) pool + 2*sizeof(ggml_moe_pool_word));
}

GGML_MOE_POOL_FN ggml_moe_pool_word * ggml_moe_pool_table_seq(const void * pool) {
    return (ggml_moe_pool_word *) ((uint8_t *) (uintptr_t) pool + 3*sizeof(ggml_moe_pool_word));
}

GGML_MOE_POOL_FN ggml_moe_pool_word * ggml_moe_pool_table_ack(const void * pool) {
    return (ggml_moe_pool_word *) ((uint8_t *) (uintptr_t) pool + 4*sizeof(ggml_moe_pool_word));
}

GGML_MOE_POOL_FN ggml_moe_pool_ring * ggml_moe_pool_ring_at(const void * pool, uint32_t ring) {
    return (ggml_moe_pool_ring *) ((uint8_t *) (uintptr_t) pool +
        ggml_moe_pool_rings_offset(0) + (uint64_t)ring*sizeof(ggml_moe_pool_ring));
}

GGML_MOE_POOL_FN float * ggml_moe_pool_x_at(const void * pool, uint32_t n_rings, uint32_t t_max,
                                         uint32_t d, uint32_t ring, uint32_t token) {
    return (float *) ((uint8_t *) (uintptr_t) pool + ggml_moe_pool_x_offset(n_rings, t_max, d) +
        (((uint64_t)ring*t_max + token)*d)*sizeof(float));
}

GGML_MOE_POOL_FN float * ggml_moe_pool_y_at(const void * pool, uint32_t n_rings, uint32_t t_max,
                                         uint32_t d, uint32_t ring, uint32_t expert) {
    // The y region follows the x region, so t_max must be the value the channel was
    // allocated with (see ggml_moe_pool_y_offset).
    // The last argument is the ENTRY index (j + token*k, 0 .. k*T-1), not the expert id:
    // one expert may serve several tokens of a ring, and every entry needs its own row.
    // WAIT_COMBINE reads the row of entry m at y_at(.., m); the host service writes it there.
    return (float *) ((uint8_t *) (uintptr_t) pool + ggml_moe_pool_y_offset(n_rings, t_max, d) +
        (((uint64_t)ring*GGML_MOE_POOL_MAX_IDS + expert)*d)*sizeof(float));
}

// The helpers below take the allocation parameters (n_rings, t_max, d) because every
// region after the rings is placed by size; passing zeros points into another region.
GGML_MOE_POOL_FN ggml_moe_pool_table * ggml_moe_pool_changes(const void * pool,
                                                        uint32_t n_rings, uint32_t t_max, uint32_t d) {
    return (ggml_moe_pool_table *) ((uint8_t *) (uintptr_t) pool +
        ggml_moe_pool_table_offset(n_rings, t_max, d));
}

GGML_MOE_POOL_FN ggml_moe_pool_diag * ggml_moe_pool_diag_word(const void * pool,
                                                           uint32_t n_rings, uint32_t t_max, uint32_t d) {
    return (ggml_moe_pool_diag *) ((uint8_t *) (uintptr_t) pool +
        ggml_moe_pool_time_offset(n_rings, t_max, d));
}

// The internal op has eight int32 parameter slots. A host pointer is split over two
// slots because ggml stores op parameters as int32_t values.
static inline void ggml_moe_pool_set_chan(struct ggml_tensor * op, const void * chan) {
    uint64_t v = (uint64_t) (uintptr_t) chan;
    memcpy(&op->op_params[GGML_INTERNAL_OP_PARAMS + 4], &v, sizeof(v));
}

static inline const void * ggml_moe_pool_get_chan(const struct ggml_tensor * op) {
    uint64_t v;
    memcpy(&v, &op->op_params[GGML_INTERNAL_OP_PARAMS + 4], sizeof(v));
    return (const void *) (uintptr_t) v;
}

// slot [k,T] I32. res_all is used when APPLY_TABLE is set (the host-chosen first ring of a channel).
static inline struct ggml_tensor * ggml_moe_route_publish(struct ggml_context * ctx,
        struct ggml_tensor * sel, struct ggml_tensor * x, struct ggml_tensor * res_row,
        struct ggml_tensor * res_all, uint32_t ring, uint32_t layer, uint32_t flags,
        uint32_t t_max, uint32_t n_rings, const void * chan) {

    GGML_ASSERT(sel != NULL && sel->type == GGML_TYPE_I32 && sel->ne[2] == 1 && sel->ne[3] == 1);
    GGML_ASSERT(res_row != NULL && res_row->type == GGML_TYPE_I32 && ggml_nelements(res_row) > 0);
    GGML_ASSERT(x != NULL && x->type == GGML_TYPE_F32 && x->ne[1] == sel->ne[1]);
    GGML_ASSERT(ring >= 1);
    GGML_ASSERT((uint64_t)sel->ne[0]*sel->ne[1] <= GGML_MOE_POOL_MAX_IDS);
    GGML_ASSERT(res_all == NULL || res_all->type == GGML_TYPE_I32);
    GGML_ASSERT(chan != NULL || (flags & GGML_MOE_PUBLISH_WRITE_X) == 0);
    GGML_ASSERT(t_max >= sel->ne[1]);
    GGML_ASSERT(n_rings >= ring);

    struct ggml_tensor * args[4] = { sel, x, res_row, res_all };
    int n_args = res_all != NULL ? 4 : 3;

    struct ggml_tensor * op = ggml_custom_4d(ctx, GGML_TYPE_I32, sel->ne[0], sel->ne[1], 1, 1,
        args, n_args, NULL, GGML_N_TASKS_MAX, ggml_tt_op_id(GGML_TT_OP_MOE_ROUTE_PUBLISH));

    op->op_params[GGML_INTERNAL_OP_PARAMS + 0] = (int32_t) ring;
    op->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) flags;
    op->op_params[GGML_INTERNAL_OP_PARAMS + 2] = (int32_t) layer;
    ggml_moe_pool_set_chan(op, chan);
    op->op_params[GGML_INTERNAL_OP_PARAMS + 6] = (int32_t) t_max;
    op->op_params[GGML_INTERNAL_OP_PARAMS + 7] = (int32_t) n_rings;
    return op;
}

// weighted: [d,T] F32; otherwise [d,k,T] F32. t_max / n_rings must match the channel
// allocation whenever the y region is read (chan != NULL and no loopback rows).
static inline struct ggml_tensor * ggml_moe_wait_combine(struct ggml_context * ctx,
        struct ggml_tensor * ex, struct ggml_tensor * slot, struct ggml_tensor * w,
        struct ggml_tensor * rows, uint32_t ring, uint32_t layer, uint32_t flags,
        uint32_t timeout_us, uint32_t t_max, uint32_t n_rings,
        const void * chan) {

    GGML_ASSERT(ex != NULL && ex->type == GGML_TYPE_F32 && ex->ne[2] == slot->ne[1] && ex->ne[3] == 1);
    GGML_ASSERT(slot != NULL && slot->type == GGML_TYPE_I32 && slot->ne[2] == 1 && slot->ne[3] == 1);
    GGML_ASSERT(w == NULL || (w->type == GGML_TYPE_F32 && w->ne[0] == slot->ne[0] && w->ne[1] == slot->ne[1]));
    GGML_ASSERT(rows == NULL || (rows->type == GGML_TYPE_F32 && rows->ne[0] == ex->ne[0] &&
                                 rows->ne[1] == ex->ne[1] && rows->ne[2] == ex->ne[2]));
    GGML_ASSERT(w != NULL || rows != NULL || chan != NULL);
    GGML_ASSERT((w != NULL) == ((flags & GGML_MOE_WAIT_WEIGHTED) != 0));
    GGML_ASSERT(n_rings >= ring);
    GGML_ASSERT(t_max >= (uint64_t) slot->ne[1]);

    const int64_t d = ex->ne[0];
    const int64_t k = slot->ne[0];
    const int64_t t = slot->ne[1];

    struct ggml_tensor * args[4] = { ex, slot, w, rows };
    int n_args = 2 + (w != NULL ? 1 : 0) + (rows != NULL ? 1 : 0);

    struct ggml_tensor * op = ggml_custom_4d(ctx, GGML_TYPE_F32,
        d, w != NULL ? 1 : k, t, 1, args, n_args, NULL, GGML_N_TASKS_MAX,
        ggml_tt_op_id(GGML_TT_OP_MOE_WAIT_COMBINE));

    op->op_params[GGML_INTERNAL_OP_PARAMS + 0] = (int32_t) ring;
    op->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) flags;
    op->op_params[GGML_INTERNAL_OP_PARAMS + 2] = (int32_t) timeout_us;
    op->op_params[GGML_INTERNAL_OP_PARAMS + 3] = (int32_t) layer;
    ggml_moe_pool_set_chan(op, chan);
    op->op_params[GGML_INTERNAL_OP_PARAMS + 6] = (int32_t) t_max;
    op->op_params[GGML_INTERNAL_OP_PARAMS + 7] = (int32_t) n_rings;
    return op;
}

// The output is a placeholder; cnt is updated in place and must be expanded in the graph.
static inline struct ggml_tensor * ggml_moe_route_count(struct ggml_context * ctx,
        struct ggml_tensor * sel, struct ggml_tensor * cnt, uint32_t layer, uint32_t n_expert) {
    GGML_ASSERT(sel != NULL && sel->type == GGML_TYPE_I32);
    GGML_ASSERT(cnt != NULL && cnt->type == GGML_TYPE_I32);
    GGML_ASSERT((uint64_t)cnt->ne[0]*cnt->ne[1]*cnt->ne[2]*cnt->ne[3] == n_expert);

    struct ggml_tensor * args[2] = { sel, cnt };
    struct ggml_tensor * op = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 2, NULL, GGML_N_TASKS_MAX,
        ggml_tt_op_id(GGML_TT_OP_MOE_ROUTE_COUNT));
    op->op_params[GGML_INTERNAL_OP_PARAMS + 0] = (int32_t) layer;
    op->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) n_expert;
    return op;
}

#ifdef __cplusplus
}
#endif
