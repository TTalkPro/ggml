#pragma once

// Private operators of this fork.
//
// They are implemented as ggml "internal ops" (see ggml_custom_4d): the node is a
// GGML_OP_CUSTOM with fun == NULL and userdata pointing at the op id. The CPU backend
// implements all of them (the CPU reference defines the semantics), the CUDA backend
// implements the ones it supports.
//
// The op ids are prefixed with "tt_" so that they cannot clash with the upstream
// internal ops ("ggml_internal_*").
//
// See designs/private-ops.md for the rationale, the list of ops and the merge policy.

#include "ggml.h"

#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// op ids

#define GGML_TT_OP_DYN_CONV2 "tt_dyn_conv2"

// parameter slots: op_params[GGML_INTERNAL_OP_PARAMS + slot]
//
// The internal ops have GGML_INTERNAL_OP_PARAMS (== 8) int32 slots available.

enum ggml_tt_param_slot {
    GGML_TT_PARAM_GROUP   = 0, // tt_dyn_conv2: number of groups (H / group == group size)
    GGML_TT_PARAM_HALF    = 1, // tt_dyn_conv2: 0 = prepare half, 1 = finalize half
    GGML_TT_PARAM_MODE    = 2, // tt_dyn_conv2: 0 = set, 1 = add
    GGML_TT_PARAM_SEG_LEN = 3, // tt_dyn_conv2: rows per segment, 0 = the whole block is one segment
    GGML_TT_PARAM_N_SLOTS = 8, // number of int32 slots available
};

// the id of an internal op is stored in the node's userdata and must outlive the graph,
// the string literals that are passed here do
static inline void * ggml_tt_op_id(const char * id) {
    union { const char * c; void * v; } u;
    u.c = id;
    return u.v;
}

static inline void ggml_tt_set_param_i32(struct ggml_tensor * t, enum ggml_tt_param_slot slot, int32_t v) {
    GGML_ASSERT((int) slot < GGML_TT_PARAM_N_SLOTS);
    memcpy(&t->op_params[GGML_INTERNAL_OP_PARAMS + (int) slot], &v, sizeof(v));
}

static inline int32_t ggml_tt_get_param_i32(const struct ggml_tensor * t, enum ggml_tt_param_slot slot) {
    GGML_ASSERT((int) slot < GGML_TT_PARAM_N_SLOTS);
    int32_t v;
    memcpy(&v, &t->op_params[GGML_INTERNAL_OP_PARAMS + (int) slot], sizeof(v));
    return v;
}

// tt_dyn_conv2: the two tap dynamic convolution of DFlash 2
//
//   x    [H, B]   F32  the rows of the block
//   dyn  [4*G, B] F32  the output of kernel_projection, G = H / group
//   base [H, 4]   F32  the base weights of the two taps
//   acc  [H, B]   F32  optional (mode == add): the accumulator the result is added to
//
// result:
//   out[t, c] = (base[c, 2h]   + dyn[2h*G + c/group, t]) * x[c, t]
//             + (t is not the first row of its segment
//                ? (base[c, 2h+1] + dyn[2h*G + G + c/group, t]) * x[c, t-1]
//                : 0)
// with mode == add the accumulator is added to that.
//
// The same formula is used by basalt (src/kernels/cuda/dense_ops_attn_prep.cuh).

static inline struct ggml_tensor * ggml_tt_dyn_conv2(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * dyn,
        struct ggml_tensor  * base,
        struct ggml_tensor  * acc,
        int32_t               group,
        int32_t               half,
        int32_t               seg_len) {

    GGML_ASSERT(x != NULL && dyn != NULL && base != NULL);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dyn->type == GGML_TYPE_F32 && base->type == GGML_TYPE_F32);
    GGML_ASSERT(x->ne[2] == 1 && x->ne[3] == 1);
    GGML_ASSERT(dyn->ne[0] == 4*(x->ne[0]/group) && dyn->ne[1] == x->ne[1]);
    GGML_ASSERT(base->ne[0] == x->ne[0] && base->ne[1] == 4);
    GGML_ASSERT(half == 0 || half == 1);

    const int n_args = acc != NULL ? 4 : 3;

    struct ggml_tensor * args[4] = { x, dyn, base, acc };

    struct ggml_tensor * out = ggml_custom_4d(
            ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], 1, 1,
            args, n_args, NULL, GGML_N_TASKS_MAX, ggml_tt_op_id(GGML_TT_OP_DYN_CONV2));

    ggml_tt_set_param_i32(out, GGML_TT_PARAM_GROUP,   group);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_HALF,    half);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_MODE,    acc != NULL ? 1 : 0);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_SEG_LEN, seg_len);

    return out;
}

#ifdef __cplusplus
}
#endif
