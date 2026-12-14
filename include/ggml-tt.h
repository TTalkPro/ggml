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

#define GGML_TT_OP_DYN_CONV2     "tt_dyn_conv2"
#define GGML_TT_OP_CANDIDATE_PATH "tt_candidate_path"
#define GGML_TT_OP_QWEN4_HC_READ "tt_qwen4_hc_read"

// parameter slots: op_params[GGML_INTERNAL_OP_PARAMS + slot]
//
// The internal ops have GGML_INTERNAL_OP_PARAMS (== 8) int32 slots available.

enum ggml_tt_param_slot {
    GGML_TT_PARAM_GROUP   = 0, // tt_dyn_conv2: number of groups (H / group == group size)
    GGML_TT_PARAM_HALF    = 1, // tt_dyn_conv2: 0 = prepare half, 1 = finalize half
    GGML_TT_PARAM_MODE    = 2, // tt_dyn_conv2: 0 = set, 1 = add
    GGML_TT_PARAM_SEG_LEN = 3, // tt_dyn_conv2: rows per segment, 0 = the whole block is one segment
    GGML_TT_PARAM_HR_MODE  = 0, // tt_qwen4_hc_read: enum ggml_tt_hc_mode
    GGML_TT_PARAM_HR_FLAGS = 1, // tt_qwen4_hc_read: bit 0 = the shared expert is present
    GGML_TT_PARAM_HR_R_INJ = 2, // tt_qwen4_hc_read: r_inj
    GGML_TT_PARAM_HR_EPS   = 3, // tt_qwen4_hc_read: eps (f32 bits)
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

static inline void ggml_tt_set_param_f32(struct ggml_tensor * t, enum ggml_tt_param_slot slot, float v) {
    GGML_ASSERT((int) slot < GGML_TT_PARAM_N_SLOTS);
    memcpy(&t->op_params[GGML_INTERNAL_OP_PARAMS + (int) slot], &v, sizeof(v));
}

static inline float ggml_tt_get_param_f32(const struct ggml_tensor * t, enum ggml_tt_param_slot slot) {
    GGML_ASSERT((int) slot < GGML_TT_PARAM_N_SLOTS);
    float v;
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

// tt_candidate_path: the greedy selector of the draft model
//
//   lp     [K, P]      F32            the raw scores of the candidates
//   cand   [K, P]      I32            the draft vocabulary rows of the candidates
//   h      [R, P]      F32            the selector projection
//   pred   [R, rows]   BF16 or F32    the codebook table (the rows are draft vocabulary rows)
//   succ   [R, rows]   BF16 or F32    the codebook table
//   anchor [1]         I32            the row of the anchor
//
// result: [P, 2] F32
//   out[p, 0] = the draft vocabulary row that was selected
//   out[p, 1] = the confidence 1 / sum_k exp(score_k - score_max)
//
// with
//   v_k     = sum_i pred[i, prev] * h[i, p] * succ[i, cand[k, p]]   (i ascending)
//   score_k = lp[k, p] + v_k
//   k*      = argmax_k score_k (the smallest k on a tie)
//   prev    = cand[k*, p]
//
// a candidate with cand[k, p] < 0 has the score -inf and is skipped.

static inline struct ggml_tensor * ggml_tt_candidate_path(
        struct ggml_context * ctx,
        struct ggml_tensor  * lp,
        struct ggml_tensor  * cand,
        struct ggml_tensor  * h,
        struct ggml_tensor  * pred,
        struct ggml_tensor  * succ,
        struct ggml_tensor  * anchor) {

    GGML_ASSERT(lp != NULL && cand != NULL && h != NULL && pred != NULL && succ != NULL && anchor != NULL);
    GGML_ASSERT(lp->type == GGML_TYPE_F32);
    GGML_ASSERT(cand->type == GGML_TYPE_I32);
    GGML_ASSERT(h->type == GGML_TYPE_F32);
    GGML_ASSERT(anchor->type == GGML_TYPE_I32);
    GGML_ASSERT(pred->type == succ->type);
    GGML_ASSERT(pred->type == GGML_TYPE_BF16 || pred->type == GGML_TYPE_F32);

    const int64_t K = lp->ne[0];
    const int64_t P = lp->ne[1];
    const int64_t R = h->ne[0];

    GGML_ASSERT(cand->ne[0] == K && cand->ne[1] == P);
    GGML_ASSERT(h->ne[1] == P);
    GGML_ASSERT(pred->ne[0] == R && succ->ne[0] == R && succ->ne[1] == pred->ne[1]);

    struct ggml_tensor * args[6] = { lp, cand, h, pred, succ, anchor };

    // the op is sequential over P, it is not split over the CPU threads
    return ggml_custom_4d(
            ctx, GGML_TYPE_F32, P, 2, 1, 1,
            args, 6, NULL, 1, ggml_tt_op_id(GGML_TT_OP_CANDIDATE_PATH));
}

// tt_qwen4_hc_read: the read side of the hyper connection head of qwen4exp
// (designs/private-ops.md §3.2 O1).
//
//   r        [d, hc, n]         F32   the residual streams
//   b        see mode           F32   BLOCK: bo [d, n], the output of the block
//                                       PARTS: parts [d, k, n], the outputs of the routed experts
//                                       NONE: NULL
//   inj_prev [hc, n]            F32   the injection of the previous read (may be a strided view,
//                                      only ne[0] has to be contiguous), NONE: NULL
//   w        [k, n]             F32   the routing weights (PARTS)
//   shared   [d, n]             F32   the output of the shared expert (PARTS, optional)
//   sg       [1, n]             F32   the gate of the shared expert (PARTS, optional)
//   w_norm   [d*hc]             F32   the norm weight, the position i = c + s*d belongs to stream s
//   w_down   [hc*d, r_lo+r_inj] Q8_0 / BF16 / F16 / F32
//   w_up     [r_lo, hc*d]       Q8_0 / BF16 / F16 / F32
//
// per token (s = stream, c = channel, j = expert, l = 0..r_lo-1, q = 0..r_inj-1):
//
//   bo[c]     = sum_j w[j]*parts[c, j] (+ sg*shared[c])           (PARTS)
//   R'[c, s]  = r[c, s] + bo[c] * 2*sigmoid(inj_prev[s]/hc)
//   rs[s]     = 1 / sqrt(mean_c(R'[c, s]^2) + eps)
//   xn[i]     = R'[c, s] * rs[s] * w_norm[i],  i = c + s*d
//   di[m]     = sum_i w_down[m, i] * xn[i]
//   lo[l]     = silu(di[l] / hc)
//   inj[q]    = di[r_lo + q]                                       (written as inj_out[q])
//   gate[c,s] = sum_l w_up[i, l] * lo[l],  i = c + s*d
//   mixed[c]  = (1/hc) * sum_s xn[c, s] * sigmoid(gate[c, s])
//
// the output is one flat F32 tensor, per token t the blocks are
//
//   [ mixed d*n | r' hc*d*n | inj hc*n | lo r_lo*n | rs hc*n ]
//
//   mixed[t*d + c]   r'[t*hc*d + c + s*d]   inj[t*hc + q]   lo[t*r_lo + l]   rs[t*hc + s]
//
// r_inj <= hc, the injection is one value per stream. Every token is independent, the result
// does not depend on n.

enum ggml_tt_hc_mode { GGML_TT_HC_NONE = 0, GGML_TT_HC_BLOCK = 1, GGML_TT_HC_PARTS = 2 };

static inline struct ggml_tensor * ggml_tt_qwen4_hc_read(
        struct ggml_context *     ctx,
        struct ggml_tensor *      r,
        struct ggml_tensor *      b,
        struct ggml_tensor *      inj_prev,
        struct ggml_tensor *      w,
        struct ggml_tensor *      shared,
        struct ggml_tensor *      sg,
        struct ggml_tensor *      w_norm,
        struct ggml_tensor *      w_down,
        struct ggml_tensor *      w_up,
        int32_t                   r_inj,
        float                     eps,
        enum ggml_tt_hc_mode      mode) {

    GGML_ASSERT(r != NULL && w_norm != NULL && w_down != NULL && w_up != NULL);
    GGML_ASSERT(mode == GGML_TT_HC_NONE || mode == GGML_TT_HC_BLOCK || mode == GGML_TT_HC_PARTS);
    GGML_ASSERT(r_inj >= 0 && r_inj <= r->ne[1]);
    GGML_ASSERT(r->type == GGML_TYPE_F32 && w_norm->type == GGML_TYPE_F32 && r->ne[3] == 1);
    GGML_ASSERT(w_norm->ne[0] == r->ne[0]*r->ne[1]);

    const int64_t d    = r->ne[0];
    const int64_t hc   = r->ne[1];
    const int64_t r_lo = w_up->ne[0];

    GGML_ASSERT(w_down->ne[0] == d*hc && w_down->ne[1] == r_lo + r_inj);
    GGML_ASSERT(w_up->ne[1] == d*hc);

    const bool has_shared = shared != NULL;
    GGML_ASSERT((shared == NULL) == (sg == NULL));
    GGML_ASSERT(has_shared ? mode == GGML_TT_HC_PARTS : true);

    // the inputs are packed by mode, there are no NULL holes
    struct ggml_tensor * args[9] = { 0 };
    int n_args = 0;

    args[n_args++] = r;
    if (mode == GGML_TT_HC_BLOCK) {
        GGML_ASSERT(b != NULL && inj_prev != NULL && b->type == GGML_TYPE_F32);
        GGML_ASSERT(b->ne[0] == d && b->ne[1] == r->ne[2] && b->ne[2] == 1 && b->ne[3] == 1);
        args[n_args++] = b;
        args[n_args++] = inj_prev;
    } else if (mode == GGML_TT_HC_PARTS) {
        GGML_ASSERT(b != NULL && inj_prev != NULL && w != NULL);
        GGML_ASSERT(b->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32);
        GGML_ASSERT(b->ne[0] == d && b->ne[2] == r->ne[2] && b->ne[3] == 1);
        GGML_ASSERT(w->ne[0] == b->ne[1] && w->ne[1] == r->ne[2] && w->ne[2] == 1 && w->ne[3] == 1);
        if (has_shared) {
            GGML_ASSERT(shared->type == GGML_TYPE_F32 && sg->type == GGML_TYPE_F32);
            GGML_ASSERT(shared->ne[0] == d && shared->ne[1] == r->ne[2] && shared->ne[2] == 1 && shared->ne[3] == 1);
            GGML_ASSERT(sg->ne[0] == 1 && sg->ne[1] == r->ne[2] && sg->ne[2] == 1 && sg->ne[3] == 1);
        }
        args[n_args++] = b;
        args[n_args++] = inj_prev;
        args[n_args++] = w;
    }
    args[n_args++] = w_norm;
    args[n_args++] = w_down;
    args[n_args++] = w_up;
    if (has_shared) {
        args[n_args++] = shared;
        args[n_args++] = sg;
    }

    const int64_t n = r->ne[2];

    struct ggml_tensor * out = ggml_custom_4d(
            ctx, GGML_TYPE_F32, d*n + hc*d*n + hc*n + r_lo*n + hc*n, 1, 1, 1,
            args, n_args, NULL, GGML_N_TASKS_MAX, ggml_tt_op_id(GGML_TT_OP_QWEN4_HC_READ));

    ggml_tt_set_param_i32(out, GGML_TT_PARAM_HR_MODE,  (int32_t) mode);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_HR_FLAGS, has_shared ? 1 : 0);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_HR_R_INJ, r_inj);
    ggml_tt_set_param_f32(out, GGML_TT_PARAM_HR_EPS, eps);

    return out;
}

#ifdef __cplusplus
}
#endif
