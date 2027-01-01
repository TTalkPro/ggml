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

#include <math.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// op ids

#define GGML_TT_OP_DYN_CONV2     "tt_dyn_conv2"
#define GGML_TT_OP_CANDIDATE_PATH "tt_candidate_path"
#define GGML_TT_OP_QWEN4_HC_READ "tt_qwen4_hc_read"
#define GGML_TT_OP_Q8_HEAD_SCREEN "tt_q8_head_screen"
#define GGML_TT_OP_GDN_STEP      "tt_gdn_step"
#define GGML_TT_OP_MOE_FFN       "tt_moe_ffn"
#define GGML_TT_OP_SOL_ATTN      "tt_sol_attn"
#define GGML_TT_OP_ADALN         "tt_adaln"
#define GGML_TT_OP_H3V_QKV_PREP  "tt_h3v_qkv_prep"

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
    GGML_TT_PARAM_HS_N_IN  = 0, // tt_q8_head_screen: the input dimension
    GGML_TT_PARAM_HS_FLAGS = 1, // tt_q8_head_screen: bit 0 = the log-sum-exp row
    GGML_TT_PARAM_GDN_HK      = 0, // tt_gdn_step: the number of q/k heads
    GGML_TT_PARAM_GDN_HV      = 1, // tt_gdn_step: the number of v heads
    GGML_TT_PARAM_GDN_KD      = 2, // tt_gdn_step: the q/k head size
    GGML_TT_PARAM_GDN_CONV_K  = 3, // tt_gdn_step: the conv kernel length
    GGML_TT_PARAM_GDN_EPS_L2  = 4, // tt_gdn_step: the l2 norm eps (f32 bits)
    GGML_TT_PARAM_GDN_EPS_NORM  = 5, // tt_gdn_step: the output rmsnorm eps (f32 bits)
    GGML_TT_PARAM_GDN_GATE    = 6, // tt_gdn_step: 0 = sigmoid gate, 1 = silu gate
    GGML_TT_PARAM_GDN_MODE    = 7, // tt_gdn_step: 0 = inplace states, 1 = read-only states
    GGML_TT_PARAM_FFN_T_MAX   = 0, // tt_moe_ffn: the token capacity of the node (<= 8)
    GGML_TT_PARAM_FFN_FLAGS   = 1, // tt_moe_ffn: bit 0 = the shared expert is present
    GGML_TT_PARAM_MOE_RING    = 0, // tt_moe_*: the ring sequence number
    GGML_TT_PARAM_MOE_FLAGS   = 1, // tt_moe_*: operation flags
    GGML_TT_PARAM_MOE_LAYER   = 2, // tt_moe_*: the layer
    GGML_TT_PARAM_MOE_TIMEOUT = 2, // tt_moe_wait_combine: timeout in microseconds
    GGML_TT_PARAM_MOE_WAIT_LAYER = 3, // tt_moe_wait_combine: the layer (slot 2 is the timeout)
    GGML_TT_PARAM_MOE_T_MAX   = 6, // tt_moe_route_publish/wait_combine: the x-channel token capacity
    GGML_TT_PARAM_MOE_N_RINGS = 7, // tt_moe_route_publish/wait_combine: the channel ring count
    GGML_TT_PARAM_MOE_N_EXPERT = 1, // tt_moe_route_count: the number of experts
    GGML_TT_PARAM_SOL_BLOCK     = 0, // tt_sol_attn: the query/key block size (64 for H3)
    GGML_TT_PARAM_SOL_FLAGS     = 1, // tt_sol_attn: token_aug budget
    GGML_TT_PARAM_SOL_SINK_KV0  = 2, // tt_sol_attn: the first exact key-value block
    GGML_TT_PARAM_SOL_SINK_KV1  = 3, // tt_sol_attn: one past the last exact key-value block
    GGML_TT_PARAM_SOL_SINK_Q0   = 4, // tt_sol_attn: the first dense query block
    GGML_TT_PARAM_SOL_SINK_Q1   = 5, // tt_sol_attn: one past the last dense query block
    GGML_TT_PARAM_SOL_TAU       = 6, // tt_sol_attn: the adaptive threshold (f32 bits)
    GGML_TT_PARAM_SOL_SCALE     = 7, // tt_sol_attn: the attention scale (f32 bits)
    GGML_TT_PARAM_ADALN_B       = 0, // tt_adaln: the element offset of the row pair in the projection output
    GGML_TT_PARAM_ADALN_J       = 1, // tt_adaln: the column of the time embedding
    GGML_TT_PARAM_ADALN_D       = 2, // tt_adaln: the channel count
    GGML_TT_PARAM_ADALN_MODE    = 3, // tt_adaln: 0 = mod (x*(1+scale)+shift), 1 = gate (x + other*gate)
    GGML_TT_PARAM_ADALN_K       = 4, // tt_adaln: the reduction width (the time dim)
    GGML_TT_PARAM_ADALN_N       = 5, // tt_adaln: the width of the projection output
    GGML_TT_PARAM_QKV_PART      = 0, // tt_h3v_qkv_prep: 0 = q, 1 = k, 2 = v
    GGML_TT_PARAM_QKV_HD        = 1, // tt_h3v_qkv_prep: the head dim
    GGML_TT_PARAM_QKV_H         = 2, // tt_h3v_qkv_prep: the head count
    GGML_TT_PARAM_QKV_EPS       = 3, // tt_h3v_qkv_prep: the rms norm eps (f32 bits)
    GGML_TT_PARAM_QKV_ROT       = 4, // tt_h3v_qkv_prep: the rotated channel count (0 = no rope)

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

// tt_q8_head_screen: the screening of the q8 heads (S-66 O2)
//
// The weights of the heads are stored in the "q80p" layout (bit planes, see
// ggml_tt_q80p_pack_rows below). The op computes, for every head row and every
// token, the value of the row against the quantized activation and screens the
// rows: only the rows that can be in the top-K are computed exactly, the other
// rows get a bound that is strictly below the K-th largest value.
//
//   planes  I8  [34*n_in/32, n_rows]  the packed rows
//   x       F32 [n_in, n]              the activations, n <= 8
//   keep    I32 [n]                    how many rows are needed exactly per token
//                                      (0 = all of them, otherwise 1..64)
//
// result:
//   F32 [n_rows + (flags & 1), n]
//     out[r, t] = the exact value of the row r for the token t, or a strict upper
//                 bound of it (below the K-th largest value) if the row was screened out
//     out[n_rows, t] = an approximate log-sum-exp over the rows (only if flags & 1)

static inline struct ggml_tensor * ggml_tt_q8_head_screen(
        struct ggml_context * ctx,
        struct ggml_tensor * planes,
        struct ggml_tensor * x,
        struct ggml_tensor * keep,
        int32_t               flags) {

    GGML_ASSERT(planes != NULL && x != NULL && keep != NULL);
    GGML_ASSERT(planes->type == GGML_TYPE_I8 && x->type == GGML_TYPE_F32 && keep->type == GGML_TYPE_I32);
    GGML_ASSERT(planes->ne[0] % 34 == 0 && planes->ne[2] == 1 && planes->ne[3] == 1);
    GGML_ASSERT(x->ne[3] == 1 && keep->ne[2] == 1 && keep->ne[3] == 1);
    GGML_ASSERT(keep->ne[0] == x->ne[1] && keep->ne[1] == 1);
    GGML_ASSERT(x->ne[0] == planes->ne[0]/34*32);
    GGML_ASSERT(x->ne[1] <= 8);

    const int64_t n_rows = planes->ne[1];
    const int64_t n_in   = x->ne[0];

    struct ggml_tensor * args[3] = { planes, x, keep };

    struct ggml_tensor * out = ggml_custom_4d(
            ctx, GGML_TYPE_F32, n_rows + (flags & 1), x->ne[1], 1, 1,
            args, 3, NULL, GGML_N_TASKS_MAX, ggml_tt_op_id(GGML_TT_OP_Q8_HEAD_SCREEN));

    ggml_tt_set_param_i32(out, GGML_TT_PARAM_HS_N_IN,  (int32_t) n_in);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_HS_FLAGS, flags);

    return out;
}

// tt_gdn_step: the fused GDN single step (S-69 K5)
//
// One node runs the whole qwen4exp GDN decode step for one sequence and T <= 8 tokens:
// the causal conv of q/k/v, the SiLU activations, the q/k l2 norm, the gated delta net
// recursion and the gated rmsnorm of the output.
//
//   qkvz      [conv_dim + hv*vd, T] F32, conv_dim = 2*hk*kd + hv*vd
//             rows [0, hk*kd) = q, [hk*kd, 2*hk*kd) = k, [2*hk*kd, conv_dim) = v,
//             the rest = z (the gate, not convolved)
//   ba        [2*hv, T] F32: rows [0, hv) = beta, [hv, 2*hv) = alpha
//   conv_w    [conv_k, conv_dim] F32, row l is the input conv_k-1-l tokens back,
//             row conv_k-1 is the current token
//   consts    [2*hv + vd] F32: dt_bias [hv], a [hv] (= -exp(A_log), preloaded),
//             norm_w [vd]
//   conv_state [(conv_k-1)*conv_dim] F32: the inputs of the conv_k-1 tokens before the
//             window, oldest first (state slot l pairs with conv_w row l). In inplace
//             mode it is updated in place, in window mode it is read-only.
//   ssm_state [vd, vd, hv] F32: element (i, j, h) = S_h[i][j], i = key dim, j = value
//             dim. Inplace / read-only like conv_state.
//   pend      [conv_dim + hv*vd + 2*hv, n_pend] F32, inplace mode only: qkvz rows then
//             beta rows then alpha rows of the tokens to replay before the window
//   n_rep     [1] I32, inplace mode only: how many pending rows to replay
//
// result [hv*vd, T] F32, row h*vd + j:
//   g_h     = softplus(alpha + dt_bias_h) * a_h                      (the scalar gate)
//   S      := exp(g_h) * S;  delta = (v - S@k) * beta_h;  S += k delta^T
//   o       = (S@q) / sqrt(vd)
//   out     = rmsnorm_vd(o, eps_norm) * norm_w * gate(z_h)
// with k = l2(silu(conv(k))), q = l2(silu(conv(q))), v = silu(conv(v)).

static inline struct ggml_tensor * ggml_tt_gdn_step(
        struct ggml_context * ctx,
        struct ggml_tensor * qkvz,
        struct ggml_tensor * ba,
        struct ggml_tensor * conv_w,
        struct ggml_tensor * consts,
        struct ggml_tensor * conv_state,
        struct ggml_tensor * ssm_state,
        struct ggml_tensor * pend,
        struct ggml_tensor * n_rep,
        int32_t hk, int32_t hv, int32_t kd, int32_t vd, int32_t conv_k,
        float eps_l2, float eps_norm, int32_t gate, int32_t mode) {

    GGML_ASSERT(qkvz != NULL && ba != NULL && conv_w != NULL && consts != NULL);
    GGML_ASSERT(conv_state != NULL && ssm_state != NULL);
    GGML_ASSERT(qkvz->type == GGML_TYPE_F32 && ba->type == GGML_TYPE_F32);
    GGML_ASSERT(conv_w->type == GGML_TYPE_F32 && consts->type == GGML_TYPE_F32);
    GGML_ASSERT(conv_state->type == GGML_TYPE_F32 && ssm_state->type == GGML_TYPE_F32);
    GGML_ASSERT(hk > 0 && hv > 0 && kd > 0 && conv_k > 1);
    GGML_ASSERT(hv % hk == 0);
    GGML_ASSERT(hv >= hk);
    GGML_ASSERT(gate == 0 || gate == 1);
    GGML_ASSERT(mode == 0 || mode == 1);
    GGML_ASSERT((pend == NULL) == (n_rep == NULL));

    const int64_t conv_dim = 2*(int64_t) hk*kd + (int64_t) hv*vd;
    const int64_t t        = qkvz->ne[1];

    GGML_ASSERT(vd > 0 && t >= 1);
    GGML_ASSERT(qkvz->ne[0] == conv_dim + (int64_t) hv*vd && qkvz->ne[2] == 1 && qkvz->ne[3] == 1);
    GGML_ASSERT(ba->ne[0] == 2*(int64_t) hv && ba->ne[1] == t && ba->ne[2] == 1 && ba->ne[3] == 1);
    GGML_ASSERT(conv_w->ne[0] == conv_dim && conv_w->ne[1] == conv_k);
    GGML_ASSERT(consts->ne[0] == 2*(int64_t) hv + vd && consts->ne[1] == 1);
    GGML_ASSERT(conv_state->ne[0] == (conv_k - 1)*conv_dim && conv_state->ne[1] == 1);
    GGML_ASSERT(ssm_state->ne[0] == vd && ssm_state->ne[1] == vd &&
                ssm_state->ne[2] == hv && ssm_state->ne[3] == 1);
    if (pend != NULL) {
        GGML_ASSERT(mode == 0);
        GGML_ASSERT(n_rep->type == GGML_TYPE_I32 && n_rep->ne[0] == 1 && n_rep->ne[1] == 1);
        GGML_ASSERT(pend->ne[0] == conv_dim + (int64_t) hv*vd + 2*(int64_t) hv);
        GGML_ASSERT(pend->ne[1] >= 1 && pend->ne[2] == 1 && pend->ne[3] == 1);
    }

    struct ggml_tensor * args[8] = { qkvz, ba, conv_w, consts, conv_state, ssm_state, pend, n_rep };
    const int n_args = 6 + (pend != NULL ? 2 : 0);

    struct ggml_tensor * out = ggml_custom_4d(
            ctx, GGML_TYPE_F32, (int64_t) hv*vd, t, 1, 1,
            args, n_args, NULL, GGML_N_TASKS_MAX, ggml_tt_op_id(GGML_TT_OP_GDN_STEP));

    ggml_tt_set_param_i32(out, GGML_TT_PARAM_GDN_HK,     hk);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_GDN_HV,     hv);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_GDN_KD,     kd);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_GDN_CONV_K, conv_k);
    ggml_tt_set_param_f32(out, GGML_TT_PARAM_GDN_EPS_L2,  eps_l2);
    ggml_tt_set_param_f32(out, GGML_TT_PARAM_GDN_EPS_NORM, eps_norm);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_GDN_GATE,   gate);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_GDN_MODE,   mode);

    return out;
}

// tt_moe_ffn: the NVFP4 routed expert FFN for T <= 8 tokens (S-69 K4)
//
// One node runs the FFN of the top-k experts of T tokens and their weighted sum
// (decode step with a speculative window):
//
//   x        [d, T] F32
//   ids      [k, T] I32: the expert of slot j of token t, -1 = the slot is skipped
//   wts      [1, k, T] F32: the weight of the slot
//   gate     [d, ff, E] NVFP4: row r of expert e is gate[:, r, e]
//   up       [d, ff, E] NVFP4: like gate
//   down     [ff, d, E] NVFP4: row o of expert e is down[:, o, e]
//   scales   [3, E] F32, optional: {gate, up, down} scale of expert e, 1 if NULL
//   sh       [d, T] F32, optional: the output of the shared expert
//   sh_gate  [1, T] F32, optional: the gate of the shared expert
//
// with x16[i] = f16(x[i]) and silu(v) = v / (1 + exp(-v)):
//
//   h[r]    = f16( silu(s_g[e] * (gate_r . x16)) * (s_u[e] * (up_r . x16)) )
//   y[o, t] = sum_j wts[j, t] * s_d[e_j] * (down_o . h)  (+ sh[o, t] * sigmoid(sh_gate[t]))
//
// the slots are summed in the order j = 0..k-1, a slot with id -1 contributes
// nothing. The result is [d, T] F32.
//
// d and ff must be multiples of 256, t_max (the token capacity the node is built
// for) is at most 8. The CUDA implementation needs the result of a token to be
// independent of the other tokens in the window (bitwise T invariance).

static inline struct ggml_tensor * ggml_tt_moe_ffn(
        struct ggml_context * ctx,
        struct ggml_tensor * x,
        struct ggml_tensor * ids,
        struct ggml_tensor * wts,
        struct ggml_tensor * gate,
        struct ggml_tensor * up,
        struct ggml_tensor * down,
        struct ggml_tensor * scales,
        struct ggml_tensor * sh,
        struct ggml_tensor * sh_gate,
        int32_t t_max) {

    GGML_ASSERT(x != NULL && ids != NULL && wts != NULL);
    GGML_ASSERT(gate != NULL && up != NULL && down != NULL);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && wts->type == GGML_TYPE_F32);
    GGML_ASSERT(gate->type == GGML_TYPE_NVFP4 && up->type == GGML_TYPE_NVFP4 && down->type == GGML_TYPE_NVFP4);
    GGML_ASSERT(t_max >= 1 && t_max <= 8);
    GGML_ASSERT((sh == NULL) == (sh_gate == NULL));

    const int64_t d  = x->ne[0];
    const int64_t t  = x->ne[1];
    const int64_t k  = ids->ne[0];
    const int64_t e  = gate->ne[2];
    const int64_t ff = gate->ne[1];

    GGML_ASSERT(d >= 256 && d % 256 == 0);
    GGML_ASSERT(ff >= 256 && ff % 256 == 0);
    GGML_ASSERT(k >= 1 && e >= 1);
    GGML_ASSERT(t >= 1 && t <= t_max);
    GGML_ASSERT(x->ne[2] == 1 && x->ne[3] == 1);
    GGML_ASSERT(ids->ne[1] == t && ids->ne[2] == 1 && ids->ne[3] == 1);
    GGML_ASSERT(wts->ne[0] == 1 && wts->ne[1] == k && wts->ne[2] == t && wts->ne[3] == 1);
    GGML_ASSERT(gate->ne[0] == d && up->ne[0] == d && up->ne[1] == ff && up->ne[2] == e);
    GGML_ASSERT(gate->ne[3] == 1 && up->ne[3] == 1);
    GGML_ASSERT(down->ne[0] == ff && down->ne[1] == d && down->ne[2] == e && down->ne[3] == 1);
    if (scales != NULL) {
        GGML_ASSERT(scales->type == GGML_TYPE_F32);
        GGML_ASSERT(scales->ne[0] == 3 && scales->ne[1] == e && scales->ne[2] == 1 && scales->ne[3] == 1);
    }
    if (sh != NULL) {
        GGML_ASSERT(sh->type == GGML_TYPE_F32 && sh_gate->type == GGML_TYPE_F32);
        GGML_ASSERT(sh->ne[0] == d && sh->ne[1] == t && sh->ne[2] == 1 && sh->ne[3] == 1);
        GGML_ASSERT(sh_gate->ne[0] == 1 && sh_gate->ne[1] == t && sh_gate->ne[2] == 1 && sh_gate->ne[3] == 1);
    }

    struct ggml_tensor * args[9] = { x, ids, wts, gate, up, down, scales, sh, sh_gate };

    struct ggml_tensor * out = ggml_custom_4d(
            ctx, GGML_TYPE_F32, d, t, 1, 1,
            args, 9, NULL, GGML_N_TASKS_MAX, ggml_tt_op_id(GGML_TT_OP_MOE_FFN));

    ggml_tt_set_param_i32(out, GGML_TT_PARAM_FFN_T_MAX, t_max);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_FFN_FLAGS, sh != NULL ? 1 : 0);

    return out;
}

// tt_sol_attn: block-sparse attention with a pooled summary tail.
//
// This first private-op slice covers the H3 semantics that are expressible without a
// key-only bias: self attention (Tq == Tk), tail = true, topk_ratio = 0,
// key_bias = NULL, block_len = NULL and coarse_gate = NULL.  The inputs are the
// tensors produced by the attention builders:
//
//   q/k/v [D, H, T, N] F32 | BF16 contiguous (the kernels convert to F32 on load)
//
// (a token row is D contiguous floats and the heads of a token follow each
// other, so the unit (head h, batch n) reads its rows at (h + H*n)*D + r*D*H.)
//
// For every 64-token block b the op computes the mean K, the sum V and the mean Q.
// The routing score is the mean over live query rows of dot(q, K_mean_b - K_mean_all),
// scaled by log2(e).  Blocks above tau * sigma are exact, together with the diagonal
// band and the sink key-value/query blocks.  Non-exact blocks contribute one summary
// term to the same online softmax (summary key = block mean K, summary value = block
// sum V, weighted by the number of live rows).
//
// The output has the same shape and layout as q.  `ggml_tt_sol_attn_ext` also takes
// Comfy's token_aug budget.  With token routing, blocks unrouted by both members of
// an adjacent query-block pair leave the pooled tail and are attended row-wise.

static inline struct ggml_tensor * ggml_tt_sol_attn(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        int32_t               block,
        float                 tau,
        int32_t               sink_kv0,
        int32_t               sink_kv1,
        int32_t               sink_q0,
        int32_t               sink_q1) {

    GGML_ASSERT(q != NULL && k != NULL && v != NULL);
    GGML_ASSERT(q->type == k->type && q->type == v->type &&
           (q->type == GGML_TYPE_F32 || q->type == GGML_TYPE_BF16));
    GGML_ASSERT(q->ne[0] == k->ne[0] && q->ne[1] == k->ne[1] && q->ne[2] == k->ne[2] && q->ne[3] == k->ne[3]);
    GGML_ASSERT(v->ne[0] == k->ne[0] && v->ne[1] == k->ne[1] && v->ne[2] == k->ne[2] && v->ne[3] == k->ne[3]);
    GGML_ASSERT(q->ne[0] >= 1 && q->ne[1] >= 1 && q->ne[2] >= 1 && q->ne[3] >= 1);
    GGML_ASSERT(block >= 1 && tau >= 0.0f);
    GGML_ASSERT(sink_kv0 >= 0 && sink_kv0 <= sink_kv1);
    GGML_ASSERT(sink_q0 >= 0 && sink_q0 <= sink_q1);

    struct ggml_tensor * args[3] = { q, k, v };
    const float scale = 1.0f / sqrtf((float) q->ne[0]);

    struct ggml_tensor * out = ggml_custom_4d(
            ctx, GGML_TYPE_F32, q->ne[0], q->ne[1], q->ne[2], q->ne[3],
            args, 3, NULL, GGML_N_TASKS_MAX, ggml_tt_op_id(GGML_TT_OP_SOL_ATTN));

    ggml_tt_set_param_i32(out, GGML_TT_PARAM_SOL_BLOCK, block);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_SOL_FLAGS, 0);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_SOL_SINK_KV0, sink_kv0);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_SOL_SINK_KV1, sink_kv1);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_SOL_SINK_Q0, sink_q0);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_SOL_SINK_Q1, sink_q1);
    ggml_tt_set_param_f32(out, GGML_TT_PARAM_SOL_TAU, tau);
    ggml_tt_set_param_f32(out, GGML_TT_PARAM_SOL_SCALE, scale);

    return out;
}

// token_aug: 0, or a multiple of 64 up to 256 (Comfy's budget).  The histogram
// only decides which candidate tokens are split into the exact-stage list; the
// remaining candidates are still exact in the token-stage tail.
static inline struct ggml_tensor * ggml_tt_sol_attn_ext(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        int32_t               block,
        float                 tau,
        int32_t               sink_kv0,
        int32_t               sink_kv1,
        int32_t               sink_q0,
        int32_t               sink_q1,
        int32_t               token_aug) {
    GGML_ASSERT(token_aug >= 0 && token_aug <= 256 && token_aug % 64 == 0);
    struct ggml_tensor * out = ggml_tt_sol_attn(ctx, q, k, v, block, tau,
                                                sink_kv0, sink_kv1, sink_q0, sink_q1);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_SOL_FLAGS, token_aug);
    return out;
}

// tt_adaln: the fused AdaLN modulation of the H3 video DiT (S-88 P1)
//
//   The [D, T] tensors use the ggml layout: ne0 = D is the fastest axis, so the element
//   (c, t) is at c + t*D.
//
//   x     [D, T]  F32 | BF16   the activation: the norm output in the mod mode, the residual in the gate mode
//   w     [K, N]  F16   the adaln_proj weight, N = 18*D (the ggml layout: ne0 = K, ne1 = N)
//   t     [K, M]  F32   the time embedding (M = the unique timesteps)
//   bias  [N]    F16   the adaln_proj bias
//   other [D, T]  F32 | BF16   the gated branch (the gate mode only; NULL in the mod mode)
//
// The output has the type of x.  With a BF16 x the coefficients are still computed in
// F32 and the result is rounded once on the write (the torch bf16 elementwise convention).
//
// parameters:
//
//   b     the element offset of the row pair inside the N outputs
//   j     the column of t (the unique timestep)
//   D     the channel count
//   mode  0 = mod:  out = x*(1+scale) + shift
//         1 = gate: out = x + other*gate
//
// with
//
//   shift[c] = bias[b+c]   + sum_k w[(b+c)*K+k]   * t[k+j*K]
//   scale[c] = bias[b+D+c] + sum_k w[(b+D+c)*K+k] * t[k+j*K]
//   gate[c]  = bias[b+c]   + sum_k w[(b+c)*K+k]   * t[k+j*K]
//
// The op computes the thin projection (K = time_dim = 8, N = 18*D) and the modulation
// in one pass.  Done with plain ggml ops the projection is a [K, N] x [K, 1] product
// that cuBLAS runs as a handful of SGEMM kernels (2.4 s per step for the H3 video DiT)
// and the modulation itself is two broadcast passes over the [D, T] activation
// (4.1 s per step).  The fused kernel reads the activation once and writes the result once.

static inline struct ggml_tensor * ggml_tt_adaln(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * w,
        struct ggml_tensor  * t,
        struct ggml_tensor  * bias,
        struct ggml_tensor  * other,
        int32_t               b,
        int32_t               j,
        int32_t               D,
        int32_t               mode) {

    GGML_ASSERT(x != NULL && w != NULL && t != NULL && bias != NULL);
    GGML_ASSERT((x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16) && w->type == GGML_TYPE_F16 && t->type == GGML_TYPE_F32);
    GGML_ASSERT(bias->type == GGML_TYPE_F16);
    GGML_ASSERT(mode == 0 || mode == 1);
    GGML_ASSERT(other == NULL || other->type == x->type);
    GGML_ASSERT(other == NULL || (other->ne[0] == x->ne[0] && other->ne[1] == x->ne[1]));
    GGML_ASSERT(x->ne[2] == 1 && x->ne[3] == 1);

    struct ggml_tensor * args[5] = { x, w, t, bias, other };
    const int n_args = other != NULL ? 5 : 4;

    struct ggml_tensor * out = ggml_custom_4d(
            ctx, x->type, x->ne[0], x->ne[1], 1, 1,
            args, n_args, NULL, GGML_N_TASKS_MAX, ggml_tt_op_id(GGML_TT_OP_ADALN));

    ggml_tt_set_param_i32(out, GGML_TT_PARAM_ADALN_B,    b);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_ADALN_J,    j);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_ADALN_D,    D);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_ADALN_MODE, mode);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_ADALN_K,    (int32_t) w->ne[0]);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_ADALN_N,    (int32_t) w->ne[1]);

    return out;
}

// tt_h3v_qkv_prep: rms-norm + half-plane RoPE + head layout for the H3 video DiT.
//
//   qkv  [3*H*HD, L]  F32 | BF16  the qkv projection output (H*HD channels per token)
//   norm [HD]         F32 | BF16  the q/k rms-norm weights (NULL for part 2)
//   cos  [ROT/2, L]   F32 | BF16  the RoPE cosine table (NULL when ROT == 0)
//   sin  [ROT/2, L]   F32 | BF16  the RoPE sine table (NULL when ROT == 0)
//
// The output is exactly the layout consumed by ggml_flash_attn_ext:
//
//   part 0: q [HD, L, H] F32
//   part 1: k [HD, L, H] F16
//   part 2: v [HD, L, H] F16
//
// One (token, head) row is normalized in F32, the first ROT channels are rotated in F32
// and the result is rounded only on the final write.  This replaces the old graph path
// (three F32 norm kernels, seven F32 RoPE kernels and three casts/copies per block) and
// also avoids the permute+cont normally required by attention_heads.
//
// The F32 cos/sin tables are read through BF16 on q/k.  Comfy converts the tables to the
// activation dtype before RoPE; doing that in the kernel keeps the table cast out of the
// graph.  Part 2 ignores cos/sin.
static inline struct ggml_tensor * ggml_tt_h3v_qkv_prep(
        struct ggml_context * ctx,
        struct ggml_tensor  * qkv,
        struct ggml_tensor  * norm,
        struct ggml_tensor  * cos,
        struct ggml_tensor  * sin,
        int32_t               part,
        int32_t               heads,
        float                 eps,
        int32_t               rot) {

    GGML_ASSERT(qkv != NULL && (norm != NULL || part == 2));
    GGML_ASSERT((cos == NULL) == (sin == NULL));
    GGML_ASSERT(rot == 0 || cos != NULL);
    GGML_ASSERT(qkv->type == GGML_TYPE_F32 || qkv->type == GGML_TYPE_BF16);
    if (norm != NULL) {
        GGML_ASSERT(norm->type == GGML_TYPE_F32 || norm->type == GGML_TYPE_BF16);
    }
    GGML_ASSERT(part >= 0 && part <= 2);
    GGML_ASSERT(qkv->ne[2] == 1 && qkv->ne[3] == 1);

    const int64_t hd = norm->ne[0];
    const int64_t inner = heads * hd;
    const int64_t L = qkv->ne[1];
    GGML_ASSERT(qkv->ne[0] == 3*inner);
    GGML_ASSERT(rot % 2 == 0 && rot <= hd);
    if (cos != NULL && part != 2) {
        GGML_ASSERT(cos->ne[0] == rot/2 && cos->ne[1] == L);
        GGML_ASSERT(sin->ne[0] == rot/2 && sin->ne[1] == L);
        GGML_ASSERT((cos->type == GGML_TYPE_F32 || cos->type == GGML_TYPE_BF16) &&
                    cos->type == sin->type);
    }

    const enum ggml_type out_type = part == 0 ? GGML_TYPE_F32 : GGML_TYPE_F16;

    struct ggml_tensor * args[4] = { qkv, norm, cos, sin };

    struct ggml_tensor * out = ggml_custom_4d(
            ctx, out_type, hd, L, heads, 1,
            args, 4, NULL, GGML_N_TASKS_MAX, ggml_tt_op_id(GGML_TT_OP_H3V_QKV_PREP));

    ggml_tt_set_param_i32(out, GGML_TT_PARAM_QKV_PART, part);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_QKV_HD,   (int32_t) hd);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_QKV_H,    heads);
    ggml_tt_set_param_f32(out, GGML_TT_PARAM_QKV_EPS,  eps);
    ggml_tt_set_param_i32(out, GGML_TT_PARAM_QKV_ROT,  rot);

    return out;
}

// The q80p layout: the Q8_0 rows are stored as bit planes so that the screening
// only has to read the most significant bits of the weights.
//
// One row of n_in elements (n_in % 32 == 0, NB = n_in/32 blocks) occupies 34*NB bytes:
//
//   [0,  2*NB)      NB fp16 scales, one per block
//   [2*NB, 18*NB)   plane A: per block 16 bytes, byte j holds the bits 2..5 of u
//                   for the elements 2j (low nibble) and 2j+1 (high nibble)
//   [18*NB, 26*NB)  plane B: per block 8 bytes, byte j holds the bits 6..7 of u
//                   for the elements 4j+k at the bit positions 2k
//   [26*NB, 34*NB)  plane C: per block 8 bytes, the bits 0..1 of u, the same order
//
// u = q + 128, q being the int8 value of the Q8_0 block. The screening reads the
// scales and the planes A and B (26*NB bytes), the exact computation reads all of them.

#define GGML_TT_Q80P_BYTES_PER_ROW(n_in) ((n_in)/32*34)

// Q8_0 rows <-> q80p rows. The number of bytes does not change, but the two buffers
// must be different (the transformation is not a permutation of the bytes).
static inline void ggml_tt_q80p_pack_rows(void * dst, const void * src, int64_t n_in, int64_t n_rows) {
    GGML_ASSERT(n_in % 32 == 0);

    const int64_t nb = n_in/32;
    const uint8_t * q = (const uint8_t *) src;
    uint8_t * out = (uint8_t *) dst;

    for (int64_t r = 0; r < n_rows; r++) {
        const uint8_t * row = q + r*nb*34;
        uint8_t * dst_row = out + r*nb*34;

        for (int64_t b = 0; b < nb; b++) {
            const int8_t * qs = (const int8_t *) (row + b*34 + 2);

            // the scales are gathered at the start of the row
            dst_row[2*b + 0] = row[b*34 + 0];
            dst_row[2*b + 1] = row[b*34 + 1];

            uint8_t * pa = dst_row + 2*nb + b*16;
            uint8_t * pb = dst_row + 2*nb + 16*nb + b*8;
            uint8_t * pc = dst_row + 2*nb + 24*nb + b*8;

            for (int j = 0; j < 16; j++) {
                const int u0 = (uint8_t) qs[2*j  ] + 128;
                const int u1 = (uint8_t) qs[2*j+1] + 128;
                pa[j] = (uint8_t) (((u0 >> 2) & 0xF) | (((u1 >> 2) & 0xF) << 4));
            }
            for (int j = 0; j < 8; j++) {
                uint8_t hb = 0;
                uint8_t lb = 0;
                for (int k = 0; k < 4; k++) {
                    const int u = (uint8_t) qs[4*j + k] + 128;
                    hb |= (uint8_t) (((u >> 6) & 0x3) << (2*k));
                    lb |= (uint8_t) ((u & 0x3) << (2*k));
                }
                pb[j] = hb;
                pc[j] = lb;
            }
        }
    }
}

static inline void ggml_tt_q80p_unpack_rows(void * dst, const void * src, int64_t n_in, int64_t n_rows) {
    GGML_ASSERT(n_in % 32 == 0);

    const int64_t nb = n_in/32;
    const uint8_t * in = (const uint8_t *) src;
    uint8_t * out = (uint8_t *) dst;

    for (int64_t r = 0; r < n_rows; r++) {
        const uint8_t * row = in + r*nb*34;
        uint8_t * dst_row = out + r*nb*34;

        for (int64_t b = 0; b < nb; b++) {
            const uint8_t * pa = row + 2*nb + b*16;
            const uint8_t * pb = row + 2*nb + 16*nb + b*8;
            const uint8_t * pc = row + 2*nb + 24*nb + b*8;

            // the scale of the block
            dst_row[b*34 + 0] = row[2*b + 0];
            dst_row[b*34 + 1] = row[2*b + 1];

            int8_t * qs = (int8_t *) (dst_row + b*34 + 2);

            for (int i = 0; i < 32; i++) {
                const int nib = (i % 2) == 0 ? (pa[i/2] & 0xF) : (pa[i/2] >> 4);
                const int hb  = (pb[i/4] >> (2*(i % 4))) & 0x3;
                const int lb  = (pc[i/4] >> (2*(i % 4))) & 0x3;
                const int u   = (nib << 2) | (hb << 6) | lb;
                qs[i] = (int8_t) (u - 128);
            }
        }
    }
}

#ifdef __cplusplus
}
#endif
