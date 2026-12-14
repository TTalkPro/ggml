#include "tt-ops.h"

#include "ggml-tt.h"

#include <cmath>
#include <vector>

// ggml_compute_forward_tt_dyn_conv2

void ggml_compute_forward_tt_dyn_conv2(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {

    const struct ggml_tensor * x    = dst->src[0];
    const struct ggml_tensor * dyn  = dst->src[1];
    const struct ggml_tensor * base = dst->src[2];
    const struct ggml_tensor * acc  = dst->src[3]; // optional

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(dyn->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(x));
    GGML_ASSERT(ggml_is_contiguous(dyn));
    GGML_ASSERT(ggml_is_contiguous(base));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(acc == NULL || (acc->type == GGML_TYPE_F32 && ggml_is_contiguous(acc)));

    const int32_t group   = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_GROUP);
    const int32_t half    = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_HALF);
    const int32_t mode    = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MODE);
    const int32_t seg_len = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_SEG_LEN);

    GGML_ASSERT(group > 0 && x->ne[0] % group == 0);
    GGML_ASSERT(half == 0 || half == 1);
    GGML_ASSERT(mode == 0 || mode == 1);
    GGML_ASSERT((mode == 1) == (acc != NULL));

    const int64_t H = x->ne[0];
    const int64_t B = x->ne[1];
    const int64_t G = H / group;    // group size
    const int64_t R = 4*G;          // rows of dyn

    const float * x_d    = (const float *) x->data;
    const float * dyn_d  = (const float *) dyn->data;
    const float * base_d = (const float *) base->data;
    const float * acc_d  = acc ? (const float *) acc->data : NULL;
    float       * dst_d  = (float *) dst->data;

    const int64_t n = H*B;

    const int64_t i0 = n*params->ith/params->nth;
    const int64_t i1 = n*(params->ith + 1)/params->nth;

    for (int64_t i = i0; i < i1; i++) {
        const int64_t c = i % H;    // channel
        const int64_t t = i / H;    // row of the block

        const int64_t g = c / group;

        const float w0 = base_d[c + (2*half + 0)*H];
        const float w1 = base_d[c + (2*half + 1)*H];

        const float d0 = dyn_d[2*half*G     + g + t*R];
        const float d1 = dyn_d[2*half*G + G + g + t*R];

        float v = (w0 + d0)*x_d[i];

        const bool seg_start = seg_len > 0 ? (t % seg_len == 0) : (t == 0);
        if (!seg_start) {
            v += (w1 + d1)*x_d[i - H];
        }

        if (mode == 1) {
            v += acc_d[i];
        }

        dst_d[i] = v;
    }
}

// ggml_compute_forward_tt_candidate_path

static inline float ggml_tt_get_f32(const void * data, ggml_type type, int64_t i) {
    if (type == GGML_TYPE_BF16) {
        return ggml_bf16_to_fp32(((const ggml_bf16_t *) data)[i]);
    }
    return ((const float *) data)[i];
}

void ggml_compute_forward_tt_candidate_path(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {

    const struct ggml_tensor * lp     = dst->src[0];
    const struct ggml_tensor * cand   = dst->src[1];
    const struct ggml_tensor * h      = dst->src[2];
    const struct ggml_tensor * pred   = dst->src[3];
    const struct ggml_tensor * succ   = dst->src[4];
    const struct ggml_tensor * anchor = dst->src[5];

    GGML_ASSERT(lp->type == GGML_TYPE_F32);
    GGML_ASSERT(cand->type == GGML_TYPE_I32);
    GGML_ASSERT(h->type == GGML_TYPE_F32);
    GGML_ASSERT(anchor->type == GGML_TYPE_I32);
    GGML_ASSERT(pred->type == succ->type);
    GGML_ASSERT(pred->type == GGML_TYPE_BF16 || pred->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(lp));
    GGML_ASSERT(ggml_is_contiguous(cand));
    GGML_ASSERT(ggml_is_contiguous(h));
    GGML_ASSERT(ggml_is_contiguous(pred));
    GGML_ASSERT(ggml_is_contiguous(succ));
    GGML_ASSERT(ggml_is_contiguous(anchor));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t K    = lp->ne[0];
    const int64_t P    = lp->ne[1];
    const int64_t R    = h->ne[0];
    const int64_t rows = pred->ne[1];

    GGML_ASSERT(cand->ne[0] == K && cand->ne[1] == P);
    GGML_ASSERT(h->ne[1] == P);
    GGML_ASSERT(pred->ne[0] == R && succ->ne[0] == R && succ->ne[1] == rows);
    GGML_ASSERT(dst->ne[0] == P && dst->ne[1] == 2);

    // the op is sequential over P
    if (params->ith != 0) {
        return;
    }

    const float   * lp_d     = (const float *) lp->data;
    const int32_t * cand_d   = (const int32_t *) cand->data;
    const float   * h_d      = (const float *) h->data;
    const int32_t * anchor_d = (const int32_t *) anchor->data;
    float         * dst_d    = (float *) dst->data;

    std::vector<float> prod(R);
    std::vector<float> score(K);

    int64_t prev = anchor_d[0];

    for (int64_t p = 0; p < P; p++) {
        for (int64_t i = 0; i < R; i++) {
            prod[i] = ggml_tt_get_f32(pred->data, pred->type, i + prev*rows) * h_d[i + p*R];
        }

        int64_t best_k = -1;
        float   best_score = 0.0f;

        for (int64_t k = 0; k < K; k++) {
            const int64_t c = cand_d[k + p*K];
            if (c < 0) {
                score[k] = -INFINITY;
                continue;
            }
            float v = 0.0f;
            for (int64_t i = 0; i < R; i++) {
                v += prod[i] * ggml_tt_get_f32(succ->data, succ->type, i + c*rows);
            }
            score[k] = lp_d[k + p*K] + v;
            if (best_k < 0 || score[k] > best_score) {
                best_k     = k;
                best_score = score[k];
            }
        }

        if (best_k < 0) {
            // no valid candidate
            dst_d[p]     = 0.0f;
            dst_d[P + p] = 0.0f;
            continue;
        }

        float sum = 0.0f;
        for (int64_t k = 0; k < K; k++) {
            if (cand_d[k + p*K] < 0) {
                continue;
            }
            sum += expf(score[k] - best_score);
        }

        dst_d[p]     = (float) cand_d[best_k + p*K];
        dst_d[P + p] = 1.0f/sum;

        prev = cand_d[best_k + p*K];
    }
}
