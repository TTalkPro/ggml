#include "tt-ops.h"

#include "ggml-tt.h"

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
