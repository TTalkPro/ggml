#include "tt-ops.h"

#include "ggml-tt.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <vector>

static inline float tt_gdn_silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline float tt_gdn_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float tt_gdn_softplus(float x) {
    // stable above ~20, where expf overflows into the log anyway
    return x > 20.0f ? x : log1pf(expf(x));
}

// ggml_compute_forward_tt_gdn_step
//
// The CPU reference defines the semantics of the fused GDN step (S-69 K5); see
// ggml_tt_gdn_step in include/ggml-tt.h for the layout of the inputs.

void ggml_compute_forward_tt_gdn_step(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {

    if (params->ith != 0) {
        return;
    }

    const struct ggml_tensor * qkvz      = dst->src[0];
    const struct ggml_tensor * ba        = dst->src[1];
    const struct ggml_tensor * conv_w    = dst->src[2];
    const struct ggml_tensor * consts    = dst->src[3];
    struct ggml_tensor       * conv_state = dst->src[4];
    struct ggml_tensor       * ssm_state  = dst->src[5];
    const struct ggml_tensor * pend      = dst->src[6]; // optional
    const struct ggml_tensor * n_rep     = dst->src[7]; // optional

    GGML_ASSERT(qkvz->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(qkvz) && ggml_is_contiguous(ba) &&
                ggml_is_contiguous(conv_w) && ggml_is_contiguous(consts) &&
                ggml_is_contiguous(conv_state) && ggml_is_contiguous(ssm_state) &&
                ggml_is_contiguous(dst));
    GGML_ASSERT(pend == NULL || (ggml_is_contiguous(pend) && ggml_is_contiguous(n_rep)));

    const int64_t hk      = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_GDN_HK);
    const int64_t hv      = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_GDN_HV);
    const int64_t kd      = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_GDN_KD);
    const int64_t vd      = dst->ne[0] / hv;
    const int64_t conv_k  = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_GDN_CONV_K);
    const float   eps_l2  = ggml_tt_get_param_f32(dst, GGML_TT_PARAM_GDN_EPS_L2);
    const float   eps_norm = ggml_tt_get_param_f32(dst, GGML_TT_PARAM_GDN_EPS_NORM);
    const int32_t gate_f  = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_GDN_GATE);
    const int32_t mode    = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_GDN_MODE);

    const int64_t conv_dim = 2*hk*kd + hv*vd;
    const int64_t rows     = conv_dim + hv*vd;
    const int64_t t        = qkvz->ne[1];
    const bool    inplace  = mode == 0;
    const int64_t n_r      = pend != NULL ? *(const int32_t *) n_rep->data : 0;
    const int64_t n_pend   = pend != NULL ? pend->ne[1] : 0;

    GGML_ASSERT(n_r >= 0 && n_r <= n_pend);
    GGML_ASSERT(hk > 0 && hv > 0 && hv >= hk && hv % hk == 0);

    const float * xqkvz   = (const float *) qkvz->data;
    const float * xba     = (const float *) ba->data;
    const float * xconv_w = (const float *) conv_w->data;
    const float * xconsts = (const float *) consts->data;
    float * xconv_state   = (float *) conv_state->data;
    float * xssm_state    = (float *) ssm_state->data;
    float * out           = (float *) dst->data;

    const int64_t n_seq_rows = n_r + t;

    // the row of a sequence step in the pend tensor (pend rows then beta then alpha)
    auto pend_row = [&](int64_t r) { return (const float *) pend->data + r*(rows + 2*hv); };

    // per sequence step: the input rows (q|k|v) and the z rows
    auto step_x = [&](int64_t r, int64_t c) {
        return r < n_r ? pend_row(r)[c] : xqkvz[c + (r - n_r)*rows];
    };
    auto step_z = [&](int64_t r, int64_t c) {
        return r < n_r ? pend_row(r)[conv_dim + c] : xqkvz[conv_dim + c + (r - n_r)*rows];
    };
    auto step_beta = [&](int64_t r, int64_t h) {
        return r < n_r ? pend_row(r)[rows + h] : xba[h + (r - n_r)*2*hv];
    };
    auto step_alpha = [&](int64_t r, int64_t h) {
        return r < n_r ? pend_row(r)[rows + hv + h] : xba[hv + h + (r - n_r)*2*hv];
    };

    // phase 1: the conv, the SiLU and the l2 norm of q/k, the z gate and the gates
    std::vector<float> qkv(conv_dim*n_seq_rows);
    std::vector<float> zg(hv*vd*n_seq_rows);
    std::vector<float> beta_v(hv*n_seq_rows);
    std::vector<float> gate_v(hv*n_seq_rows);

    for (int64_t r = 0; r < n_seq_rows; r++) {
        for (int64_t c = 0; c < conv_dim; c++) {
            float acc = 0.0f;
            for (int64_t l = 0; l < conv_k; l++) {
                const float xv = l < conv_k - 1 ? xconv_state[l*conv_dim + c] : step_x(r, c);
                acc += xconv_w[c + l*conv_dim]*xv;
            }
            qkv[c + r*conv_dim] = tt_gdn_silu(acc);

            if (inplace) {
                for (int64_t l = 0; l < conv_k - 2; l++) {
                    xconv_state[l*conv_dim + c] = xconv_state[(l + 1)*conv_dim + c];
                }
                xconv_state[(conv_k - 2)*conv_dim + c] = step_x(r, c);
            }
        }

        for (int64_t i = 0; i < hv*vd; i++) {
            const float z = step_z(r, i);
            zg[i + r*hv*vd] = gate_f ? tt_gdn_silu(z) : tt_gdn_sigmoid(z);
        }

        for (int64_t h = 0; h < hv; h++) {
            beta_v[h + r*hv] = tt_gdn_sigmoid(step_beta(r, h));
            gate_v[h + r*hv] = tt_gdn_softplus(step_alpha(r, h) + xconsts[h]) * xconsts[hv + h];
        }
    }

    // the l2 norm of the q and k heads
    for (int64_t h = 0; h < 2*hk; h++) {
        const int64_t base = h*kd;
        for (int64_t r = 0; r < n_seq_rows; r++) {
            float ss = 0.0f;
            for (int64_t i = 0; i < kd; i++) {
                const float v = qkv[base + i + r*conv_dim];
                ss += v*v;
            }
            const float inv = 1.0f / sqrtf(ss + eps_l2);
            for (int64_t i = 0; i < kd; i++) {
                qkv[base + i + r*conv_dim] *= inv;
            }
        }
    }

    // phase 2: the recursion and the gated rmsnorm, one v head at a time
    const float scale = 1.0f / sqrtf((float) vd);
    std::vector<float> s(vd*vd);
    std::vector<float> o(vd);

    for (int64_t h = 0; h < hv; h++) {
        const int64_t khead = h / (hv/hk);
        const int64_t q_base = khead*kd;
        const int64_t k_base = hk*kd + khead*kd;
        const int64_t v_base = 2*hk*kd + h*vd;

        float * sh = xssm_state + h*vd*vd;
        memcpy(s.data(), sh, vd*vd*sizeof(float));

        for (int64_t r = 0; r < n_seq_rows; r++) {
            const float * q_h = &qkv[q_base + r*conv_dim];
            const float * k_h = &qkv[k_base + r*conv_dim];
            const float * v_h = &qkv[v_base + r*conv_dim];
            const float * zg_h = &zg[h*vd + r*hv*vd];
            const float  g    = expf(gate_v[h + r*hv]);
            const float  beta = beta_v[h + r*hv];

            for (int64_t j = 0; j < vd; j++) {
                float kv = 0.0f;
                for (int64_t i = 0; i < vd; i++) {
                    kv += s[i*vd + j]*k_h[i];
                }
                const float delta = (v_h[j] - g*kv)*beta;
                for (int64_t i = 0; i < vd; i++) {
                    s[i*vd + j] = g*s[i*vd + j] + k_h[i]*delta;
                }
            }

            if (r >= n_r) {
                float ss = 0.0f;
                for (int64_t j = 0; j < vd; j++) {
                    float acc = 0.0f;
                    for (int64_t i = 0; i < vd; i++) {
                        acc += s[i*vd + j]*q_h[i];
                    }
                    o[j] = acc*scale;
                    ss += o[j]*o[j];
                }
                const float inv = 1.0f / sqrtf(ss/vd + eps_norm);
                for (int64_t j = 0; j < vd; j++) {
                    out[(h*vd + j) + (r - n_r)*(hv*vd)] = o[j]*inv*xconsts[2*hv + j]*zg_h[j];
                }
            }
        }

        if (inplace) {
            memcpy(sh, s.data(), vd*vd*sizeof(float));
        }
    }
}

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

    GGML_ASSERT(cand->ne[0] == K && cand->ne[1] == P);
    GGML_ASSERT(h->ne[1] == P);
    GGML_ASSERT(pred->ne[0] == R && succ->ne[0] == R && succ->ne[1] == pred->ne[1]);
    GGML_ASSERT(dst->ne[0] == P && dst->ne[1] == 2);

    // the codebook tables are [R, rows]: the row stride is R, not rows (see the CUDA kernel)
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
            prod[i] = ggml_tt_get_f32(pred->data, pred->type, i + prev*R) * h_d[i + p*R];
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
                v += prod[i] * ggml_tt_get_f32(succ->data, succ->type, i + c*R);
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

// ggml_compute_forward_tt_qwen4_hc_read

static inline float ggml_tt_sigmoid(float x) {
    return 1.0f/(1.0f + expf(-x));
}

static inline float ggml_tt_silu(float x) {
    return x/(1.0f + expf(-x));
}

// one row of a weight matrix as f32
static void ggml_tt_row_to_float(const void * row, ggml_type type, float * dst, int64_t n) {
    switch (type) {
        case GGML_TYPE_F32:
            memcpy(dst, row, n*sizeof(float));
            break;
        case GGML_TYPE_F16:
            ggml_fp16_to_fp32_row((const ggml_fp16_t *) row, dst, n);
            break;
        case GGML_TYPE_BF16:
            ggml_bf16_to_fp32_row((const ggml_bf16_t *) row, dst, n);
            break;
        case GGML_TYPE_Q8_0:
            dequantize_row_q8_0((const block_q8_0 *) row, dst, n);
            break;
            case GGML_TYPE_Q5_0:
                dequantize_row_q5_0((const block_q5_0 *) row, dst, n);
                break;
        default:
            GGML_ABORT("tt_qwen4_hc_read: unsupported weight type %s\n", ggml_type_name(type));
    }
}

void ggml_compute_forward_tt_qwen4_hc_read(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {

    const int32_t mode = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_HR_MODE);
    const int32_t flags = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_HR_FLAGS);
    const int32_t r_inj = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_HR_R_INJ);
    const float   eps = ggml_tt_get_param_f32(dst, GGML_TT_PARAM_HR_EPS);
    const bool    has_shared = (flags & 1) != 0;

    GGML_ASSERT(mode == GGML_TT_HC_NONE || mode == GGML_TT_HC_BLOCK || mode == GGML_TT_HC_PARTS);

    int idx = 0;
    const struct ggml_tensor * r        = dst->src[idx++];
    const struct ggml_tensor * b        = NULL;       // bo or parts
    const struct ggml_tensor * inj_prev = NULL;
    const struct ggml_tensor * w        = NULL;
    if (mode != GGML_TT_HC_NONE) {
        b        = dst->src[idx++];
        inj_prev = dst->src[idx++];
        if (mode == GGML_TT_HC_PARTS) {
            w = dst->src[idx++];
        }
    }
    const struct ggml_tensor * w_norm = dst->src[idx++];
    const struct ggml_tensor * w_down = dst->src[idx++];
    const struct ggml_tensor * w_up   = dst->src[idx++];
    const struct ggml_tensor * shared = has_shared ? dst->src[idx++] : NULL;
    const struct ggml_tensor * sg     = has_shared ? dst->src[idx++] : NULL;

    GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst));
    GGML_ASSERT(r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && r->ne[3] == 1);
    GGML_ASSERT(w_norm->type == GGML_TYPE_F32 && ggml_is_contiguous(w_norm));
    GGML_ASSERT(ggml_is_contiguous(w_down) && ggml_is_contiguous(w_up));
    GGML_ASSERT(b == NULL || (b->type == GGML_TYPE_F32 && ggml_is_contiguous(b)));
    GGML_ASSERT(w == NULL || (w->type == GGML_TYPE_F32 && ggml_is_contiguous(w)));
    GGML_ASSERT(inj_prev == NULL || (inj_prev->type == GGML_TYPE_F32 && inj_prev->nb[0] == sizeof(float)));

    const int64_t d    = r->ne[0];
    const int64_t hc   = r->ne[1];
    const int64_t n    = r->ne[2];
    const int64_t k    = w ? w->ne[0] : 0;
    const int64_t r_lo = w_up->ne[0];
    const int64_t rows = w_down->ne[1];

    GGML_ASSERT(w_down->ne[0] == d*hc && rows == r_lo + r_inj && w_up->ne[1] == d*hc);
    GGML_ASSERT(r_inj >= 0 && r_inj <= hc);
    GGML_ASSERT(inj_prev == NULL || (inj_prev->ne[0] == hc && inj_prev->ne[1] == n && inj_prev->ne[2] == 1 && inj_prev->ne[3] == 1));
    GGML_ASSERT(w_norm->ne[0] == d*hc);
    GGML_ASSERT(dst->ne[0] == d*n + hc*d*n + hc*n + r_lo*n + hc*n);

    const float *   r_d        = (const float *) r->data;
    const float *   b_d        = b ? (const float *) b->data : NULL;
    const float *   w_d        = w ? (const float *) w->data : NULL;
    const float *   shared_d   = shared ? (const float *) shared->data : NULL;
    const float *   sg_d       = sg ? (const float *) sg->data : NULL;
    const float *   w_norm_d   = (const float *) w_norm->data;
    const int64_t   inj_stride = inj_prev ? inj_prev->nb[1]/sizeof(float) : 0;
    float *         dst_d      = (float *) dst->data;

    // the output blocks
    float * mixed_d = dst_d;
    float * rp_d    = mixed_d + d*n;
    float * inj_d   = rp_d + hc*d*n;
    float * lo_d    = inj_d + hc*n;
    float * rs_d    = lo_d + r_lo*n;

    // the tokens are independent, they are split over the threads
    std::vector<float> rp(d*hc), xn(d*hc), lo(r_lo > 0 ? r_lo : 1), wrow(std::max(d*hc, r_lo));

    for (int64_t t = params->ith; t < n; t += params->nth) {
        // R'
        for (int64_t s = 0; s < hc; s++) {
            const float gate = mode == GGML_TT_HC_NONE ? 0.0f
                : 2.0f*ggml_tt_sigmoid(inj_prev ? ((const float *) inj_prev->data)[s + t*inj_stride]/hc : 0.0f);
            for (int64_t c = 0; c < d; c++) {
                const int64_t i = c + s*d;
                float v = r_d[i + t*d*hc];
                if (mode == GGML_TT_HC_BLOCK) {
                    v += b_d[c + t*d]*gate;
                } else if (mode == GGML_TT_HC_PARTS) {
                    float sum = 0.0f;
                    for (int64_t j = 0; j < k; j++) {
                        sum += w_d[j + t*k]*b_d[c + j*d + t*d*k];
                    }
                    if (has_shared) {
                        sum += sg_d[t]*shared_d[c + t*d];
                    }
                    v += sum*gate;
                }
                rp[i] = v;
            }
        }
        memcpy(rp_d + t*d*hc, rp.data(), d*hc*sizeof(float));

        // the norm of every stream and xn
        for (int64_t s = 0; s < hc; s++) {
            float sum = 0.0f;
            for (int64_t c = 0; c < d; c++) {
                const float v = rp[c + s*d];
                sum += v*v;
            }
            const float rss = 1.0f/sqrtf(sum/d + eps);
            rs_d[s + t*hc] = rss;
            for (int64_t c = 0; c < d; c++) {
                const int64_t i = c + s*d;
                xn[i] = rp[i]*rss*w_norm_d[i];
            }
        }

        // W_down: lo and inj
        for (int64_t m = 0; m < rows; m++) {
            ggml_tt_row_to_float((const char *) w_down->data + m*w_down->nb[1], w_down->type, wrow.data(), d*hc);
            float di = 0.0f;
            for (int64_t i = 0; i < d*hc; i++) {
                di += wrow[i]*xn[i];
            }
            if (m < r_lo) {
                lo[m] = ggml_tt_silu(di/hc);
                lo_d[m + t*r_lo] = lo[m];
            } else {
                inj_d[m - r_lo + t*hc] = di;
            }
        }

        // W_up and the gated mix
        for (int64_t c = 0; c < d; c++) {
            float acc = 0.0f;
            for (int64_t s = 0; s < hc; s++) {
                const int64_t i = c + s*d;
                ggml_tt_row_to_float((const char *) w_up->data + i*w_up->nb[1], w_up->type, wrow.data(), r_lo);
                float gate = 0.0f;
                for (int64_t l = 0; l < r_lo; l++) {
                    gate += wrow[l]*lo[l];
                }
                acc += xn[i]*ggml_tt_sigmoid(gate);
            }
            mixed_d[c + t*d] = acc/hc;
        }
    }

}

// ggml_compute_forward_tt_sol_attn
//
// The CPU reference defines the semantics of the block-sparse attention with a
// pooled summary tail (S-87 M3).  The first slice is self attention with the
// H3 options listed in include/ggml-tt.h.

void ggml_compute_forward_tt_sol_attn(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {

    const struct ggml_tensor * q = dst->src[0];
    const struct ggml_tensor * k = dst->src[1];
    const struct ggml_tensor * v = dst->src[2];

    GGML_ASSERT(q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F32 && v->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(q) && ggml_is_contiguous(k) && ggml_is_contiguous(v) && ggml_is_contiguous(dst));

    const int64_t d        = q->ne[0];
    const int64_t h        = q->ne[1];
    const int64_t t        = q->ne[2];
    const int64_t n        = q->ne[3];
    const int64_t block    = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_SOL_BLOCK);
    const int32_t sink_kv0 = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_SOL_SINK_KV0);
    const int32_t sink_kv1 = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_SOL_SINK_KV1);
    const int32_t sink_q0  = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_SOL_SINK_Q0);
    const int32_t sink_q1  = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_SOL_SINK_Q1);
    // Comfy stores token_aug in a dedicated plan field; our internal-op parameter
    // slots are exhausted, so the budget rides in the flags slot.
    const int32_t token_aug = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_SOL_FLAGS);
    const float   tau      = ggml_tt_get_param_f32(dst, GGML_TT_PARAM_SOL_TAU);
    const float   scale    = ggml_tt_get_param_f32(dst, GGML_TT_PARAM_SOL_SCALE);

    const int64_t nq = (t + block - 1)/block;
    const int64_t nk = nq;
    const float log2s = scale * 1.4426950408889634f;
    const float neg = -FLT_MAX;

    const float * qd = (const float *) q->data;
    const float * kd = (const float *) k->data;
    const float * vd = (const float *) v->data;
    float       * od = (float *) dst->data;

    std::vector<float> km(nk*d);
    std::vector<float> vs(nk*d);
    std::vector<float> kmean(d);
    std::vector<float> kvar(d);
    std::vector<float> qmean(d);
    std::vector<float> qmean_peer(d);
    std::vector<float> exact(nk);
    std::vector<float> acc(d);

    const int64_t units = n*h;
    for (int64_t unit = (int64_t) params->ith; unit < units; unit += params->nth) {
        const int64_t head = unit % h;
        const int64_t batch = unit / h;
        // the [D, H, T, N] layout: the unit owns D floats per token, its rows are d*h apart
        const size_t head_base = (size_t) (head + h*batch)*d;
        const size_t rs = (size_t) d*h;

        for (int64_t b = 0; b < nk; ++b) {
            const int64_t a = b*block;
            const int64_t len = std::min(block, t - a);
            float * km_b = km.data() + b*d;
            float * vs_b = vs.data() + b*d;
            for (int64_t c = 0; c < d; ++c) {
                km_b[c] = 0.0f;
                vs_b[c] = 0.0f;
            }
            for (int64_t i = 0; i < len; ++i) {
                const float * kr = kd + head_base + (size_t) (a + i)*rs;
                const float * vr = vd + head_base + (size_t) (a + i)*rs;
                for (int64_t c = 0; c < d; ++c) {
                    km_b[c] += kr[c];
                    vs_b[c] += vr[c];
                }
            }
            for (int64_t c = 0; c < d; ++c) {
                km_b[c] /= (float) len;
            }
        }

        for (int64_t c = 0; c < d; ++c) {
            float s = 0.0f;
            for (int64_t b = 0; b < nk; ++b) {
                s += km[b*d + c];
            }
            kmean[c] = s / (float) nk;
        }
        for (int64_t c = 0; c < d; ++c) {
            float s = 0.0f;
            for (int64_t b = 0; b < nk; ++b) {
                const float x = km[b*d + c] - kmean[c];
                s += x*x;
            }
            kvar[c] = s / (float) nk;
        }

        for (int64_t qb = 0; qb < nq; ++qb) {
            const int64_t qa = qb*block;
            const int64_t qlen = std::min(block, t - qa);
            for (int64_t c = 0; c < d; ++c) {
                qmean[c] = 0.0f;
                qmean_peer[c] = 0.0f;
            }
            for (int64_t i = 0; i < qlen; ++i) {
                const float * qr = qd + head_base + (size_t) (qa + i)*rs;
                for (int64_t c = 0; c < d; ++c) {
                    qmean[c] += qr[c];
                }
            }
            for (int64_t c = 0; c < d; ++c) {
                qmean[c] /= (float) qlen;
            }

            // Token routing uses the centroid of the adjacent pair of query blocks.
            // The peer's threshold/score decide whether a block unrouted here is also
            // unrouted there; only that intersection leaves the pooled tail.
            bool token_peer = token_aug > 0;
            float peer_threshold = 0.0f;
            if (token_peer) {
                const int64_t peer_qb = qb ^ 1;
                const int64_t peer_a = peer_qb*block;
                const int64_t peer_len = std::min(block, t - peer_a);
                if (peer_len <= 0) {
                    token_peer = false;
                } else {
                    for (int64_t i = 0; i < peer_len; ++i) {
                        const float * qr = qd + head_base + (size_t) (peer_a + i)*rs;
                        for (int64_t c = 0; c < d; ++c) {
                            qmean_peer[c] += qr[c];
                        }
                    }
                    for (int64_t c = 0; c < d; ++c) {
                        qmean_peer[c] /= (float) peer_len;
                    }
                    float var = 0.0f;
                    for (int64_t c = 0; c < d; ++c) {
                        var += qmean_peer[c]*qmean_peer[c]*kvar[c];
                    }
                    peer_threshold = tau*sqrtf(var*log2s*log2s + 1e-6f);
                }
            }

            float var = 0.0f;
            for (int64_t c = 0; c < d; ++c) {
                var += qmean[c]*qmean[c]*kvar[c];
            }
            const float threshold = tau*sqrtf(var*log2s*log2s + 1e-6f);

            for (int64_t kb = 0; kb < nk; ++kb) {
                float score = 0.0f;
                for (int64_t c = 0; c < d; ++c) {
                    score += qmean[c]*(km[kb*d + c] - kmean[c]);
                }
                score *= log2s;

                const int64_t band = kb - qb; // q_offset == 0
                const bool forced = (band >= -1 && band <= 1) ||
                    (kb >= sink_kv0 && kb < sink_kv1) ||
                    (qb >= sink_q0 && qb < sink_q1);
                bool is_exact = score > threshold || forced;
                if (token_peer && !is_exact) {
                    float peer_score = 0.0f;
                    for (int64_t c = 0; c < d; ++c) {
                        peer_score += qmean_peer[c]*(km[kb*d + c] - kmean[c]);
                    }
                    peer_score *= log2s;
                    const int64_t peer_band = kb - (qb ^ 1);
                    const bool peer_forced = (peer_band >= -1 && peer_band <= 1) ||
                        (kb >= sink_kv0 && kb < sink_kv1) ||
                        ((qb ^ 1) >= sink_q0 && (qb ^ 1) < sink_q1);
                    const bool peer_is_exact = peer_score > peer_threshold || peer_forced;
                    if (!peer_is_exact) {
                        is_exact = true;
                    }
                }
                exact[kb] = is_exact ? 1.0f : 0.0f;
            }

            for (int64_t qi = 0; qi < qlen; ++qi) {
                const int64_t row = qa + qi;
                const float * qr = qd + head_base + (size_t) row*rs;
                float m = neg;
                float den = 0.0f;
                float qdot_kmean = 0.0f;
                for (int64_t c = 0; c < d; ++c) {
                    acc[c] = 0.0f;
                    qdot_kmean += qr[c]*kmean[c];
                }

                for (int64_t kb = 0; kb < nk; ++kb) {
                    const int64_t a = kb*block;
                    const int64_t len = std::min(block, t - a);
                    if (exact[kb] == 0.0f) {
                        float score = 0.0f;
                        for (int64_t c = 0; c < d; ++c) {
                            score += qmean[c]*(km[kb*d + c] - kmean[c]);
                        }
                        score *= log2s;
                        if (score > m) m = score;
                        continue;
                    }
                    for (int64_t i = 0; i < len; ++i) {
                        const float * kr = kd + head_base + (size_t) (a + i)*rs;
                        float score = 0.0f;
                        for (int64_t c = 0; c < d; ++c) {
                            score += qr[c]*kr[c];
                        }
                        score = (score - qdot_kmean)*log2s;
                        if (score > m) m = score;
                    }
                }

                for (int64_t kb = 0; kb < nk; ++kb) {
                    const int64_t a = kb*block;
                    const int64_t len = std::min(block, t - a);
                    if (exact[kb] == 0.0f) {
                        float score = 0.0f;
                        for (int64_t c = 0; c < d; ++c) {
                            score += qmean[c]*(km[kb*d + c] - kmean[c]);
                        }
                        score *= log2s;
                        const float p = exp2f(score - m);
                        den += p*(float) len;
                        const float * vr = vs.data() + kb*d;
                        for (int64_t c = 0; c < d; ++c) {
                            acc[c] += p*vr[c];
                        }
                        continue;
                    }
                    for (int64_t i = 0; i < len; ++i) {
                        const float * kr = kd + head_base + (size_t) (a + i)*rs;
                        float raw = 0.0f;
                        for (int64_t c = 0; c < d; ++c) {
                            raw += qr[c]*kr[c];
                        }
                        const float score = (raw - qdot_kmean)*log2s;
                        const float p = exp2f(score - m);
                        den += p;
                        const float * vr = vd + head_base + (size_t) (a + i)*rs;
                        for (int64_t c = 0; c < d; ++c) {
                            acc[c] += p*vr[c];
                        }
                    }
                }

                float * orow = od + head_base + (size_t) row*rs;
                const float inv = den > 1e-30f ? 1.0f/den : 0.0f;
                for (int64_t c = 0; c < d; ++c) {
                    orow[c] = acc[c]*inv;
                }
            }
        }
    }
}

// ggml_compute_forward_tt_q8_head_screen

// the activation is quantized like mmvq does (q8_1: one fp16 scale per block of 32)
static void ggml_tt_q8_quant_act(
        const float * x, int64_t n_in, int64_t n,
        std::vector<int8_t> & y, std::vector<float> & dy) {

    const int64_t nb = n_in/32;

    y.resize(n_in*n);
    dy.resize(nb*n);

    for (int64_t j = 0; j < n; j++) {
        const float * xj = x + j*n_in;
        for (int64_t b = 0; b < nb; b++) {
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                amax = std::max(amax, fabsf(xj[b*32 + i]));
            }

            const float d  = amax/127.0f;
            const float id = d ? 1.0f/d : 0.0f;

            dy[b + j*nb] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(d));

            for (int i = 0; i < 32; i++) {
                float v = roundf(xj[b*32 + i]*id);
                v = std::min(127.0f, std::max(-127.0f, v));
                y[j*n_in + b*32 + i] = (int8_t) v;
            }
        }
    }
}

void ggml_compute_forward_tt_q8_head_screen(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {

    const int32_t n_in  = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_HS_N_IN);
    const int32_t flags = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_HS_FLAGS);

    const struct ggml_tensor * planes = dst->src[0];
    const struct ggml_tensor * x      = dst->src[1];
    const struct ggml_tensor * keep   = dst->src[2];

    GGML_ASSERT(planes->type == GGML_TYPE_I8 && x->type == GGML_TYPE_F32 && keep->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(planes) && ggml_is_contiguous(x));
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst));
    GGML_ASSERT(n_in % 32 == 0 && planes->ne[0] == n_in/32*34);

    const int64_t n_rows    = planes->ne[1];
    const int64_t n         = x->ne[1];
    const int64_t nb        = n_in/32;
    const int64_t row_bytes = nb*34;
    const int64_t ne0       = dst->ne[0];

    std::vector<int8_t> y;
    std::vector<float>  dy;
    ggml_tt_q8_quant_act((const float *) x->data, n_in, n, y, dy);

    float * dst_d = (float *) dst->data;

    // the lower bounds of all the rows: the threshold of a token is the k-th largest
    // of them (k == keep, 0 means that all the rows are computed exactly)
    std::vector<double> low(n_rows*n);

    {
        std::vector<uint8_t> row(row_bytes);
        std::vector<uint8_t> unpacked(row_bytes);

        for (int64_t r = 0; r < n_rows; r++) {
            memcpy(row.data(), (const uint8_t *) planes->data + r*row_bytes, row_bytes);
            ggml_tt_q80p_unpack_rows(unpacked.data(), row.data(), n_in, 1);

            for (int64_t j = 0; j < n; j++) {
                double acc = 0.0;
                for (int64_t b = 0; b < nb; b++) {
                    const uint8_t * blk = unpacked.data() + b*34;
                    const float d = ggml_fp16_to_fp32(*(const ggml_fp16_t *) blk);
                    const int8_t * qs = (const int8_t *) (blk + 2);

                    int32_t sum = 0;
                    for (int i = 0; i < 32; i++) {
                        // the screening only knows the most significant bits of the weights
                        const int q_hi = ((qs[i] + 128) & 0xFC) - 128;
                        sum += q_hi*y[j*n_in + b*32 + i];
                    }

                    const float prod = d*dy[b + j*nb]*(float) sum;
                    acc += (double) prod;
                }
                low[r + j*n_rows] = acc;
            }
        }
    }

    std::vector<double> tau(n, -INFINITY);

    for (int64_t j = 0; j < n; j++) {
        const int32_t k = ((const int32_t *) keep->data)[j];
        if (k <= 0 || n_rows < k) {
            continue;
        }

        std::vector<double> col(n_rows);
        for (int64_t r = 0; r < n_rows; r++) {
            col[r] = low[r + j*n_rows];
        }
        std::nth_element(col.begin(), col.begin() + (k - 1), col.end(), std::greater<double>());
        tau[j] = col[k - 1];
    }

    // the rows are independent, the threads split them
    {
        std::vector<uint8_t> row(row_bytes);
        std::vector<uint8_t> unpacked(row_bytes);

        for (int64_t r = params->ith; r < n_rows; r += params->nth) {
            memcpy(row.data(), (const uint8_t *) planes->data + r*row_bytes, row_bytes);
            ggml_tt_q80p_unpack_rows(unpacked.data(), row.data(), n_in, 1);

            for (int64_t j = 0; j < n; j++) {
                double acc = 0.0;
                double abs = 0.0;

                for (int64_t b = 0; b < nb; b++) {
                    const uint8_t * blk = unpacked.data() + b*34;
                    const float d = ggml_fp16_to_fp32(*(const ggml_fp16_t *) blk);
                    const int8_t * qs = (const int8_t *) (blk + 2);

                    int32_t sum  = 0;
                    int32_t suma = 0;
                    for (int i = 0; i < 32; i++) {
                        const int yv = y[j*n_in + b*32 + i];
                        sum  += qs[i]*yv;
                        suma += yv < 0 ? -yv : yv;
                    }

                    const float s = d*dy[b + j*nb];
                    const float prod = s*(float) sum;
                    const float proda = s*(float) suma;

                    acc += (double) prod;
                    abs += (double) proda;
                }

                // the upper bound: L + 3*sum(|y|)
                const double t = 3.0*abs;
                const double u = low[r + j*n_rows] + t;

                const double v = (tau[j] == -INFINITY || u >= tau[j]) ? acc : u;

                dst_d[r + j*ne0] = (float) v;
            }
        }
    }

    if (flags & 1) {
        // the log-sum-exp over the rows
        ggml_barrier(params->threadpool);

        if (params->ith == 0) {
            for (int64_t j = 0; j < n; j++) {
                const float * col = dst_d + j*ne0;

                float m = -INFINITY;
                for (int64_t r = 0; r < n_rows; r++) {
                    m = std::max(m, col[r]);
                }

                double sum = 0.0;
                for (int64_t r = 0; r < n_rows; r++) {
                    sum += exp((double) (col[r] - m));
                }

                dst_d[n_rows + j*ne0] = (float) (m + log(sum));
            }
        }
    }
}

// ggml_compute_forward_tt_moe_ffn
//
// The CPU reference defines the semantics of the routed expert FFN (S-69 K4); see
// ggml_tt_moe_ffn in include/ggml-tt.h for the layout of the inputs. The dot
// products are summed in the order of the contraction index, the h vector is
// rounded to f16 and the slots are summed in the order j = 0..k-1.

// the e2m1 values (doubled, like kvalues_fp4): the value is tt_moe_fp4[nib]*ggml_ue4m3_to_fp32(scale)
static const int8_t tt_moe_fp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

void ggml_compute_forward_tt_moe_ffn(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {

    if (params->ith != 0) {
        return;
    }

    const struct ggml_tensor * x      = dst->src[0];
    const struct ggml_tensor * ids    = dst->src[1];
    const struct ggml_tensor * wts    = dst->src[2];
    const struct ggml_tensor * gate   = dst->src[3];
    const struct ggml_tensor * up     = dst->src[4];
    const struct ggml_tensor * down   = dst->src[5];
    const struct ggml_tensor * scales = dst->src[6]; // optional
    const struct ggml_tensor * sh     = dst->src[7]; // optional
    const struct ggml_tensor * sh_gate = dst->src[8]; // optional

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && wts->type == GGML_TYPE_F32);
    GGML_ASSERT(gate->type == GGML_TYPE_NVFP4 && up->type == GGML_TYPE_NVFP4 && down->type == GGML_TYPE_NVFP4);
    GGML_ASSERT(scales == NULL || scales->type == GGML_TYPE_F32);
    GGML_ASSERT((sh == NULL) == (sh_gate == NULL));
    GGML_ASSERT(sh == NULL || (sh->type == GGML_TYPE_F32 && sh_gate->type == GGML_TYPE_F32));
    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(ids) && ggml_is_contiguous(wts) &&
                ggml_is_contiguous(gate) && ggml_is_contiguous(up) && ggml_is_contiguous(down) &&
                ggml_is_contiguous(dst));
    GGML_ASSERT(scales == NULL || ggml_is_contiguous(scales));
    GGML_ASSERT(sh == NULL || (ggml_is_contiguous(sh) && ggml_is_contiguous(sh_gate)));

    const int64_t d  = x->ne[0];
    const int64_t t  = x->ne[1];
    const int64_t k  = ids->ne[0];
    const int64_t e  = gate->ne[2];
    const int64_t ff = gate->ne[1];
    const int32_t t_max = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_FFN_T_MAX);
    const int32_t flags = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_FFN_FLAGS);

    GGML_ASSERT(d % QK_NVFP4 == 0 && ff % QK_NVFP4 == 0);
    GGML_ASSERT(t >= 1 && t <= t_max && t_max <= 8);
    GGML_ASSERT(k >= 1 && e >= 1);
    GGML_ASSERT(dst->ne[0] == d && dst->ne[1] == t);
    GGML_ASSERT(ids->ne[1] == t && wts->ne[0] == 1 && wts->ne[1] == k && wts->ne[2] == t);
    GGML_ASSERT(gate->ne[0] == d && gate->ne[1] == ff && up->ne[0] == d && up->ne[1] == ff && up->ne[2] == e);
    GGML_ASSERT(down->ne[0] == ff && down->ne[1] == d && down->ne[2] == e);
    GGML_ASSERT(scales == NULL || (scales->ne[0] == 3 && scales->ne[1] == e));
    GGML_ASSERT((flags & 1) == (sh != NULL ? 1 : 0));
    GGML_ASSERT(sh == NULL || (sh->ne[0] == d && sh->ne[1] == t && sh_gate->ne[0] == 1 && sh_gate->ne[1] == t));

    const float * xx        = (const float *) x->data;
    const int32_t * xids    = (const int32_t *) ids->data;
    const float * xwts      = (const float *) wts->data;
    const float * xscales   = scales != NULL ? (const float *) scales->data : NULL;
    const float * xsh       = sh != NULL ? (const float *) sh->data : NULL;
    const float * xsh_gate  = sh_gate != NULL ? (const float *) sh_gate->data : NULL;
    float * out             = (float *) dst->data;

    // one NVFP4 row of a [n_in, n_row, E] weight tensor: element (i, r, e) is at i + r*n_in + e*n_in*n_row
    auto row = [&](const ggml_tensor * w, int64_t r, int64_t e_idx) {
        return (const block_nvfp4 *) w->data + r*(w->ne[0]/QK_NVFP4) + e_idx*(w->ne[0]/QK_NVFP4)*w->ne[1];
    };

    std::vector<float> x16(d);
    std::vector<ggml_fp16_t> h(ff);

    for (int64_t tk = 0; tk < t; tk++) {
        for (int64_t i = 0; i < d; i++) {
            x16[i] = GGML_COMPUTE_FP16_TO_FP32(GGML_COMPUTE_FP32_TO_FP16(xx[i + tk*d]));
        }

        for (int64_t o = 0; o < d; o++) {
            out[o + tk*d] = 0.0f;
        }

        for (int64_t j = 0; j < k; j++) {
            const int64_t ei = xids[j + tk*k];
            if (ei < 0) {
                continue;
            }
            GGML_ASSERT(ei < e);
            const float w = xwts[j + tk*k];
            const float sg = xscales != NULL ? xscales[ei] : 1.0f;
            const float su = xscales != NULL ? xscales[e + ei] : 1.0f;
            const float sd = xscales != NULL ? xscales[2*e + ei] : 1.0f;

            for (int64_t r = 0; r < ff; r++) {
                const block_nvfp4 * rg = row(gate, r, ei);
                const block_nvfp4 * ru = row(up,   r, ei);

                float acc_g = 0.0f;
                float acc_u = 0.0f;
                for (int64_t b = 0; b < d/QK_NVFP4; b++) {
                    for (int s = 0; s < QK_NVFP4/QK_NVFP4_SUB; s++) {
                        const float dg = ggml_ue4m3_to_fp32(rg[b].d[s]);
                        const float du = ggml_ue4m3_to_fp32(ru[b].d[s]);
                        // the low nibbles are the first 8 values of the sub-block, the high nibbles the last 8
                        for (int jj = 0; jj < QK_NVFP4_SUB/2; jj++) {
                            const int64_t i0 = b*QK_NVFP4 + s*QK_NVFP4_SUB + jj;
                            acc_g += tt_moe_fp4[rg[b].qs[8*s + jj] & 0x0F]*dg*x16[i0];
                            acc_u += tt_moe_fp4[ru[b].qs[8*s + jj] & 0x0F]*du*x16[i0];
                        }
                        for (int jj = 0; jj < QK_NVFP4_SUB/2; jj++) {
                            const int64_t i0 = b*QK_NVFP4 + s*QK_NVFP4_SUB + QK_NVFP4_SUB/2 + jj;
                            acc_g += tt_moe_fp4[rg[b].qs[8*s + jj] >> 4]*dg*x16[i0];
                            acc_u += tt_moe_fp4[ru[b].qs[8*s + jj] >> 4]*du*x16[i0];
                        }
                    }
                }

                const float g = sg*acc_g;
                const float u = su*acc_u;
                h[r] = GGML_COMPUTE_FP32_TO_FP16((g/(1.0f + expf(-g)))*u);
            }

            for (int64_t o = 0; o < d; o++) {
                const block_nvfp4 * rd = row(down, o, ei);

                float acc_d = 0.0f;
                for (int64_t b = 0; b < ff/QK_NVFP4; b++) {
                    for (int s = 0; s < QK_NVFP4/QK_NVFP4_SUB; s++) {
                        const float dd = ggml_ue4m3_to_fp32(rd[b].d[s]);
                        for (int jj = 0; jj < QK_NVFP4_SUB/2; jj++) {
                            const int64_t i0 = b*QK_NVFP4 + s*QK_NVFP4_SUB + jj;
                            acc_d += tt_moe_fp4[rd[b].qs[8*s + jj] & 0x0F]*dd*GGML_COMPUTE_FP16_TO_FP32(h[i0]);
                        }
                        for (int jj = 0; jj < QK_NVFP4_SUB/2; jj++) {
                            const int64_t i0 = b*QK_NVFP4 + s*QK_NVFP4_SUB + QK_NVFP4_SUB/2 + jj;
                            acc_d += tt_moe_fp4[rd[b].qs[8*s + jj] >> 4]*dd*GGML_COMPUTE_FP16_TO_FP32(h[i0]);
                        }
                    }
                }

                out[o + tk*d] += w*sd*acc_d;
            }
        }

        if (xsh != NULL) {
            const float g = 1.0f/(1.0f + expf(-xsh_gate[tk]));
            for (int64_t o = 0; o < d; o++) {
                out[o + tk*d] += xsh[o + tk*d]*g;
            }
        }
    }
}

// ggml_compute_forward_tt_adaln
//
// The fused AdaLN modulation of the H3 video DiT (S-88 P1).  The CPU reference
// defines the semantics (see include/ggml-tt.h):
//
//   shift[c] = bias[b+c]   + sum_k w[(b+c)*K+k]   * t[k+j*K]
//   scale[c] = bias[b+D+c] + sum_k w[(b+D+c)*K+k] * t[k+j*K]
//   gate[c]  = bias[b+c]   + sum_k w[(b+c)*K+k]   * t[k+j*K]
//
//   mode 0: out[c,t] = x[c,t]*(1+scale[c]) + shift[c]
//   mode 1: out[c,t] = x[c,t] + other[c,t]*gate[c]
//
// The ggml layout of the [D, T] tensors: ne0 = D is the fastest axis, so the element
// (c, t) is at c + t*D.  The strides are taken from the tensor (nb[0] / nb[1]) instead of
// being written out, so the indexing cannot drift away from the layout ggml uses.

void ggml_compute_forward_tt_adaln(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {

    const struct ggml_tensor * x     = dst->src[0];
    const struct ggml_tensor * w     = dst->src[1];
    const struct ggml_tensor * t     = dst->src[2];
    const struct ggml_tensor * bias  = dst->src[3];
    const struct ggml_tensor * other = dst->src[4];

    GGML_ASSERT((x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16) && w->type == GGML_TYPE_F16);
    GGML_ASSERT(t->type == GGML_TYPE_F32 && bias->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->type == x->type);  // F32 or BF16 activations, the output has the type of x

    const int64_t D = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_ADALN_D);
    const int64_t b = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_ADALN_B);
    const int64_t j = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_ADALN_J);
    const int64_t mode = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_ADALN_MODE);
    const int64_t K = w->ne[0];
    const int64_t T = x->ne[1];

    GGML_ASSERT(w->ne[1] == ggml_tt_get_param_i32(dst, GGML_TT_PARAM_ADALN_N));
    GGML_ASSERT(x->ne[0] == D);
    GGML_ASSERT(t->ne[1] > j);

    const char * xd = (const char *) x->data;
    const char * wd = (const char *) w->data;
    const char * td = (const char *) t->data;
    const char * bd = (const char *) bias->data;
    const char * od = other != NULL ? (const char *) other->data : NULL;
    char * dstd = (char *) dst->data;

    const ggml_fp16_t * wh = (const ggml_fp16_t *) wd;
    const ggml_fp16_t * bh = (const ggml_fp16_t *) bd;
    const float * tf = (const float *) td;

    std::vector<float> shift(D);
    std::vector<float> scale(D);

    for (int64_t c = 0; c < D; c++) {
        float sh = GGML_COMPUTE_FP16_TO_FP32(bh[b + c]);
        float sc = mode == 0 ? GGML_COMPUTE_FP16_TO_FP32(bh[b + D + c]) : 0.0f;
        for (int64_t k = 0; k < K; k++) {
            const float tv = tf[j*K + k];
            sh += GGML_COMPUTE_FP16_TO_FP32(wh[(b + c)*K + k])*tv;
            if (mode == 0) {
                sc += GGML_COMPUTE_FP16_TO_FP32(wh[(b + D + c)*K + k])*tv;
            }
        }
        shift[c] = sh;
        scale[c] = sc;
    }

    // the ggml strides: ne0 = D is the fastest axis; the element size is that of x (F32 or BF16)
    const size_t es = ggml_element_size(x);
    GGML_ASSERT(x->nb[0] == es && x->nb[1] == (size_t) D*es);
    const size_t cstride = x->nb[0]/es;
    const size_t tstride = x->nb[1]/es;
    const bool bf16 = x->type == GGML_TYPE_BF16;
    // a 16-bit activation is read through a device-independent F32 conversion and rounded on the write
    auto ld = [&](const char * base, size_t idx) -> float {
        if (!bf16) return *(const float *) (base + idx*sizeof(float));
        ggml_bf16_t v;
        memcpy(&v, base + idx*sizeof(ggml_bf16_t), sizeof(v));
        return GGML_BF16_TO_FP32(v);
    };
    auto st = [&](size_t idx, float v) {
        if (!bf16) { *(float *) (dstd + idx*sizeof(float)) = v; return; }
        const ggml_bf16_t b = GGML_FP32_TO_BF16(v);
        memcpy(dstd + idx*sizeof(ggml_bf16_t), &b, sizeof(b));
    };

    const int64_t nrows = D*T;
    for (int64_t i = params->ith; i < nrows; i += params->nth) {
        const int64_t c = i % D;
        const int64_t t = i / D;
        const size_t idx = c*cstride + t*tstride;
        const float xv = ld(xd, idx);
        if (mode == 0) {
            st(idx, xv*(1.0f + scale[c]) + shift[c]);
        } else {
            const float gv = ld(od, idx);
            st(idx, xv + gv*shift[c]);
        }
    }
}

// ggml_compute_forward_tt_h3v_qkv_prep
//
// The CPU reference for the H3 video DiT q/k/v attention prologue.  See include/ggml-tt.h
// for the semantics.  The work is split over (token, head) rows; HD is only 128 in the
// real model, so no intra-row threading is needed.

static inline float tt_h3v_ld(const char * base, size_t idx, enum ggml_type type) {
    if (type == GGML_TYPE_F32) {
        float v;
        memcpy(&v, base + idx*sizeof(float), sizeof(v));
        return v;
    }
    ggml_bf16_t v;
    memcpy(&v, base + idx*sizeof(ggml_bf16_t), sizeof(v));
    return GGML_BF16_TO_FP32(v);
}

static inline float tt_h3v_rope_table(const char * base, size_t idx, enum ggml_type type, bool rope_part) {
    const float v = tt_h3v_ld(base, idx, type);
    // Comfy casts the tables to the activation dtype before RoPE.
    if (!rope_part || type == GGML_TYPE_BF16) return v;
    return GGML_BF16_TO_FP32(GGML_FP32_TO_BF16(v));
}

void ggml_compute_forward_tt_h3v_qkv_prep(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {

    const struct ggml_tensor * qkv = dst->src[0];
    const struct ggml_tensor * norm = dst->src[1];
    const struct ggml_tensor * cos = dst->src[2];
    const struct ggml_tensor * sin = dst->src[3];

    const int32_t part = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_QKV_PART);
    const int64_t hd = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_QKV_HD);
    const int64_t H  = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_QKV_H);
    const float eps  = ggml_tt_get_param_f32(dst, GGML_TT_PARAM_QKV_EPS);
    const int64_t rot = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_QKV_ROT);
    const int64_t p = rot/2;
    const int64_t L = qkv->ne[1];

    GGML_ASSERT(dst->type == (part == 0 ? GGML_TYPE_F32 : GGML_TYPE_F16));
    GGML_ASSERT(qkv->nb[0] == ggml_element_size(qkv));
    GGML_ASSERT(qkv->nb[1] == (size_t) qkv->ne[0]*ggml_element_size(qkv));
    if (part != 2) {
        GGML_ASSERT(norm->ne[0] == hd && norm->ne[1] == 1);
    }
    if (p > 0) {
        GGML_ASSERT(cos->ne[0] == p && cos->ne[1] == L);
        GGML_ASSERT(sin->ne[0] == p && sin->ne[1] == L);
    }

    const char * qd = (const char *) qkv->data;
    const char * nd = (const char *) norm->data;
    const char * cd = (const char *) cos->data;
    const char * sd = (const char *) sin->data;
    char * od = (char *) dst->data;
    const int64_t inner = H*hd;
    const int64_t in_off = part*inner;

    const int64_t nrows = L*H;
    for (int64_t row = params->ith; row < nrows; row += params->nth) {
        const int64_t t = row % L;
        const int64_t h = row / L;
        const int64_t in0 = in_off + h*hd + t*qkv->ne[0];
        const size_t out0 = (size_t) t*hd + (size_t) h*L*hd;

        float ss = 0.0f;
        if (part != 2) {
            for (int64_t d = 0; d < hd; d++) {
                const float x = tt_h3v_ld(qd, in0 + d, qkv->type);
                ss += x*x;
            }
        }
        const float scale = part == 2 ? 0.0f : 1.0f/sqrtf(ss/(float) hd + eps);

        for (int64_t d = 0; d < hd; d++) {
            float out;
            if (part == 2) {
                out = tt_h3v_ld(qd, in0 + d, qkv->type);
            } else {
                const float nx = tt_h3v_ld(qd, in0 + d, qkv->type)*scale*
                                 tt_h3v_ld(nd, d, norm->type);
                if (rot == 0) {
                    out = nx;
                } else if (d < p) {
                    const float xb = tt_h3v_ld(qd, in0 + d + p, qkv->type)*scale*
                                     tt_h3v_ld(nd, d + p, norm->type);
                    const float c = tt_h3v_rope_table(cd, t*p + d, cos->type, true);
                    const float s = tt_h3v_rope_table(sd, t*p + d, sin->type, true);
                    out = nx*c - xb*s;
                } else if (d < rot) {
                    const int64_t j = d - p;
                    const float xa = tt_h3v_ld(qd, in0 + j, qkv->type)*scale*
                                     tt_h3v_ld(nd, j, norm->type);
                    const float xb = tt_h3v_ld(qd, in0 + j + p, qkv->type)*scale*
                                     tt_h3v_ld(nd, j + p, norm->type);
                    const float c = tt_h3v_rope_table(cd, t*p + j, cos->type, true);
                    const float s = tt_h3v_rope_table(sd, t*p + j, sin->type, true);
                    out = xa*s + xb*c;
                } else {
                    out = nx;
                }
            }

            if (dst->type == GGML_TYPE_F32) {
                memcpy(od + (out0 + d)*sizeof(float), &out, sizeof(out));
            } else {
                const ggml_fp16_t v = GGML_FP32_TO_FP16(out);
                memcpy(od + (out0 + d)*sizeof(v), &v, sizeof(v));
            }
        }
    }
}
