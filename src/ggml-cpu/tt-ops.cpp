#include "tt-ops.h"

#include "ggml-tt.h"
#include "ggml-quants.h"

#include <algorithm>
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
