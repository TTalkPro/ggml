// batch (T) invariance probe for the ops on the qwen4 decode path.
//
// The speculative decoding paths (DFlash / MTP) compare a window of T tokens
// against the per-token results, so every op on the decode path has to give
// bitwise identical results for a token, no matter how many tokens are in the
// batch.  The test-backend-ops cases compare against the CPU backend, which
// hides the effect (the CPU has its own batch/single differences), so this
// probe runs both variants on the same backend and compares the bytes.
//
// usage: test-tinv-batch [name filter]

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

static ggml_backend_t g_backend = nullptr;

struct ctx_deleter {
    void operator()(ggml_context * ctx) const { ggml_free(ctx); }
};
typedef std::unique_ptr<ggml_context, ctx_deleter> ctx_ptr;

static ctx_ptr make_ctx(size_t n_tensors = 512) {
    ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead() * n_tensors + ggml_graph_overhead() * 8 + 8 * 1024 * 1024,
        /* .mem_base   = */ NULL,
        /* .no_alloc   = */ true,
    };
    return ctx_ptr(ggml_init(params));
}

static std::vector<float> random_data(size_t n, uint32_t seed, float lo = -1.0f, float hi = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> data(n);
    for (size_t i = 0; i < n; i++) {
        data[i] = dist(rng);
    }
    return data;
}

static void set_f32(ggml_tensor * t, const std::vector<float> & data) {
    ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
}

static void fill_random(ggml_tensor * t, uint32_t seed, float lo = -1.0f, float hi = 1.0f) {
    const int64_t nels = ggml_nelements(t);
    const std::vector<float> data = random_data(nels, seed, lo, hi);
    if (t->type == GGML_TYPE_F32) {
        set_f32(t, data);
        return;
    }
    if (t->type == GGML_TYPE_I32) {
        std::vector<int32_t> idata(nels);
        for (int64_t i = 0; i < nels; i++) {
            idata[i] = (int32_t) (data[i] * 1000.0f);
        }
        ggml_backend_tensor_set(t, idata.data(), 0, nels * sizeof(int32_t));
        return;
    }
    if (t->type == GGML_TYPE_F16) {
        std::vector<uint16_t> idata(nels);
        ggml_fp32_to_fp16_row(data.data(), idata.data(), nels);
        ggml_backend_tensor_set(t, idata.data(), 0, nels * sizeof(uint16_t));
        return;
    }
    const int64_t blck = ggml_blck_size(t->type);
    GGML_ASSERT(nels % blck == 0);
    std::vector<uint8_t> q(ggml_nbytes(t));
    ggml_quantize_chunk(t->type, data.data(), q.data(), 0, nels / blck, blck, NULL);
    ggml_backend_tensor_set(t, q.data(), 0, ggml_nbytes(t));
}

static std::vector<float> run_graph(ggml_context * ctx, ggml_tensor * out) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(g_backend));
    if (ggml_gallocr_alloc_graph(galloc, gf) == NULL) {
        fprintf(stderr, "failed to allocate the graph\n");
        exit(1);
    }
    ggml_backend_graph_compute(g_backend, gf);
    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    ggml_gallocr_free(galloc);
    return res;
}

// compare rows [row0, row0 + n_rows) of two matrices with n0 columns
static void report(const char * name, int64_t T,
                   const std::vector<float> & A, int64_t a_row0,
                   const std::vector<float> & B, int64_t b_row0,
                   int64_t n0, int64_t n_rows) {
    double max_diff = 0.0;
    double max_abs  = 0.0;
    int64_t n_diff  = 0;
    for (int64_t j = 0; j < n_rows; j++) {
        for (int64_t i = 0; i < n0; i++) {
            const double x = A[(a_row0 + j) * n0 + i];
            const double y = B[(b_row0 + j) * n0 + i];
            max_abs = std::max(max_abs, std::fabs(x));
            const double d = std::fabs(x - y);
            if (d != 0.0) {
                n_diff++;
            }
            max_diff = std::max(max_diff, d);
        }
    }
    printf("%-22s T=%2lld  max|diff|=%9.3e  ndiff=%6lld/%6lld  max|x|=%8.3e  %s\n",
           name, (long long) T, max_diff, (long long) n_diff, (long long) (n0 * n_rows), max_abs,
           n_diff == 0 ? "BITWISE-SAME" : "DIFFERS");
    fflush(stdout);
}

// MUL_MAT (dense): the window path and the decode path
static void case_mul_mat(ggml_type type_a, int64_t k, int64_t n, int64_t T, bool per_row_scale,
                         const char * label = nullptr) {
    ctx_ptr ctx = make_ctx();
    ggml_context * c = ctx.get();

    ggml_tensor * a = ggml_new_tensor_2d(c, type_a, k, n);
    ggml_set_name(a, "a");
    ggml_tensor * b = ggml_new_tensor_2d(c, GGML_TYPE_F32, k, T);
    ggml_set_name(b, "b");
    ggml_tensor * s = nullptr;
    if (per_row_scale || ggml_needs_scale(type_a)) {
        s = ggml_new_tensor_1d(c, GGML_TYPE_F32, per_row_scale ? n : 1);
        ggml_set_name(s, "s");
    }

    ggml_tensor * out_batch = ggml_mul_mat_ext(c, a, b, s, nullptr);
    ggml_set_name(out_batch, "out_batch");

    ggml_tensor * out_single = nullptr;
    for (int64_t t = 0; t < T; t++) {
        ggml_tensor * b_t = ggml_view_2d(c, b, k, 1, b->nb[1], t * b->nb[1]);
        ggml_tensor * o_t  = ggml_mul_mat_ext(c, a, b_t, s, nullptr);
        out_single = out_single == nullptr ? o_t : ggml_concat(c, out_single, o_t, 1);
    }
    ggml_set_name(out_single, "out_single");

    ggml_backend_alloc_ctx_tensors(c, g_backend);
    fill_random(a, 1234);
    fill_random(b, 5678);
    if (s) {
        fill_random(s, 99, 0.5f, 2.0f);
    }

    const std::vector<float> A = run_graph(c, out_batch);
    const std::vector<float> B = run_graph(c, out_single);

    char name[128];
    if (label) {
        snprintf(name, sizeof(name), "%s", label);
    } else {
        snprintf(name, sizeof(name), "MUL_MAT_%s", ggml_type_name(type_a));
    }
    report(name, T, A, 0, B, 0, n, T);
}

// MUL_MAT_ID (the MoE experts)
static void case_mul_mat_id(ggml_type type_a, int64_t k, int64_t n, int64_t n_expert, int64_t n_used, int64_t T) {
    ctx_ptr ctx = make_ctx();
    ggml_context * c = ctx.get();

    ggml_tensor * as  = ggml_new_tensor_3d(c, type_a, k, n, n_expert);
    ggml_set_name(as, "as");
    ggml_tensor * b   = ggml_new_tensor_3d(c, GGML_TYPE_F32, k, n_used, T);
    ggml_set_name(b, "b");
    ggml_tensor * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, n_used, T);
    ggml_set_name(ids, "ids");
    ggml_tensor * s = nullptr;
    if (ggml_needs_scale(type_a)) {
        s = ggml_new_tensor_1d(c, GGML_TYPE_F32, n_expert);
        ggml_set_name(s, "s");
    }

    ggml_tensor * out_batch = ggml_mul_mat_id_ext(c, as, b, ids, s, nullptr);
    ggml_set_name(out_batch, "out_batch");

    ggml_tensor * out_single = nullptr;
    for (int64_t t = 0; t < T; t++) {
        ggml_tensor * b_t   = ggml_view_3d(c, b, k, n_used, 1, b->nb[1], b->nb[2], t * b->nb[2]);
        ggml_tensor * ids_t = ggml_view_2d(c, ids, n_used, 1, ids->nb[1], t * ids->nb[1]);
        ggml_tensor * o_t   = ggml_mul_mat_id_ext(c, as, b_t, ids_t, s, nullptr);
        out_single = out_single == nullptr ? o_t : ggml_concat(c, out_single, o_t, 2);
    }
    ggml_set_name(out_single, "out_single");

    ggml_backend_alloc_ctx_tensors(c, g_backend);
    fill_random(as, 111);
    fill_random(b,  222);
    if (s) {
        fill_random(s, 333, 0.5f, 2.0f);
    }
    {
        std::mt19937 rng(4444);
        std::vector<int32_t> idata(n_used * T);
        for (int64_t t = 0; t < T; t++) {
            for (int64_t j = 0; j < n_used; j++) {
                idata[t * n_used + j] = (int32_t) (rng() % (uint32_t) n_expert);
            }
        }
        ggml_backend_tensor_set(ids, idata.data(), 0, idata.size() * sizeof(int32_t));
    }

    const std::vector<float> A = run_graph(c, out_batch);
    const std::vector<float> B = run_graph(c, out_single);

    char name[128];
    snprintf(name, sizeof(name), "MUL_MAT_ID_%s", ggml_type_name(type_a));
    report(name, T, A, 0, B, 0, n * n_used, T);
}

// the q path of the attention: q comes out of the fused qg projection as the
// first half of a [2*hd, H, n] tensor (the gate half follows), so the tensor
// feeding rms_norm (+ rope) is a non-contiguous view in the window path.  The
// per-token path has n = 1, where the same view is (trivially) contiguous.
// The model applies rms_norm over the hd row and then a NEOX rope at the real
// positions, both on that view.
static void case_q_path_norm_rope(int64_t hd, int64_t n_head, int64_t T,
                                  bool via_view, bool do_rope, const char * label) {
    ctx_ptr ctx = make_ctx();
    ggml_context * c = ctx.get();

    const int64_t W = via_view ? 2 * hd : hd;
    ggml_tensor * x   = ggml_new_tensor_3d(c, GGML_TYPE_F32, W, n_head, T);
    ggml_tensor * pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, T);
    ggml_set_name(x, "x");
    ggml_set_name(pos, "pos");

    auto build = [&](ggml_tensor * xt, ggml_tensor * post) {
        ggml_tensor * q = xt;
        if (via_view) {
            q = ggml_view_3d(c, xt, hd, xt->ne[1], xt->ne[2], xt->nb[1], xt->nb[2], 0);
        }
        ggml_tensor * t = ggml_rms_norm(c, q, 1e-6f);
        if (do_rope) {
            t = ggml_rope_ext(c, t, post, nullptr,
                    /* n_dims     = */ (int) hd,
                    /* mode       = */ GGML_ROPE_TYPE_NEOX,
                    /* n_ctx_orig = */ 131072,
                    /* freq_base  = */ 10000.0f,
                    /* freq_scale = */ 1.0f,
                    /* ext_factor = */ 0.0f,
                    /* attn_factor= */ 1.0f,
                    /* beta_fast  = */ 0.0f,
                    /* beta_slow  = */ 0.0f);
        }
        return t;
    };

    ggml_tensor * out_batch = build(x, pos);
    ggml_set_name(out_batch, "out_batch");

    ggml_tensor * out_single = nullptr;
    for (int64_t t = 0; t < T; t++) {
        ggml_tensor * xt   = ggml_view_3d(c, x, W, n_head, 1, x->nb[1], x->nb[2], t * x->nb[2]);
        ggml_tensor * post = ggml_view_1d(c, pos, 1, t * ggml_element_size(pos));
        ggml_tensor * o_t  = build(xt, post);
        out_single = out_single == nullptr ? o_t : ggml_concat(c, out_single, o_t, 2);
    }
    ggml_set_name(out_single, "out_single");

    ggml_backend_alloc_ctx_tensors(c, g_backend);
    fill_random(x, 777);
    {
        std::vector<int32_t> p(T);
        for (int64_t t = 0; t < T; t++) {
            p[t] = (int32_t) (17 + t);   // the first verify window starts at prompt 17
        }
        ggml_backend_tensor_set(pos, p.data(), 0, p.size() * sizeof(int32_t));
    }

    const std::vector<float> A = run_graph(c, out_batch);
    const std::vector<float> B = run_graph(c, out_single);

    report(label, T, A, 0, B, 0, hd * n_head, T);
}

// FLASH_ATTN_EXT: the attention of the full-attention layers
static void case_flash_attn(int64_t hd, int64_t n_head, int64_t n_head_kv, int64_t n_kv, int64_t T) {
    ctx_ptr ctx = make_ctx();
    ggml_context * c = ctx.get();

    ggml_tensor * q = ggml_new_tensor_3d(c, GGML_TYPE_F32, hd, T, n_head);
    ggml_set_name(q, "q");
    ggml_tensor * k = ggml_new_tensor_3d(c, GGML_TYPE_F32, hd, n_kv, n_head_kv);
    ggml_set_name(k, "k");
    ggml_tensor * v = ggml_new_tensor_3d(c, GGML_TYPE_F32, hd, n_kv, n_head_kv);
    ggml_set_name(v, "v");
    ggml_tensor * mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, n_kv, T);
    ggml_set_name(mask, "mask");

    const float scale = 1.0f / sqrtf((float) hd);

    ggml_tensor * out_batch = ggml_flash_attn_ext(c, q, k, v, mask, scale, 0.0f, 0.0f);
    ggml_set_name(out_batch, "out_batch");

    // the same window, one token at a time (the same mask row per token)
    ggml_tensor * out_single = nullptr;
    for (int64_t t = 0; t < T; t++) {
        ggml_tensor * q_t = ggml_view_3d(c, q, hd, 1, n_head, q->nb[1], q->nb[2], t * q->nb[1]);
        ggml_tensor * m_t = ggml_view_2d(c, mask, n_kv, 1, mask->nb[1], t * mask->nb[1]);
        ggml_tensor * o_t = ggml_flash_attn_ext(c, q_t, k, v, m_t, scale, 0.0f, 0.0f);
        out_single = out_single == nullptr ? o_t : ggml_concat(c, out_single, o_t, 2);
    }
    ggml_set_name(out_single, "out_single");

    ggml_backend_alloc_ctx_tensors(c, g_backend);
    fill_random(q, 11);
    fill_random(k, 22);
    fill_random(v, 33);
    {
        // causal: the query t is the (n_kv - T + t)-th token of the sequence
        std::vector<uint16_t> mdata(n_kv * T);
        for (int64_t t = 0; t < T; t++) {
            for (int64_t i = 0; i < n_kv; i++) {
                const float val = i <= n_kv - T + t ? 0.0f : -INFINITY;
                ggml_fp32_to_fp16_row(&val, &mdata[t * n_kv + i], 1);
            }
        }
        ggml_backend_tensor_set(mask, mdata.data(), 0, mdata.size() * sizeof(uint16_t));
    }

    const std::vector<float> A = run_graph(c, out_batch);
    const std::vector<float> B = run_graph(c, out_single);

    // the output is [hd, n_head, T]
    report("FLASH_ATTN_EXT", T, A, 0, B, 0, hd * n_head, T);
}

// FLASH_ATTN_EXT with a different kv length: this is the real difference between
// the verification window (the kv cache holds the prefix plus the window) and
// the decode step (the kv cache holds the prefix only).  The first row of the
// window attends to the same keys as the decode step, but the kernel sees a
// longer kv.
static void case_flash_attn_kvlen(int64_t hd, int64_t n_head, int64_t n_head_kv, int64_t n_kv_prefix, int64_t T) {
    ctx_ptr ctx = make_ctx();
    ggml_context * c = ctx.get();

    const int64_t n_kv = n_kv_prefix + T;

    ggml_tensor * q = ggml_new_tensor_3d(c, GGML_TYPE_F32, hd, T, n_head);
    ggml_set_name(q, "q");
    ggml_tensor * k = ggml_new_tensor_3d(c, GGML_TYPE_F32, hd, n_kv, n_head_kv);
    ggml_set_name(k, "k");
    ggml_tensor * v = ggml_new_tensor_3d(c, GGML_TYPE_F32, hd, n_kv, n_head_kv);
    ggml_set_name(v, "v");
    ggml_tensor * mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, n_kv, T);
    ggml_set_name(mask, "mask");

    const float scale = 1.0f / sqrtf((float) hd);

    ggml_tensor * out_batch = ggml_flash_attn_ext(c, q, k, v, mask, scale, 0.0f, 0.0f);
    ggml_set_name(out_batch, "out_batch");

    // the decode step: the same query row, the prefix only
    ggml_tensor * q_s = ggml_view_3d(c, q, hd, 1, n_head, q->nb[1], q->nb[2], 0);
    ggml_tensor * k_s = ggml_view_3d(c, k, hd, n_kv_prefix, n_head_kv, k->nb[1], k->nb[2], 0);
    ggml_tensor * v_s = ggml_view_3d(c, v, hd, n_kv_prefix, n_head_kv, v->nb[1], v->nb[2], 0);
    ggml_tensor * m_s = ggml_new_tensor_2d(c, GGML_TYPE_F16, n_kv_prefix, 1);
    ggml_tensor * out_single = ggml_flash_attn_ext(c, q_s, k_s, v_s, m_s, scale, 0.0f, 0.0f);
    ggml_set_name(out_single, "out_single");

    ggml_backend_alloc_ctx_tensors(c, g_backend);
    fill_random(q, 11);
    fill_random(k, 22);
    fill_random(v, 33);
    {
        std::vector<uint16_t> mdata(n_kv * T);
        for (int64_t t = 0; t < T; t++) {
            for (int64_t i = 0; i < n_kv; i++) {
                const float val = i <= n_kv_prefix - 1 + t ? 0.0f : -INFINITY;
                ggml_fp32_to_fp16_row(&val, &mdata[t * n_kv + i], 1);
            }
        }
        ggml_backend_tensor_set(mask, mdata.data(), 0, mdata.size() * sizeof(uint16_t));

        std::vector<uint16_t> msdata(n_kv_prefix);
        const float zero = 0.0f;
        for (int64_t i = 0; i < n_kv_prefix; i++) {
            ggml_fp32_to_fp16_row(&zero, &msdata[i], 1);
        }
        ggml_backend_tensor_set(m_s, msdata.data(), 0, msdata.size() * sizeof(uint16_t));
    }

    const std::vector<float> A = run_graph(c, out_batch);
    const std::vector<float> B = run_graph(c, out_single);

    // the output is [hd, n_head, T]; only the first row is compared
    report("FLASH_ATTN_KVDIFF", T, A, 0, B, 0, hd * n_head, 1);
}

// SSM_CONV: the conv of the GDN layers
static void case_ssm_conv(int64_t d_inner, int64_t k_conv, int64_t T) {
    ctx_ptr ctx = make_ctx();
    ggml_context * c = ctx.get();

    // sx is [k_conv - 1 + n_t, d_inner, n_s]: the first k_conv - 1 rows are the
    // history of the sequence
    ggml_tensor * x = ggml_new_tensor_3d(c, GGML_TYPE_F32, k_conv - 1 + T, d_inner, 1);
    ggml_set_name(x, "x");
    ggml_tensor * w = ggml_new_tensor_2d(c, GGML_TYPE_F32, k_conv, d_inner);
    ggml_set_name(w, "w");

    ggml_tensor * out_batch = ggml_ssm_conv(c, x, w);
    ggml_set_name(out_batch, "out_batch");

    const std::vector<float> hx = random_data((k_conv - 1 + T) * d_inner, 55);
    const std::vector<float> hw = random_data(k_conv * d_inner, 66);

    // the same window, one token at a time: the token t sees the rows t..t+k_conv-1
    ggml_tensor * out_single = nullptr;
    std::vector<std::vector<float>> hx_t;
    std::vector<ggml_tensor *> x_tensors;
    for (int64_t t = 0; t < T; t++) {
        ggml_tensor * x_t = ggml_new_tensor_3d(c, GGML_TYPE_F32, k_conv, d_inner, 1);
        std::vector<float> xt(k_conv * d_inner);
        for (int64_t r = 0; r < k_conv; r++) {
            // the tensor is [k_conv, d_inner]: the row (time) is the fastest dim
            for (int64_t c = 0; c < d_inner; c++) {
                xt[c * k_conv + r] = hx[c * (k_conv - 1 + T) + t + r];
            }
        }
        hx_t.push_back(xt);
        x_tensors.push_back(x_t);
        ggml_tensor * o_t = ggml_ssm_conv(c, x_t, w);
        out_single = out_single == nullptr ? o_t : ggml_concat(c, out_single, o_t, 1);
    }
    ggml_set_name(out_single, "out_single");

    ggml_backend_alloc_ctx_tensors(c, g_backend);
    set_f32(x, hx);
    set_f32(w, hw);
    for (size_t t = 0; t < x_tensors.size(); t++) {
        set_f32(x_tensors[t], hx_t[t]);
    }

    const std::vector<float> A = run_graph(c, out_batch);
    const std::vector<float> B = run_graph(c, out_single);

    if (getenv("TINV_DEBUG")) {
        // the host reference: out[t][i1] = sum_i x[t+i][i1] * w[i1][i]
        printf("  ref[0][0]=%.6f ref[1][0]=%.6f  A[0]=%.6f A[%d]=%.6f  B[0]=%.6f B[%d]=%.6f\n",
                [&] {
                    double s = 0;
                    for (int64_t i = 0; i < k_conv; i++) {
                        s += (double) hx[0 * (k_conv - 1 + T) + i] * (double) hw[0 * k_conv + i];
                    }
                    return s;
                }(),
                [&] {
                    double s = 0;
                    for (int64_t i = 0; i < k_conv; i++) {
                        s += (double) hx[0 * (k_conv - 1 + T) + 1 + i] * (double) hw[0 * k_conv + i];
                    }
                    return s;
                }(),
                A[0], (int) d_inner, A[d_inner], B[0], (int) d_inner, B[d_inner]);
    }

    report("SSM_CONV", T, A, 0, B, 0, d_inner, T);
}

// GATED_DELTA_NET: the recurrence of the GDN layers

// S-72 K8: the replay path of ggml_gated_delta_net_ext (the "pending rows" commit of
// keelson S-64 K11b). A verify window computes its rows as *pending*: the op is called with
// keep = true, so the state that comes out is the state **before** those rows, and the rows'
// own k / v / g / beta are stored in the pending buffers. The next window replays them:
// op(pending buffers, n_rep) first re-runs the accepted rows through the recurrence and then
// continues with the new rows.
//
// For the speculative path to be sound, the replayed state has to be **bitwise** the state the
// rows had when they were computed, and the new rows computed on top of it have to be bitwise
// the same as the per-token decode. This case checks exactly that:
//   ref  : T1 + T2 tokens, one at a time, carrying the state
//   rep  : T1 pending rows (stored in the pending buffers) replayed inside the op, then T2 new
//          rows, with the state of *before* the pending rows as the input
static void case_gdn_replay(int64_t S_v, int64_t H, int64_t T1, int64_t T2, int64_t n_rep) {
    ctx_ptr ctx = make_ctx(64);
    ggml_context * c = ctx.get();

    const int64_t n_pend = T1;

    ggml_tensor * q  = ggml_new_tensor_3d(c, GGML_TYPE_F32, S_v, H, T1 + T2);
    ggml_tensor * k  = ggml_new_tensor_3d(c, GGML_TYPE_F32, S_v, H, T1 + T2);
    ggml_tensor * v  = ggml_new_tensor_3d(c, GGML_TYPE_F32, S_v, H, T1 + T2);
    ggml_tensor * g  = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, H, T1 + T2);
    ggml_tensor * beta = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, H, T1 + T2);
    ggml_tensor * state0 = ggml_new_tensor_3d(c, GGML_TYPE_F32, S_v, S_v, H);

    // the pending buffers (what the model fills with the cpy nodes after the op)
    ggml_tensor * pk  = ggml_new_tensor_3d(c, GGML_TYPE_F32, S_v, H, n_pend);
    ggml_tensor * pv  = ggml_new_tensor_3d(c, GGML_TYPE_F32, S_v, H, n_pend);
    ggml_tensor * pgb = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, H, 2 * n_pend);
    ggml_tensor * nrep = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);

    // the replay call: the new tokens only
    ggml_tensor * q2  = ggml_view_3d(c, q,  S_v, H, T2, q->nb[1], q->nb[2], (size_t) T1 * q->nb[2]);
    ggml_tensor * k2  = ggml_view_3d(c, k,  S_v, H, T2, k->nb[1], k->nb[2], (size_t) T1 * k->nb[2]);
    ggml_tensor * v2  = ggml_view_3d(c, v,  S_v, H, T2, v->nb[1], v->nb[2], (size_t) T1 * v->nb[2]);
    ggml_tensor * g2  = ggml_view_3d(c, g,  1, H, T2, g->nb[1], g->nb[2], (size_t) T1 * g->nb[2]);
    ggml_tensor * b2  = ggml_view_3d(c, beta, 1, H, T2, beta->nb[1], beta->nb[2], (size_t) T1 * beta->nb[2]);
   ggml_tensor * out = ggml_gated_delta_net_ext(c, q2, k2, v2, g2, b2, state0, pk, pv, pgb, nrep, true);
   ggml_set_name(out, "out");

   ggml_backend_alloc_ctx_tensors(c, g_backend);

   const std::vector<float> hq = random_data(S_v * H * (T1 + T2), 71);
   const std::vector<float> hk = random_data(S_v * H * (T1 + T2), 72);
   const std::vector<float> hv = random_data(S_v * H * (T1 + T2), 73, -0.3f, 5.0f);
   const std::vector<float> hg = random_data(H * (T1 + T2), 74, -1e-4f, -1e-4f);
   const std::vector<float> hb = random_data(H * (T1 + T2), 75, 0.0f, 1.0f);
   const std::vector<float> hs = random_data(S_v * S_v * H, 76, -0.1f, 0.1f);

   set_f32(q, hq); set_f32(k, hk); set_f32(v, hv); set_f32(g, hg); set_f32(beta, hb); set_f32(state0, hs);

   // the pending rows: the k / v / g / beta of the first T1 tokens (the cpy nodes copy these)
   {
       set_f32(pk, std::vector<float>(hk.begin(), hk.begin() + T1 * S_v * H));
       set_f32(pv, std::vector<float>(hv.begin(), hv.begin() + T1 * S_v * H));
       std::vector<float> gb((size_t) H * 2 * n_pend);
       for (int64_t t = 0; t < n_pend; t++) {
           for (int64_t h = 0; h < H; h++) {
               gb[(size_t) h + (size_t) H * t]              = hg[(size_t) h + (size_t) H * t];
               gb[(size_t) h + (size_t) H * (n_pend + t)]    = hb[(size_t) h + (size_t) H * t];
           }
       }
       set_f32(pgb, gb);
   }
   const int32_t nr = (int32_t) n_rep;
   ggml_backend_tensor_set(nrep, &nr, 0, sizeof(int32_t));

   const std::vector<float> A = run_graph(c, out);

   // reference: one token at a time from the same state
   std::vector<float> ref_attn;   // T2 tokens
   std::vector<float> ref_state;  // the state after T1 tokens
   {
       std::vector<float> state = hs;
       for (int64_t t = 0; t < T1 + T2; t++) {
           // the replay only re-runs the first n_rep pending rows; the rows in between
           // were rejected and are not part of the state
           if (t >= n_rep && t < T1) {
               continue;
           }
           ctx_ptr c1 = make_ctx(32);
           ggml_context * cc = c1.get();
           ggml_tensor * qt = ggml_new_tensor_3d(cc, GGML_TYPE_F32, S_v, H, 1);
           ggml_tensor * kt = ggml_new_tensor_3d(cc, GGML_TYPE_F32, S_v, H, 1);
           ggml_tensor * vt = ggml_new_tensor_3d(cc, GGML_TYPE_F32, S_v, H, 1);
           ggml_tensor * gt = ggml_new_tensor_3d(cc, GGML_TYPE_F32, 1, H, 1);
           ggml_tensor * bt = ggml_new_tensor_3d(cc, GGML_TYPE_F32, 1, H, 1);
           ggml_tensor * st = ggml_new_tensor_3d(cc, GGML_TYPE_F32, S_v, S_v, H);
           ggml_tensor * o = ggml_gated_delta_net_ext(cc, qt, kt, vt, gt, bt, st, NULL, NULL, NULL, NULL, false);
           ggml_backend_alloc_ctx_tensors(cc, g_backend);
           set_f32(qt, std::vector<float>(hq.begin() + t * S_v * H, hq.begin() + (t + 1) * S_v * H));
           set_f32(kt, std::vector<float>(hk.begin() + t * S_v * H, hk.begin() + (t + 1) * S_v * H));
           set_f32(vt, std::vector<float>(hv.begin() + t * S_v * H, hv.begin() + (t + 1) * S_v * H));
           set_f32(gt, std::vector<float>(hg.begin() + t * H, hg.begin() + (t + 1) * H));
           set_f32(bt, std::vector<float>(hb.begin() + t * H, hb.begin() + (t + 1) * H));
           set_f32(st, state);
           const std::vector<float> oo = run_graph(cc, o);
           if (t >= T1) {
               ref_attn.insert(ref_attn.end(), oo.begin(), oo.begin() + S_v * H);
           }
           state.assign(oo.begin() + S_v * H, oo.end());
           if (t == n_rep - 1) {
               ref_state = state;
           }
       }
   }

   // the replayed state (the tail of the output) must be the state after the replayed rows
   const size_t off = (size_t) T2 * S_v * H;
   {
       double max_diff = 0.0;
       int64_t n_diff = 0;
       for (size_t i = 0; i < ref_state.size(); i++) {
           const double d = std::fabs((double) A[off + i] - (double) ref_state[i]);
           if (d != 0.0) n_diff++;
           max_diff = std::max(max_diff, d);
       }
       printf("%-22s T=%2lld nrep=%2lld  max|diff|=%9.3e  ndiff=%6lld/%6lld  %s\n",
              "GDN_REPLAY/state", (long long) T2, (long long) n_rep, max_diff, (long long) n_diff,
              (long long) ref_state.size(), max_diff == 0.0 ? "BITWISE-SAME" : "DIFFERS");
   }
   // and the new rows computed on top of the replayed state must be the per-token results
   {
       double max_diff = 0.0;
       int64_t n_diff = 0;
       for (int64_t t = 0; t < T2; t++) {
           for (int64_t i = 0; i < S_v * H; i++) {
               const double d = std::fabs((double) A[(size_t) t * S_v * H + i] - (double) ref_attn[(size_t) t * S_v * H + i]);
               if (d != 0.0) n_diff++;
               max_diff = std::max(max_diff, d);
           }
       }
       printf("%-22s T=%2lld nrep=%2lld  max|diff|=%9.3e  ndiff=%6lld/%6lld  %s\n",
              "GDN_REPLAY/attn", (long long) T2, (long long) n_rep, max_diff, (long long) n_diff,
              (long long) (T2 * S_v * H), max_diff == 0.0 ? "BITWISE-SAME" : "DIFFERS");
   }
}

static void case_gated_delta_net(int64_t S_v, int64_t H, int64_t T) {
    ctx_ptr ctx = make_ctx();
    ggml_context * c = ctx.get();

    const int64_t n_qkv = S_v * H * T;

    ggml_tensor * q    = ggml_new_tensor_3d(c, GGML_TYPE_F32, S_v, H, T);
    ggml_tensor * k    = ggml_new_tensor_3d(c, GGML_TYPE_F32, S_v, H, T);
    ggml_tensor * v    = ggml_new_tensor_3d(c, GGML_TYPE_F32, S_v, H, T);
    ggml_tensor * g    = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, H, T);
    ggml_tensor * beta = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, H, T);
    ggml_set_name(q, "q");
    ggml_set_name(k, "k");
    ggml_set_name(v, "v");
    ggml_set_name(g, "g");
    ggml_set_name(beta, "beta");

    ggml_tensor * state0 = ggml_new_tensor_3d(c, GGML_TYPE_F32, S_v, S_v, H);
    ggml_set_name(state0, "state0");

    // the window: T tokens in one call
    ggml_tensor * out_batch = ggml_gated_delta_net_ext(c, q, k, v, g, beta, state0, NULL, NULL, NULL, NULL, false);
    ggml_set_name(out_batch, "out_batch");

    ggml_backend_alloc_ctx_tensors(c, g_backend);

    const std::vector<float> hq = random_data(n_qkv, 71);
    const std::vector<float> hk = random_data(n_qkv, 72);
    const std::vector<float> hv = random_data(n_qkv, 73, -0.3f, 5.0f);
    const std::vector<float> hg = random_data(H * T, 74, -1e-4f, -1e-4f);
    const std::vector<float> hb = random_data(H * T, 75, 0.0f, 1.0f);
    const std::vector<float> hs = random_data(S_v * S_v * H, 76, -0.1f, 0.1f);

    set_f32(q, hq);
    set_f32(k, hk);
    set_f32(v, hv);
    set_f32(g, hg);
    set_f32(beta, hb);
    set_f32(state0, hs);

    const std::vector<float> A = run_graph(c, out_batch);

    // the same tokens one at a time, carrying the state over
    std::vector<float> B;
    std::vector<float> B_state;
    {
        std::vector<float> state = hs;
        for (int64_t t = 0; t < T; t++) {
            ctx_ptr c1 = make_ctx(32);
            ggml_context * cc = c1.get();

            ggml_tensor * q_t    = ggml_new_tensor_3d(cc, GGML_TYPE_F32, S_v, H, 1);
            ggml_tensor * k_t    = ggml_new_tensor_3d(cc, GGML_TYPE_F32, S_v, H, 1);
            ggml_tensor * v_t    = ggml_new_tensor_3d(cc, GGML_TYPE_F32, S_v, H, 1);
            ggml_tensor * g_t    = ggml_new_tensor_3d(cc, GGML_TYPE_F32, 1, H, 1);
            ggml_tensor * beta_t = ggml_new_tensor_3d(cc, GGML_TYPE_F32, 1, H, 1);
            ggml_tensor * st     = ggml_new_tensor_3d(cc, GGML_TYPE_F32, S_v, S_v, H);

            ggml_tensor * out = ggml_gated_delta_net_ext(cc, q_t, k_t, v_t, g_t, beta_t, st, NULL, NULL, NULL, NULL, false);

            ggml_backend_alloc_ctx_tensors(cc, g_backend);
            set_f32(q_t,    std::vector<float>(hq.begin() + t * S_v * H, hq.begin() + (t + 1) * S_v * H));
            set_f32(k_t,    std::vector<float>(hk.begin() + t * S_v * H, hk.begin() + (t + 1) * S_v * H));
            set_f32(v_t,    std::vector<float>(hv.begin() + t * S_v * H, hv.begin() + (t + 1) * S_v * H));
            set_f32(g_t,    std::vector<float>(hg.begin() + t * H, hg.begin() + (t + 1) * H));
            set_f32(beta_t, std::vector<float>(hb.begin() + t * H, hb.begin() + (t + 1) * H));
            set_f32(st,     state);

            const std::vector<float> o = run_graph(cc, out);
            // the output is [S_v*H, 1 + S_v]: the first row is the attention output,
            // the rest is the new state
            B.insert(B.end(), o.begin(), o.begin() + S_v * H);
            B_state.insert(B_state.end(), o.begin() + S_v * H, o.end());
            state.assign(o.begin() + S_v * H, o.end());
        }
    }

    report("GATED_DELTA_NET", T, A, 0, B, 0, S_v * H, T);
    // S-72 K8:the **state** is what the next token reads. The attention output can be
    // bitwise equal while the recurrent state is not (different chunking for T > 1),
    // and then every row after the first one drifts (measured on the real model:
    // the 2nd row of the 2nd verify window differs from the per-token decode by
    // ~0.2-0.4 in the logits).
    // Layout: the output is [S_v*H, n_tokens + K*S_v] => the first n_tokens columns are
    // the attention outputs (one per token), the rest are the state snapshots
    // (slot 0 = final state, most recent first).
    {
        const size_t n_state = (size_t) S_v * S_v * H;
        const size_t off      = (size_t) T * S_v * H;
        double max_diff = 0.0;
        int64_t n_diff = 0;
        for (size_t i = 0; i < n_state; i++) {
            const double d = std::fabs((double) A[off + i] - (double) B_state[i]);
            if (d != 0.0) n_diff++;
            max_diff = std::max(max_diff, d);
        }
        printf("%-22s T=%2lld  max|diff|=%9.3e  ndiff=%6lld/%6lld  max|x|=%8.3e  %s\n",
               "GATED_DELTA_NET/state", (long long) T, max_diff, (long long) n_diff, (long long) n_state, 0.0,
               max_diff == 0.0 ? "BITWISE-SAME" : "DIFFERS");
    }
}

// FLASH_ATTN_EXT with the KV cache in F16 (the KV cache type of the model):
//   the verification window sees a longer kv (prefix + the whole window) than the
//   decode step (prefix + the token itself), so the question is whether the row
//   of the window is bitwise the same as the same row computed alone.
//   Three variants are compared:
//     A: the whole window (T queries, kv = prefix + T, causal mask)
//     B: the same row alone, kv = prefix + 1 (what the decode step sees)
//     C: the same row alone, kv = prefix + T (isolates the query count)
static void case_flash_attn_f16(int64_t hd, int64_t n_head, int64_t n_head_kv, int64_t n_kv_prefix, int64_t T) {
    ctx_ptr ctx = make_ctx();
    ggml_context * c = ctx.get();

    const int64_t n_kv = n_kv_prefix + T;

    ggml_tensor * q = ggml_new_tensor_3d(c, GGML_TYPE_F32, hd, T, n_head);
    ggml_tensor * k = ggml_new_tensor_3d(c, GGML_TYPE_F16, hd, n_kv, n_head_kv);
    ggml_tensor * v = ggml_new_tensor_3d(c, GGML_TYPE_F16, hd, n_kv, n_head_kv);
    ggml_tensor * mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, n_kv, T);

    const float scale = 1.0f / sqrtf((float) hd);

    ggml_tensor * out_batch = ggml_flash_attn_ext(c, q, k, v, mask, scale, 0.0f, 0.0f);
    ggml_set_name(out_batch, "out_batch");

    // B: the decode step (prefix only + the token itself)
    ggml_tensor * q_s = ggml_view_3d(c, q, hd, 1, n_head, q->nb[1], q->nb[2], 0);
    ggml_tensor * k_s = ggml_view_3d(c, k, hd, n_kv_prefix + 1, n_head_kv, k->nb[1], k->nb[2], 0);
    ggml_tensor * v_s = ggml_view_3d(c, v, hd, n_kv_prefix + 1, n_head_kv, v->nb[1], v->nb[2], 0);
    ggml_tensor * m_s = ggml_new_tensor_2d(c, GGML_TYPE_F16, n_kv_prefix + 1, 1);
    ggml_tensor * out_single = ggml_flash_attn_ext(c, q_s, k_s, v_s, m_s, scale, 0.0f, 0.0f);
    ggml_set_name(out_single, "out_single");

    // C: the same row alone, but with the whole (longer) kv
    ggml_tensor * m_c = ggml_view_2d(c, mask, n_kv, 1, mask->nb[1], 0);
    ggml_tensor * out_samekv = ggml_flash_attn_ext(c, q_s, k, v, m_c, scale, 0.0f, 0.0f);
    ggml_set_name(out_samekv, "out_samekv");

    ggml_backend_alloc_ctx_tensors(c, g_backend);
    fill_random(q, 11);
    {
        std::vector<float> hk = random_data((size_t) hd * n_kv * n_head_kv, 22);
        std::vector<float> hv = random_data((size_t) hd * n_kv * n_head_kv, 33);
        std::vector<uint16_t> f16((size_t) hd * n_kv * n_head_kv);
        ggml_fp32_to_fp16_row(hk.data(), f16.data(), f16.size());
        ggml_backend_tensor_set(k, f16.data(), 0, f16.size() * sizeof(uint16_t));
        ggml_fp32_to_fp16_row(hv.data(), f16.data(), f16.size());
        ggml_backend_tensor_set(v, f16.data(), 0, f16.size() * sizeof(uint16_t));
    }
    {
        // the window is causal: the query t sees the cells 0..(prefix + t)
        std::vector<uint16_t> mdata((size_t) n_kv * T);
        for (int64_t t = 0; t < T; t++) {
            for (int64_t i = 0; i < n_kv; i++) {
                const float val = i <= n_kv_prefix + t ? 0.0f : -INFINITY;
                ggml_fp32_to_fp16_row(&val, &mdata[t * n_kv + i], 1);
            }
        }
        ggml_backend_tensor_set(mask, mdata.data(), 0, mdata.size() * sizeof(uint16_t));

        std::vector<uint16_t> msdata((size_t) n_kv_prefix + 1);
        const float zero = 0.0f;
        for (int64_t i = 0; i < (int64_t) msdata.size(); i++) {
            ggml_fp32_to_fp16_row(&zero, &msdata[i], 1);
        }
        ggml_backend_tensor_set(m_s, msdata.data(), 0, msdata.size() * sizeof(uint16_t));
    }

    const std::vector<float> A = run_graph(c, out_batch);
    const std::vector<float> B = run_graph(c, out_single);
    const std::vector<float> C = run_graph(c, out_samekv);

    // the output is [hd, n_head, T]: the first row is the first token of the window
    report("FA_F16_WINDOW_VS_DECODE", T, A, 0, B, 0, hd * n_head, 1);
    report("FA_F16_WINDOW_VS_SAMEKV", T, A, 0, C, 0, hd * n_head, 1);
}

int main(int argc, char ** argv) {
    const char * filter = argc > 1 ? argv[1] : NULL;

#ifdef GGML_USE_CUDA
    g_backend = ggml_backend_cuda_init(0);
    if (!g_backend) {
        fprintf(stderr, "failed to init the CUDA backend\n");
        return 1;
    }
    fprintf(stderr, "using the CUDA backend\n");
#else
    g_backend = ggml_backend_cpu_init();
    fprintf(stderr, "using the CPU backend\n");
#endif

    auto want = [&](const char * name) {
        return filter == NULL || strstr(name, filter) != NULL;
    };

    // the qwen4-35b-a3b shapes: d_model = 2048, experts = 256, expert ff = 512,
    // ssm inner = 4096, state = 128, 16 heads, attention hd = 256, 2 kv heads
    for (int64_t T : {2, 3, 4, 8, 16, 24}) {
        if (want("MUL_MAT_NVFP4")) {
            case_mul_mat(GGML_TYPE_NVFP4, 2048, 512, T, true);
        }
        if (want("MUL_MAT_Q4_K")) {
            case_mul_mat(GGML_TYPE_Q4_K, 2048, 512, T, false);
        }
        if (want("MUL_MAT_Q8_0")) {
            case_mul_mat(GGML_TYPE_Q8_0, 2048, 512, T, false);
        }
        if (want("MUL_MAT_F32")) {
            case_mul_mat(GGML_TYPE_F32, 2048, 512, T, false);
        }
        // 真实模型的稠密投影的形状(qwen4-35b-a3b):
        //   q_proj: [2048, 2·hd·H] = [2048, 8192];k_proj / v_proj: [2048, 512];
        //   o_proj: [hd·H, 2048] = [4096, 2048];共享专家: [2048, 512] 与 [512, 2048];
        //   lm_head: [2048, 248320](词表很大)
        if (want("SHAPE_QPROJ")) {
            case_mul_mat(GGML_TYPE_Q8_0, 2048, 8192, T, false, "QPROJ_Q8_0_2048x8192");
        }
        if (want("SHAPE_OPROJ")) {
            case_mul_mat(GGML_TYPE_Q8_0, 4096, 2048, T, false, "OPROJ_Q8_0_4096x2048");
        }
        if (want("SHAPE_EXPERT")) {
            case_mul_mat(GGML_TYPE_Q8_0, 2048, 512, T, false, "EXPERT_UP_Q8_0_2048x512");
            case_mul_mat(GGML_TYPE_Q8_0, 512, 2048, T, false, "EXPERT_DOWN_Q8_0_512x2048");
        }
        if (want("SHAPE_LMHEAD")) {
            case_mul_mat(GGML_TYPE_Q8_0, 2048, 248320, T, false, "LMHEAD_Q8_0_2048x248320");
        }
        if (want("SHAPE_NVFP4_PROJ")) {
            case_mul_mat(GGML_TYPE_NVFP4, 2048, 8192, T, true, "QPROJ_NVFP4_2048x8192");
        }
        if (want("MUL_MAT_ID_NVFP4")) {
            case_mul_mat_id(GGML_TYPE_NVFP4, 2048, 512, 256, 8, T);
        }
        // q 路径:qg = [2*hd, H, n] 拼接(q + gate),q 是非连续 view 过 rms_norm + rope
        if (want("QPATH_RMS_NORM")) {
            case_q_path_norm_rope(256, 16, T, false, false, "RMS_NORM_CONT");
            case_q_path_norm_rope(256, 16, T, true,  false, "RMS_NORM_QVIEW");
        }
        if (want("QPATH_ROPE")) {
            case_q_path_norm_rope(256, 16, T, false, true, "ROPE_NORM_CONT");
            case_q_path_norm_rope(256, 16, T, true,  true, "ROPE_NORM_QVIEW");
        }
        if (want("FLASH_ATTN")) {
            case_flash_attn(256, 16, 2, 132, T);
        }
        if (want("FLASH_ATTN_KVDIFF")) {
            case_flash_attn_kvlen(256, 16, 2, 128, T);
        }
        if (want("FA_F16")) {
            case_flash_attn_f16(256, 16, 2, 128, T);
            case_flash_attn_f16(256, 16, 2, 17, T);   // 真模型的短前缀(prompt 17 个 token)
            case_flash_attn_f16(256, 16, 2, 16, T);
        }
        if (want("SSM_CONV")) {
            case_ssm_conv(4096, 4, T);
        }
        if (want("GATED_DELTA_NET")) {
            case_gated_delta_net(128, 16, T);
        }
        if (want("GDN_REPLAY")) {
            for (int64_t nrep : {1, 2}) {
                case_gdn_replay(128, 16, 2, 2, nrep);
                case_gdn_replay(128, 16, 2, 3, nrep);
            }
        }
    }

    ggml_backend_free(g_backend);
    return 0;
}
