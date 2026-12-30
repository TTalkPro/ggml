// test-tt-sol-attn: the numerical gate of tt_sol_attn against dense attention.
//
// test-backend-ops compares the backends with each other, so a wrong indexing of
// the [D, H, T, N] layout that both the CPU reference and the CUDA kernels share
// passes there (keelson S-87 M3: the H3 native sol path produced garbage while
// every test was green).  This test pins the semantics instead: with the sink
// ranges covering every block, every block is exact and the pooled tail is
// masked out, so tt_sol_attn must equal the plain softmax attention.
//
// The cases use more than one head on purpose: with H == 1 the row stride D*H
// collapses to D and a layout bug is invisible.

#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-backend.h"
#include "ggml-tt.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static uint32_t rng_state = 0x9e3779b9u;

static float frand() {
    // xorshift32 -> uniform [-1, 1]
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return ((rng_state >> 8) & 0xffff) / 32767.5f - 1.0f;
}

struct case_spec {
    int64_t d;
    int64_t h;
    int64_t t;
};

// the dense softmax attention of one head: [T, D] rows
static void dense_ref(const std::vector<float> & q,
                      const std::vector<float> & k,
                      const std::vector<float> & v,
                      int64_t d, int64_t h, int64_t t,
                      std::vector<float> & out) {
    const float scale = 1.0f/std::sqrt((float) d);
    for (int64_t hd = 0; hd < h; ++hd) {
        for (int64_t r = 0; r < t; ++r) {
            const float * qr = &q[(r*h + hd)*d];
            std::vector<float> s(t);
            float m = -INFINITY;
            for (int64_t c = 0; c < t; ++c) {
                const float * kr = &k[(c*h + hd)*d];
                float acc = 0.0f;
                for (int64_t j = 0; j < d; ++j) {
                    acc += qr[j]*kr[j];
                }
                s[c] = acc*scale;
                m = std::max(m, s[c]);
            }
            float den = 0.0f;
            for (int64_t c = 0; c < t; ++c) {
                s[c] = std::exp(s[c] - m);
                den += s[c];
            }
            float * orow = &out[(r*h + hd)*d];
            for (int64_t j = 0; j < d; ++j) {
                orow[j] = 0.0f;
            }
            for (int64_t c = 0; c < t; ++c) {
                const float * vr = &v[(c*h + hd)*d];
                for (int64_t j = 0; j < d; ++j) {
                    orow[j] += s[c]*vr[j];
                }
            }
            for (int64_t j = 0; j < d; ++j) {
                orow[j] /= den;
            }
        }
    }
}

static bool run_case(ggml_backend_t backend, const case_spec & cs) {
    const int64_t d = cs.d, h = cs.h, t = cs.t;
    const int64_t block = 64;
    const int64_t nk = (t + block - 1)/block;
    const size_t   one = (size_t) d*h*t;

    // the inputs in the declared layout; the heads get different data so that a
    // head mix-up shows
    std::vector<float> q(one), k(one), v(one);
    for (size_t i = 0; i < one; ++i) {
        q[i] = frand();
        k[i] = frand();
        v[i] = frand();
    }
    std::vector<float> ref(one);
    dense_ref(q, k, v, d, h, t, ref);

    ggml_init_params ip = {};
    ip.mem_size   = ggml_tensor_overhead()*16 + ggml_graph_overhead();
    ip.no_alloc   = true;
    ggml_context_ptr ctx(ggml_init(ip));
    GGML_ASSERT(ctx);

    ggml_tensor * tq = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, h, t, 1);
    ggml_tensor * tk = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, h, t, 1);
    ggml_tensor * tv = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, h, t, 1);
    // every block exact: the sinks cover the whole sequence
    ggml_tensor * out = ggml_tt_sol_attn(ctx.get(), tq, tk, tv, (int32_t) block, /*tau =*/ 1.3f,
                                         0, (int32_t) nk, 0, (int32_t) nk);

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    if (!ggml_backend_supports_op(backend, out)) {
        std::printf("  %-8s d=%ld h=%ld t=%ld: not supported\n",
                    ggml_backend_name(backend), (long) d, (long) h, (long) t);
        return false;
    }

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);
    ggml_backend_tensor_set(tq, q.data(), 0, one*sizeof(float));
    ggml_backend_tensor_set(tk, k.data(), 0, one*sizeof(float));
    ggml_backend_tensor_set(tv, v.data(), 0, one*sizeof(float));
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        std::printf("  %s: compute failed\n", ggml_backend_name(backend));
        return false;
    }
    std::vector<float> got(one);
    ggml_backend_tensor_get(out, got.data(), 0, one*sizeof(float));

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < one; ++i) {
        const double e = (double) got[i] - (double) ref[i];
        num += e*e;
        den += (double) ref[i]*(double) ref[i];
    }
    const double relrms = std::sqrt(num/std::max(den, 1e-30));
    const bool ok = relrms < 1e-5;
    std::printf("  %-8s d=%ld h=%ld t=%ld: relrms=%.3e %s\n",
                ggml_backend_name(backend), (long) d, (long) h, (long) t, relrms, ok ? "OK" : "FAIL");
    return ok;
}

// The token-routing path has no eager reference: Comfy's reference ignores
// token_aug.  Pin its set semantics against the CPU route reference on a sparse
// case, so a CPU/CUDA decision mismatch cannot hide behind the all-sink cases.
static bool run_token_case(ggml_backend_t cpu, ggml_backend_t backend,
                           const case_spec & cs) {
    const int64_t d = cs.d, h = cs.h, t = cs.t;
    const int64_t block = 64;
    const int64_t nk = (t + block - 1)/block;
    const size_t   one = (size_t) d*h*t;

    std::vector<float> q(one), k(one), v(one);
    for (size_t i = 0; i < one; ++i) {
        q[i] = frand();
        k[i] = frand();
        v[i] = frand();
    }

    auto compute = [&](ggml_backend_t b, int32_t token_aug, std::vector<float> & got) {
        ggml_init_params ip = {};
        ip.mem_size   = ggml_tensor_overhead()*16 + ggml_graph_overhead();
        ip.no_alloc   = true;
        ggml_context_ptr ctx(ggml_init(ip));
        GGML_ASSERT(ctx);
        ggml_tensor * tq = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, h, t, 1);
        ggml_tensor * tk = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, h, t, 1);
        ggml_tensor * tv = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, h, t, 1);
        ggml_tensor * out = ggml_tt_sol_attn_ext(ctx.get(), tq, tk, tv, (int32_t) block, 1.3f,
                                                 /*sink_kv=*/0, /*sink_kv1=*/1,
                                                 /*sink_q0=*/0, /*sink_q1=*/1,
                                                 token_aug);
        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out);
        GGML_ASSERT(ggml_backend_supports_op(b, out));
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), b));
        GGML_ASSERT(buf);
        ggml_backend_tensor_set(tq, q.data(), 0, one*sizeof(float));
        ggml_backend_tensor_set(tk, k.data(), 0, one*sizeof(float));
        ggml_backend_tensor_set(tv, v.data(), 0, one*sizeof(float));
        GGML_ASSERT(ggml_backend_graph_compute(b, gf) == GGML_STATUS_SUCCESS);
        got.resize(one);
        ggml_backend_tensor_get(out, got.data(), 0, one*sizeof(float));
    };

    std::vector<float> ref, got;
    compute(cpu, 0, ref);
    compute(backend, 256, got);

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < one; ++i) {
        const double e = (double) got[i] - (double) ref[i];
        num += e*e;
        den += (double) ref[i]*(double) ref[i];
    }
    const double relrms = std::sqrt(num/std::max(den, 1e-30));
    const bool ok = relrms < 1e-5;
    std::printf("  token    %-8s d=%ld h=%ld t=%ld: relrms=%.3e %s\n",
                ggml_backend_name(backend), (long) d, (long) h, (long) t, relrms,
                ok ? "OK" : "FAIL");
    return ok;
}

int main(void) {
    ggml_backend_load_all();

    std::vector<ggml_backend_ptr> backends;
    // the CPU reference
    {
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (dev) {
            ggml_backend_t b = ggml_backend_dev_init(dev, nullptr);
            if (b) {
                backends.emplace_back(b);
            }
        }
    }
    // every GPU (the CUDA kernels)
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        ggml_backend_t b = ggml_backend_dev_init(dev, nullptr);
        if (b) {
            backends.emplace_back(b);
        }
    }
    GGML_ASSERT(!backends.empty());

    const std::vector<case_spec> cases = {
        {128, 3, 70},     // the H3 head size, a ragged last block, several heads
        {128, 2, 256},    // the fast path over four full blocks
        { 64, 2, 70},     // the tt_sol_exact path (d != 128)
        {128, 1, 64},     // one head, one block
    };

    int failures = 0;
    for (const ggml_backend_ptr & backendp : backends) {
        ggml_backend_t backend = backendp.get();
        for (const case_spec & cs : cases) {
            rng_state = 0x9e3779b9u;
            if (!run_case(backend, cs)) {
                failures++;
            }
        }
    }

    // Use one sparse case for the token-routing gate.  The first backend is the CPU
    // reference by construction above.
    for (size_t i = 1; i < backends.size(); ++i) {
        rng_state = 0x13572468u;
        if (!run_token_case(backends[0].get(), backends[i].get(), cases[0])) {
            failures++;
        }
    }

    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("OK\n");
    return 0;
}
