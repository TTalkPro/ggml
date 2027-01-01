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

#include <algorithm>
#include <cmath>
#include <cstdlib>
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

// The BF16 tier: bf16 Q/K/V on the GPU (d == 128 takes the tensor-core qblock kernel,
// SEXTANT_TT_SOL_MMA=0 the scalar one), gated on the scalar kernel and on the dense
// reference / the CPU path of the bf16-rounded inputs.  The tolerance is the bf16
// rounding of the P tile of the mma kernel (2^-9 relative per term).
static bool run_bf16_case(ggml_backend_t backend, const case_spec & cs, int32_t token_aug, int all_but_last = 0) {
    const int64_t d = cs.d, h = cs.h, t = cs.t;
    const int64_t block = 64;
    const int64_t nk = (t + block - 1)/block;
    const size_t   one = (size_t) d*h*t;

    // the inputs rounded to bf16 (so every reference sees the same values)
    std::vector<float> q(one), k(one), v(one);
    for (size_t i = 0; i < one; ++i) {
        q[i] = frand();
        k[i] = frand();
        v[i] = frand();
    }
    std::vector<ggml_bf16_t> qb(one), kb(one), vb(one);
    ggml_fp32_to_bf16_row(q.data(), qb.data(), (int64_t) one);
    ggml_fp32_to_bf16_row(k.data(), kb.data(), (int64_t) one);
    ggml_fp32_to_bf16_row(v.data(), vb.data(), (int64_t) one);
    ggml_bf16_to_fp32_row(qb.data(), q.data(), (int64_t) one);
    ggml_bf16_to_fp32_row(kb.data(), k.data(), (int64_t) one);
    ggml_bf16_to_fp32_row(vb.data(), v.data(), (int64_t) one);

    auto compute = [&](ggml_backend_t b, bool bf16, std::vector<float> & got) {
        ggml_init_params ip = {};
        ip.mem_size   = ggml_tensor_overhead()*16 + ggml_graph_overhead();
        ip.no_alloc   = true;
        ggml_context_ptr ctx(ggml_init(ip));
        GGML_ASSERT(ctx);
        const ggml_type ty = bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F32;
        ggml_tensor * tq = ggml_new_tensor_4d(ctx.get(), ty, d, h, t, 1);
        ggml_tensor * tk = ggml_new_tensor_4d(ctx.get(), ty, d, h, t, 1);
        ggml_tensor * tv = ggml_new_tensor_4d(ctx.get(), ty, d, h, t, 1);
        ggml_tensor * out = ggml_tt_sol_attn_ext(ctx.get(), tq, tk, tv, (int32_t) block, 1.3f,
                                                 /*sink_kv=*/0, /*sink_kv1=*/all_but_last == 1 ? (int32_t) nk - 1 : ((token_aug || all_but_last == 2) ? 1 : (int32_t) nk),
                                                 /*sink_q0=*/0, /*sink_q1=*/all_but_last == 1 ? (int32_t) nk - 1 : ((token_aug || all_but_last == 2) ? 1 : (int32_t) nk),
                                                 token_aug);
        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out);
        GGML_ASSERT(ggml_backend_supports_op(b, out));
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), b));
        GGML_ASSERT(buf);
        const size_t nbytes = one*(bf16 ? sizeof(ggml_bf16_t) : sizeof(float));
        ggml_backend_tensor_set(tq, bf16 ? (const void *) qb.data() : (const void *) q.data(), 0, nbytes);
        ggml_backend_tensor_set(tk, bf16 ? (const void *) kb.data() : (const void *) k.data(), 0, nbytes);
        ggml_backend_tensor_set(tv, bf16 ? (const void *) vb.data() : (const void *) v.data(), 0, nbytes);
        GGML_ASSERT(ggml_backend_graph_compute(b, gf) == GGML_STATUS_SUCCESS);
        got.resize(one);
        ggml_backend_tensor_get(out, got.data(), 0, one*sizeof(float));
    };

    std::vector<float> mma, scalar, cpu;
    unsetenv("SEXTANT_TT_SOL_MMA");
    compute(backend, true, mma);
    setenv("SEXTANT_TT_SOL_MMA", "0", 1);
    compute(backend, true, scalar);
    unsetenv("SEXTANT_TT_SOL_MMA");
    {   // the CPU path of the same (rounded) values in F32: the exact-products reference
        ggml_backend_t cpu_be = ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);
        compute(cpu_be, false, cpu);
        ggml_backend_free(cpu_be);
    }

    auto relrms_of = [&](const std::vector<float> & a, const std::vector<float> & b) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < one; ++i) {
            const double e = (double) a[i] - (double) b[i];
            num += e*e;
            den += (double) b[i]*(double) b[i];
        }
        return std::sqrt(num/std::max(den, 1e-30));
    };
    double r_scalar = relrms_of(mma, scalar);
    double r_cpu_mma    = relrms_of(mma, cpu);
    double r_cpu_scalar = relrms_of(scalar, cpu);
    // the dense reference applies only when every block is exact (the all / abl configurations;
    // the band one has pooled blocks by construction)
    const bool dense_applies = token_aug == 0 && all_but_last != 2;
    double r_ref    = 0.0;
    if (dense_applies) {
        std::vector<float> ref(one);
        dense_ref(q, k, v, d, h, t, ref);
        r_ref = relrms_of(mma, ref);
    }
    const bool ok = r_scalar < 3e-3 && r_cpu_mma < 3e-3 && (!dense_applies || r_ref < 3e-3);
    if (!ok && std::getenv("SOL_DEBUG_ROWS")) {
    }
    if (!ok && std::getenv("SOL_DEBUG_ROWS")) {
        // per-row error: (head, query block, row) of the worst rows
        std::vector<std::pair<double, size_t>> rows_err(t*h);
        for (int64_t r = 0; r < t; ++r)
            for (int64_t hd = 0; hd < h; ++hd) {
                double num = 0.0, den = 0.0;
                for (int64_t j = 0; j < d; ++j) {
                    const double e = (double) mma[(r*h + hd)*d + j] - (double) cpu[(r*h + hd)*d + j];
                    num += e*e;
                    den += (double) cpu[(r*h + hd)*d + j]*(double) cpu[(r*h + hd)*d + j];
                }
                rows_err[(size_t) r*h + hd] = { std::sqrt(num/std::max(den, 1e-30)), (size_t) (r*h + hd) };
            }
        std::sort(rows_err.begin(), rows_err.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        for (int i = 0; i < 6; ++i) {
            const size_t idx = rows_err[i].second;
            std::printf("    row %zu (head %zu, qb %zu): rel=%.3e  mma[0..3]=%.4f %.4f %.4f %.4f  cpu=%.4f %.4f %.4f %.4f\n",
                        idx, idx%h, (idx/h)/64, rows_err[i].first,
                        mma[idx*d], mma[idx*d+1], mma[idx*d+2], mma[idx*d+3],
                        cpu[idx*d], cpu[idx*d+1], cpu[idx*d+2], cpu[idx*d+3]);
        }
        double per_qb[8] = {}, tot = 0.0;
        for (size_t idx = 0; idx < (size_t) (t*h); ++idx) {
            double num = 0.0;
            for (int64_t j = 0; j < d; ++j) {
                const double e = (double) mma[idx*d + j] - (double) cpu[idx*d + j];
                num += e*e;
            }
            per_qb[(idx/h)/64] += num;
            tot += num;
        }
        for (int qb = 0; qb < (int) (t/64 + (t%64 ? 1 : 0)); ++qb) std::printf("    qb %d: share of squared error=%.3f\n", qb, per_qb[qb]/tot);
        for (int i = 0; i < 3; ++i) {
            const size_t idx = rows_err[i].second;
            double cn = 0.0, en = 0.0, sn = 0.0;
            for (int64_t j = 0; j < d; ++j) {
                cn += (double) cpu[idx*d + j]*(double) cpu[idx*d + j];
                en += ((double) mma[idx*d + j] - (double) cpu[idx*d + j])*((double) mma[idx*d + j] - (double) cpu[idx*d + j]);
                sn += ((double) scalar[idx*d + j] - (double) cpu[idx*d + j])*((double) scalar[idx*d + j] - (double) cpu[idx*d + j]);
            }
            std::printf("    worst %d: row %zu |cpu|=%.4e |mma-cpu|=%.4e |scalar-cpu|=%.4e\n", i, idx, std::sqrt(cn), std::sqrt(en), std::sqrt(sn));
        }
    }
    std::printf("  bf16 %-4s %-8s d=%ld h=%ld t=%ld: vs scalar=%.3e vs dense=%.3e mma-cpu=%.3e scalar-cpu=%.3e %s\n",
                all_but_last == 1 ? "abl" : (all_but_last == 2 ? "band" : (token_aug ? "tok" : "all")), ggml_backend_name(backend), (long) d, (long) h, (long) t,
                r_scalar, r_ref, r_cpu_mma, r_cpu_scalar, ok ? "OK" : "FAIL");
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

    // The BF16 tier (S-87 M7): the H3 video DiT feeds bf16 Q/K/V and d == 128 takes
    // the tensor-core qblock kernel.  Its gate is the scalar qblock kernel on the same
    // bf16 inputs (SEXTANT_TT_SOL_MMA=0) and the dense reference of the rounded inputs.
    for (size_t i = 0; i < backends.size(); ++i) {
        ggml_backend_t backend = backends[i].get();
        if (ggml_backend_name(backend) != std::string("CUDA0")) {
            continue;
        }
        const std::vector<case_spec> bf16_cases = {
            {128, 3, 70},     // a ragged last block, several heads
            {128, 2, 256},    // four full blocks
            {128, 2, 200},    // the ragged last block over several blocks
            {128, 1, 64},     // one block
        };
        for (const case_spec & cs : bf16_cases) {
            rng_state = 0x2468ace0u;
            if (!run_bf16_case(backend, cs, 0)) {  // all exact (the sinks cover everything)
                failures++;
            }
            rng_state = 0x2468ace0u;
            if (!run_bf16_case(backend, cs, 256)) {  // sparse + token routing
                failures++;
            }
            rng_state = 0x2468ace0u;
            if (!run_bf16_case(backend, cs, 0, 1)) {  // every block exact except the last (pooled tail)
                failures++;
            }
            rng_state = 0x2468ace0u;
            if (!run_bf16_case(backend, cs, 0, 2)) {  // band + block 0 only (no token routing), the rest pooled
                failures++;
            }
        }
    }

    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("OK\n");
    return 0;
}
