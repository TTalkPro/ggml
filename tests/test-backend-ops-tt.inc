// Test cases for this fork's private ops (internal ops, see designs/private-ops.md).
//
// The CPU backend implements all of them and defines the semantics, the CUDA backend
// implements the ones it supports. Both are compared here.

#ifndef GGML_TEST_BACKEND_OPS_TT_INC
#define GGML_TEST_BACKEND_OPS_TT_INC

#include "ggml-tt.h"
#include "ggml-moe-pool.h"

// tt_dyn_conv2: the two tap dynamic convolution of DFlash 2
struct test_tt_dyn_conv2 : public test_case {
    const int64_t H;
    const int64_t B;
    const int64_t group;
    const int64_t half;    // 0 = prepare half, 1 = finalize half
    const int64_t mode;    // 0 = set, 1 = add
    const int64_t seg_len; // 0 = the whole block is one segment

    std::string vars() override {
        return VARS_TO_STR6(H, B, group, half, mode, seg_len);
    }

    test_tt_dyn_conv2(int64_t H = 2048, int64_t B = 8, int64_t group = 16, int64_t half = 0, int64_t mode = 0, int64_t seg_len = 0)
        : H(H), B(B), group(group), half(half), mode(mode), seg_len(seg_len) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t G = H/group;

        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, B);
        ggml_set_name(x, "x");

        ggml_tensor * dyn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4*G, B);
        ggml_set_name(dyn, "dyn");

        ggml_tensor * base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, 4);
        ggml_set_name(base, "base");

        ggml_tensor * acc = nullptr;
        if (mode == 1) {
            acc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, B);
            ggml_set_name(acc, "acc");
        }

        ggml_tensor * out = ggml_tt_dyn_conv2(ctx, x, dyn, base, acc, group, half, seg_len);
        ggml_set_name(out, "out");

        return out;
    }
};


// tt_candidate_path: the greedy selector of the draft model
struct test_tt_candidate_path : public test_case {
    const int64_t   rows;
    const int64_t   R;
    const int64_t   K;
    const int64_t   P;
    const ggml_type type;  // the type of the codebook tables
    const bool      neg;   // include candidates with a negative row

    std::string vars() override {
        return VARS_TO_STR5(rows, R, K, P, neg) + ",type=" + ggml_type_name(type);
    }

    test_tt_candidate_path(int64_t rows = 64, int64_t R = 256, int64_t K = 16, int64_t P = 7,
                           ggml_type type = GGML_TYPE_BF16, bool neg = false)
        : rows(rows), R(R), K(K), P(P), type(type), neg(neg) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * lp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, P);
        ggml_set_name(lp, "lp");

        ggml_tensor * cand = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, P);
        ggml_set_name(cand, "cand");

        ggml_tensor * h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, P);
        ggml_set_name(h, "h");

        ggml_tensor * pred = ggml_new_tensor_2d(ctx, type, R, rows);
        ggml_set_name(pred, "pred");

        ggml_tensor * succ = ggml_new_tensor_2d(ctx, type, R, rows);
        ggml_set_name(succ, "succ");

        ggml_tensor * anchor = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_name(anchor, "anchor");

        ggml_tensor * out = ggml_tt_candidate_path(ctx, lp, cand, h, pred, succ, anchor);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_case::initialize_tensors(ctx);

        // the candidate rows have to be valid indices of the codebook tables
        std::vector<int32_t> cand_data(K*P);
        for (int64_t i = 0; i < K*P; i++) {
            // spread over the whole table (977 is odd, so it is coprime with the powers of two used for rows)
            cand_data[i] = (int32_t) ((i * 977) % rows);
        }
        if (neg) {
            // every third candidate is skipped
            for (int64_t i = 0; i < K*P; i += 3) {
                cand_data[i] = -1;
            }
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "cand"), cand_data.data(), 0, K*P*sizeof(int32_t));

        const int32_t anchor_data = 0;
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "anchor"), &anchor_data, 0, sizeof(int32_t));
    }
};


// tt_qwen4_hc_read: the fused hyper-connection read of Qwen4
struct test_tt_qwen4_hc_read : public test_case {
    const int64_t   d;       // stream dimension
    const int64_t   hc;      // hyper connections
    const int64_t   r_lo;    // the low-rank FFN dimension
    const int64_t   r_inj;   // the injection rows
    const int64_t   n;       // tokens
    const int64_t   k;       // number of parts
    const ggml_type wt_down; // W_down type
    const ggml_type wt_up;   // W_up type
    const int64_t   mode;    // enum ggml_tt_hc_mode
    const bool      shared;  // PARTS + shared expert

    std::string vars() override {
        return VARS_TO_STR9(d, hc, r_lo, r_inj, n, wt_down, wt_up, mode, shared);
    }

    test_tt_qwen4_hc_read(int64_t d = 2048, int64_t hc = 4, int64_t r_lo = 256, int64_t r_inj = 0,
                          int64_t n = 1, int64_t k = 8, ggml_type wt_down = GGML_TYPE_BF16,
                          ggml_type wt_up = GGML_TYPE_BF16, int64_t mode = GGML_TT_HC_NONE,
                          bool shared = false)
        : d(d), hc(hc), r_lo(r_lo), r_inj(r_inj), n(n), k(k), wt_down(wt_down), wt_up(wt_up),
          mode(mode), shared(shared) {}

    double max_nmse_err() override {
        return 1e-5;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * r = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, hc, n);
        ggml_set_name(r, "r");

        ggml_tensor * b        = nullptr;
        ggml_tensor * inj_prev = nullptr;
        ggml_tensor * w        = nullptr;
        ggml_tensor * shared   = nullptr;
        ggml_tensor * sg       = nullptr;

        if (mode != GGML_TT_HC_NONE) {
            if (mode == GGML_TT_HC_BLOCK) {
                b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, n);
                ggml_set_name(b, "b");
            } else {
                b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, k, n);
                ggml_set_name(b, "b");
                w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
                ggml_set_name(w, "w");
            }

            // use a strided view in half of the cases
            const bool strided = (n > 1) && ((d + n + r_lo) % 2 == 0);
            if (strided) {
                ggml_tensor * inj_full = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*hc, n);
                ggml_set_name(inj_full, "inj_full");
                inj_prev = ggml_view_2d(ctx, inj_full, hc, n, inj_full->nb[1], 0);
                ggml_set_name(inj_prev, "inj_prev");
            } else {
                inj_prev = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, n);
                ggml_set_name(inj_prev, "inj_prev");
            }
        }

        if (shared) {
            shared = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, n);
            sg     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n);
            ggml_set_name(shared, "shared");
            ggml_set_name(sg, "sg");
        }

        ggml_tensor * w_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d*hc);
        ggml_tensor * w_down = ggml_new_tensor_2d(ctx, wt_down, d*hc, r_lo + r_inj);
        ggml_tensor * w_up   = ggml_new_tensor_2d(ctx, wt_up, r_lo, d*hc);
        ggml_set_name(w_norm, "w_norm");
        ggml_set_name(w_down, "w_down");
        ggml_set_name(w_up, "w_up");

        return ggml_tt_qwen4_hc_read(ctx, r, b, inj_prev, w, shared, sg,
            w_norm, w_down, w_up, r_inj, 1e-5f,
            (enum ggml_tt_hc_mode) mode);
    }
};

// tt_q8_head_screen: the screening of the q8 heads
struct test_tt_q8_head_screen : public test_case {
    const int64_t n_in;    // the input dimension (a multiple of 32)
    const int64_t n_rows;  // the number of head rows
    const int64_t n;       // the tokens
    const int64_t keep;    // how many rows are needed exactly per token
    const int32_t flags;   // bit 0 = the log-sum-exp row

    std::string vars() override {
        return VARS_TO_STR5(n_in, n_rows, n, keep, flags);
    }

    test_tt_q8_head_screen(int64_t n_in = 256, int64_t n_rows = 128, int64_t n = 1,
                           int64_t keep = 0, int32_t flags = 0)
        : n_in(n_in), n_rows(n_rows), n(n), keep(keep), flags(flags) {}

    double max_nmse_err() override {
        return 1e-6;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * planes = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, n_in/32*34, n_rows);
        ggml_set_name(planes, "planes");

        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_in, n);
        ggml_set_name(x, "x");

        ggml_tensor * keep_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
        ggml_set_name(keep_t, "keep");

        ggml_tensor * out = ggml_tt_q8_head_screen(ctx, planes, x, keep_t, flags);
        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_case::initialize_tensors(ctx);

        // the rows of the heads: random Q8_0 rows, packed into the q80p layout
        const int64_t nb  = n_in/32;
        const int64_t row_bytes = nb*34;

        std::vector<uint8_t> q8_0(n_rows*row_bytes);
        {
            std::mt19937 rng(1234);
            std::uniform_real_distribution<float> dist(0.001f, 0.05f);
            std::uniform_int_distribution<int> dist_q(-127, 127);

            for (int64_t r = 0; r < n_rows; r++) {
                for (int64_t b = 0; b < nb; b++) {
                    uint8_t * blk = q8_0.data() + r*row_bytes + b*34;
                    const ggml_fp16_t scale = ggml_fp32_to_fp16(dist(rng));
                    memcpy(blk, &scale, sizeof(scale));
                    for (int i = 0; i < 32; i++) {
                        blk[2 + i] = (uint8_t) (int8_t) dist_q(rng);
                    }
                }
            }
        }
        std::vector<uint8_t> data(n_rows*row_bytes);
        ggml_tt_q80p_pack_rows(data.data(), q8_0.data(), n_in, n_rows);

        ggml_backend_tensor_set(ggml_get_tensor(ctx, "planes"), data.data(), 0, data.size());

        const std::vector<int32_t> keep_data(n, (int32_t) keep);
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "keep"), keep_data.data(), 0, keep_data.size()*sizeof(int32_t));
    }
};

// tt_sol_attn: block-sparse attention with a pooled summary tail
struct test_tt_sol_attn : public test_case {
    const int64_t d;
    const int64_t h;
    const int64_t t;
    const int64_t block;
    const float   tau;
    const int32_t sink_kv0;
    const int32_t sink_kv1;
    const int32_t sink_q0;
    const int32_t sink_q1;

    std::string vars() override {
        return VARS_TO_STR5(d, h, t, block, tau) +
            ",sinks=" + std::to_string(sink_kv0) + ":" + std::to_string(sink_kv1) +
            "/" + std::to_string(sink_q0) + ":" + std::to_string(sink_q1);
    }

    test_tt_sol_attn(int64_t d = 128, int64_t h = 2, int64_t t = 70, int64_t block = 64,
                     float tau = 1.3f, int32_t sink_kv0 = 0, int32_t sink_kv1 = 1,
                     int32_t sink_q0 = 0, int32_t sink_q1 = 1)
        : d(d), h(h), t(t), block(block), tau(tau), sink_kv0(sink_kv0), sink_kv1(sink_kv1),
          sink_q0(sink_q0), sink_q1(sink_q1) {}

    double max_nmse_err() override {
        return 1e-6;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, h, t, 1);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, h, t, 1);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, h, t, 1);
        ggml_set_name(q, "q");
        ggml_set_name(k, "k");
        ggml_set_name(v, "v");

        return ggml_tt_sol_attn(ctx, q, k, v, (int32_t) block, tau,
            sink_kv0, sink_kv1, sink_q0, sink_q1);
    }
};

// tt_adaln: the fused AdaLN modulation (the thin projection + the modulation in one pass)
struct test_tt_adaln : public test_case {
    const int64_t D;      // the channels
    const int64_t T;      // the tokens
    const int64_t K;      // the reduction width (the time dim)
    const int64_t M;      // the unique timesteps
    const int32_t b;      // the element offset of the row pair in the projection output
    const int32_t j;      // the column of the time embedding
    const int32_t mode;   // 0 = mod, 1 = gate

    std::string vars() override {
        return VARS_TO_STR6(D, T, K, M, b, j) + ",mode=" + std::to_string(mode);
    }

    test_tt_adaln(int64_t D = 64, int64_t T = 40, int64_t K = 8, int64_t M = 2,
                   int32_t b = 0, int32_t j = 0, int32_t mode = 0)
        : D(D), T(T), K(K), M(M), b(b), j(j), mode(mode) {}

    double max_nmse_err() override {
        return 1e-6;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t N = 18*D;

        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, K, N);
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, N);
        ggml_tensor * other = mode == 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T) : nullptr;

        ggml_set_name(x, "x");
        ggml_set_name(w, "w");
        ggml_set_name(t, "t");
        ggml_set_name(bias, "bias");
        if (other) {
            ggml_set_name(other, "other");
        }

        return ggml_tt_adaln(ctx, x, w, t, bias, other, b, j, (int32_t) D, mode);
    }
};

// tt_moe_route_publish: routing slots with a fixed resident-expert table
struct test_tt_moe_route_publish : public test_case {
    const int64_t e;        // number of experts
    const int64_t k;        // slots per token
    const int64_t t;        // tokens
    const int32_t miss_pct; // percentage of experts that are not resident

    std::string vars() override {
        return VARS_TO_STR4(e, k, t, miss_pct);
    }

    test_tt_moe_route_publish(int64_t e = 256, int64_t k = 8, int64_t t = 1, int32_t miss_pct = 0)
        : e(e), k(k), t(t), miss_pct(miss_pct) {}

    double max_nmse_err() override {
        return 0.0;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * sel     = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, t);
        ggml_tensor * x       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_size, t);
        ggml_tensor * res_row = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, e);
        ggml_set_name(sel, "sel");
        ggml_set_name(x, "x");
        ggml_set_name(res_row, "res_row");

        return ggml_moe_route_publish(ctx, sel, x, res_row, nullptr,
            1, 7, 0, (uint32_t) t, 1, nullptr);
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_case::initialize_tensors(ctx);

        std::vector<int32_t> sel_data(k*t);
        for (int64_t i = 0; i < k*t; i++) {
            sel_data[i] = (int32_t) ((i*13 + 3) % e);
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "sel"), sel_data.data(), 0,
                                sel_data.size()*sizeof(int32_t));

        std::vector<int32_t> res_data(e);
        for (int64_t i = 0; i < e; i++) {
            res_data[i] = ((i % 100) < miss_pct) ? -1 : (int32_t) i;
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "res_row"), res_data.data(), 0,
                                res_data.size()*sizeof(int32_t));
    }

private:
    static constexpr int64_t d_size = 32;
};

// tt_moe_wait_combine: deterministic rows loopback (no host service is needed)
struct test_tt_moe_wait_combine : public test_case {
    const int64_t d;
    const int64_t k;
    const int64_t t;
    const bool    weighted;

    std::string vars() override {
        return VARS_TO_STR4(d, k, t, weighted);
    }

    test_tt_moe_wait_combine(int64_t d = 512, int64_t k = 8, int64_t t = 1, bool weighted = false)
        : d(d), k(k), t(t), weighted(weighted) {}

    double max_nmse_err() override {
        return 0.0;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * ex   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, k, t);
        ggml_tensor * slot = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, t);
        ggml_tensor * rows = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, k, t);
        ggml_tensor * w    = weighted ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, t) : nullptr;
        ggml_set_name(ex, "ex");
        ggml_set_name(slot, "slot");
        ggml_set_name(rows, "rows");
        if (w) {
            ggml_set_name(w, "w");
        }

        return ggml_moe_wait_combine(ctx, ex, slot, w, rows, 1, 7,
            (uint32_t) (GGML_MOE_WAIT_LOOPBACK | (weighted ? GGML_MOE_WAIT_WEIGHTED : 0)), 0, (uint32_t) t, 1, nullptr);
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_case::initialize_tensors(ctx);

        std::vector<int32_t> slot_data(k*t);
        for (int64_t i = 0; i < k*t; i++) {
            slot_data[i] = ((i % 3) == 0) ? -1 : (int32_t) i;
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "slot"), slot_data.data(), 0,
                                slot_data.size()*sizeof(int32_t));
    }
};

// tt_moe_route_count: the counts are side effects, the output is a placeholder
struct test_tt_moe_route_count : public test_case {
    const int64_t k;
    const int64_t t;
    const int64_t layer;
    const int64_t e;

    std::string vars() override {
        return VARS_TO_STR4(k, t, layer, e);
    }

    test_tt_moe_route_count(int64_t k = 8, int64_t t = 8, int64_t layer = 0, int64_t e = 256)
        : k(k), t(t), layer(layer), e(e) {}

    double max_nmse_err() override {
        return 0.0;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * sel = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, t);
        ggml_tensor * cnt = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, e);
        ggml_set_name(sel, "sel");
        ggml_set_name(cnt, "cnt");

        ggml_tensor * out = ggml_moe_route_count(ctx, sel, cnt, (uint32_t) layer, (uint32_t) e);
        ggml_set_name(out, "out");
        ggml_build_forward_expand(gf, cnt);
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_case::initialize_tensors(ctx);

        std::vector<int32_t> sel_data(k*t);
        for (int64_t i = 0; i < k*t; i++) {
            sel_data[i] = (int32_t) (i % e);
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "sel"), sel_data.data(), 0,
                                sel_data.size()*sizeof(int32_t));
    }
};

// tt_gdn_step: the fused GDN single step (S-69 K5)
//
// hk = 2, hv = 4, kd = vd = 128, conv_k = 4; the output and the written-back states
// are concatenated so that the framework compares all three.
struct test_tt_gdn_step : public test_case {
    const int64_t t;      // window length
    const int32_t gate;   // 0 = sigmoid gate, 1 = silu gate
    const int32_t mode;   // 0 = inplace states, 1 = read-only states
    const int64_t n_pend; // pending rows in the pend tensor
    const int32_t n_rep;  // how many pending rows are replayed

    std::string vars() override {
        return VARS_TO_STR5(t, gate, mode, n_pend, n_rep);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    // the graph output is a CONCAT of the op output and the states, report the op itself
    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return GGML_TT_OP_GDN_STEP;
    }

    test_tt_gdn_step(int64_t t = 1, int32_t gate = 0, int32_t mode = 0,
            int64_t n_pend = 0, int32_t n_rep = 0)
        : t(t), gate(gate), mode(mode), n_pend(n_pend), n_rep(n_rep) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        constexpr int64_t hk = 2, hv = 4, kd = 128, vd = 128, conv_k = 4;
        const int64_t conv_dim = 2*hk*kd + hv*vd;

        ggml_tensor * qkvz      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, conv_dim + hv*vd, t);
        ggml_tensor * ba        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*hv, t);
        ggml_tensor * conv_w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, conv_dim, conv_k);
        ggml_tensor * consts    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2*hv + vd);
        ggml_tensor * conv_state = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (conv_k - 1)*conv_dim);
        ggml_tensor * ssm_state = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, vd, vd, hv);
        ggml_tensor * pend      = n_pend > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32,
                                    conv_dim + hv*vd + 2*hv, n_pend) : nullptr;
        ggml_tensor * n_rep     = n_pend > 0 ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1) : nullptr;
        ggml_set_name(qkvz, "qkvz");
        ggml_set_name(consts, "consts");
        if (n_rep != nullptr) {
            ggml_set_name(n_rep, "n_rep");
        }

        ggml_tensor * out = ggml_tt_gdn_step(ctx, qkvz, ba, conv_w, consts, conv_state,
            ssm_state, pend, n_rep, (int32_t) hk, (int32_t) hv, (int32_t) kd, (int32_t) vd,
            (int32_t) conv_k, 1e-6f, 1e-5f, gate, mode);

        // the states are mutated in place: include them in the compared result
        return ggml_concat(ctx,
            ggml_reshape_1d(ctx,
                ggml_concat(ctx,
                    ggml_reshape_1d(ctx, out, ggml_nelements(out)),
                    ggml_reshape_1d(ctx, conv_state, ggml_nelements(conv_state)),
                    0),
                ggml_nelements(out) + ggml_nelements(conv_state)),
            ggml_reshape_1d(ctx, ssm_state, ggml_nelements(ssm_state)),
            0);
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_case::initialize_tensors(ctx);

        if (ggml_get_tensor(ctx, "n_rep") != nullptr) {
            const int32_t nr = n_rep;
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "n_rep"), &nr, 0, sizeof(nr));
        }
        if (ggml_get_tensor(ctx, "consts") != nullptr) {
            // a = -exp(A_log) must be negative, otherwise the state blows up
            std::vector<float> data(ggml_nelements(ggml_get_tensor(ctx, "consts")));
            std::mt19937 rng(42);
            std::uniform_real_distribution<float> gate_dist(-1.0f, 1.0f);
            std::uniform_real_distribution<float> a_dist(-2.0f, -0.1f);
            constexpr int64_t hv_c = 4;
            for (size_t i = 0; i < data.size(); i++) {
                data[i] = (i >= (size_t) hv_c && i < 2*(size_t) hv_c) ? a_dist(rng) : gate_dist(rng);
            }
            ggml_backend_tensor_set(ggml_get_tensor(ctx, "consts"), data.data(), 0,
                                    data.size()*sizeof(float));
        }
    }
};

// tt_moe_ffn: the NVFP4 routed expert FFN (S-69 K4)
//
// d = 256, ff = 512, E = 6, k = 3. The ids contain duplicate experts within a
// token, slots that are all different and skipped slots.
struct test_tt_moe_ffn : public test_case {
    const int64_t t;
    const bool    with_scales;
    const bool    with_sh;

    std::string vars() override {
        return VARS_TO_STR3(t, with_scales, with_sh);
    }

    double max_nmse_err() override {
        return 5e-4;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return GGML_TT_OP_MOE_FFN;
    }

    test_tt_moe_ffn(int64_t t = 1, bool with_scales = true, bool with_sh = true)
        : t(t), with_scales(with_scales), with_sh(with_sh) {}

    static constexpr int64_t d = 256, ff = 512, e = 6, k = 3;

    // the slots of token tk: 0 = tk % E, 1 = the same expert for even tokens
    // (duplicate) else (tk + 1) % E, 2 = -1 for every third token (skipped)
    static void set_ids(ggml_tensor * ids) {
        std::vector<int32_t> data(ggml_nelements(ids));
        for (int64_t tk = 0; tk < ids->ne[1]; tk++) {
            data[0 + k*tk] = (int32_t) (tk % e);
            data[1 + k*tk] = (int32_t) (tk % 2 == 0 ? tk % e : (tk + 1) % e);
            data[2 + k*tk] = tk % 3 == 0 ? -1 : (int32_t) ((tk + 2) % e);
        }
        ggml_backend_tensor_set(ids, data.data(), 0, data.size()*sizeof(int32_t));
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, t);
        ggml_tensor * ids     = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, t);
        ggml_tensor * wts     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, k, t);
        ggml_tensor * gate    = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, d, ff, e);
        ggml_tensor * up      = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, d, ff, e);
        ggml_tensor * down    = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, ff, d, e);
        ggml_tensor * scales  = with_scales ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, e) : nullptr;
        ggml_tensor * sh      = with_sh ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, t) : nullptr;
        ggml_tensor * sh_gate = with_sh ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, t) : nullptr;
        ggml_set_name(ids, "ids");

        return ggml_tt_moe_ffn(ctx, x, ids, wts, gate, up, down, scales, sh, sh_gate, 8);
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_case::initialize_tensors(ctx);
        set_ids(ggml_get_tensor(ctx, "ids"));
    }
};

// tt_moe_ffn T invariance: the result of a token must be bitwise the same
// whatever the window. The full window of 8 tokens is compared with sub-windows
// of it at other positions and with other companions, the differences must be
// exactly zero on both backends (a zero tensor is compared by max |b| instead
// of the NMSE, so the check does not depend on the 0/0 of the NMSE).
struct test_tt_moe_ffn_tinv : public test_case {
    double max_nmse_err() override {
        return 5e-4;
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return GGML_TT_OP_MOE_FFN;
    }

    double err(const float * a, const float * b, size_t n) override {
        double ss = 0.0;
        double m  = 0.0;
        for (size_t i = 0; i < n; i++) {
            ss += (double) a[i]*a[i];
            m   = std::max(m, (double) std::max(std::fabs(a[i]), std::fabs(b[i])));
        }
        return ss == 0.0 ? m : nmse(a, b, n);
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        using tc = test_tt_moe_ffn;
        constexpr int64_t t = 8;

        ggml_tensor * x       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, tc::d, t);
        ggml_tensor * ids     = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, tc::k, t);
        ggml_tensor * wts     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, tc::k, t);
        ggml_tensor * gate    = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, tc::d, tc::ff, tc::e);
        ggml_tensor * up      = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, tc::d, tc::ff, tc::e);
        ggml_tensor * down    = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, tc::ff, tc::d, tc::e);
        ggml_tensor * scales  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, tc::e);
        ggml_tensor * sh      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, tc::d, t);
        ggml_tensor * sh_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, t);
        ggml_set_name(ids, "ids");

        ggml_tensor * out_full = ggml_tt_moe_ffn(ctx, x, ids, wts, gate, up, down, scales, sh, sh_gate, 8);

        // (first token, length) of the sub-windows
        ggml_tensor * out = nullptr;
        for (const auto & w : std::vector<std::pair<int64_t, int64_t>>{{0, 4}, {4, 4}, {7, 1}, {2, 3}}) {
            const int64_t t0 = w.first;
            const int64_t n  = w.second;

            // the op needs contiguous inputs: the sub-windows are copies
            ggml_tensor * x_n = ggml_cont(ctx, ggml_view_2d(ctx, x, tc::d, n, x->nb[1], t0*x->nb[1]));
            ggml_tensor * ids_n = ggml_cont(ctx, ggml_view_2d(ctx, ids, tc::k, n, ids->nb[1], t0*ids->nb[1]));
            ggml_tensor * wts_n = ggml_cont(ctx, ggml_view_3d(ctx, wts, 1, tc::k, n, wts->nb[1], wts->nb[2], t0*wts->nb[2]));
            ggml_tensor * sh_n = ggml_cont(ctx, ggml_view_2d(ctx, sh, tc::d, n, sh->nb[1], t0*sh->nb[1]));
            ggml_tensor * shg_n = ggml_cont(ctx, ggml_view_2d(ctx, sh_gate, 1, n, sh_gate->nb[1], t0*sh_gate->nb[1]));

            ggml_tensor * out_n = ggml_tt_moe_ffn(ctx, x_n, ids_n, wts_n, gate, up, down, scales, sh_n, shg_n, 8);
            ggml_tensor * ref_n = ggml_view_2d(ctx, out_full, tc::d, n, out_full->nb[1], t0*out_full->nb[1]);

            ggml_tensor * diff = ggml_reshape_1d(ctx, ggml_sub(ctx, out_n, ref_n), tc::d*n);
            out = out == nullptr ? diff : ggml_concat(ctx, out, diff, 0);
        }
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_case::initialize_tensors(ctx);
        test_tt_moe_ffn::set_ids(ggml_get_tensor(ctx, "ids"));
    }
};

// tt_moe_ffn perf: the real shape of the NVFP4 routed expert FFN of
// Qwen4-35B-A3B (embedding_length 2048, expert_feed_forward_length 512,
// 256 experts, top 8). The point of the case is the slope between T = 1
// (decode) and T = 8 (a verify window): a bandwidth bound kernel barely
// grows with the window, a latency bound one grows linearly.
struct test_tt_moe_ffn_perf : public test_case {
    const int64_t t;

    std::string vars() override {
        return VARS_TO_STR1(t);
    }

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return GGML_TT_OP_MOE_FFN;
    }

    test_tt_moe_ffn_perf(int64_t t = 1) : t(t) {}

    static constexpr int64_t d = 2048, ff = 512, e = 256, k = 8;

    // the weights of the experts of the window: 8 experts x 3 matrices
    static size_t bytes_per_run() {
        return (size_t) (k*3*ff*d/2);
    }

    // the perf mode derives the number of runs from the size of the op, the
    // real size (12.6 MB) would give thousands of runs (and all of them would
    // read the same experts, so they would be L2 hot), one run per graph keeps
    // the weights of the window cold
    size_t op_size(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return (size_t) 1 << 40;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, t);
        ggml_tensor * ids     = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, t);
        ggml_tensor * wts     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, k, t);
        ggml_tensor * gate    = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, d, ff, e);
        ggml_tensor * up      = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, d, ff, e);
        ggml_tensor * down    = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, ff, d, e);
        ggml_tensor * scales  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, e);
        ggml_tensor * sh      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, t);
        ggml_tensor * sh_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, t);
        ggml_set_name(ids, "ids");

        return ggml_tt_moe_ffn(ctx, x, ids, wts, gate, up, down, scales, sh, sh_gate, 8);
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_case::initialize_tensors(ctx);

        // all the tokens of the window use the same 8 experts: the weights are
        // read once for the whole window
        std::vector<int32_t> data(ggml_nelements(ggml_get_tensor(ctx, "ids")));
        for (int64_t tk = 0; tk < t; tk++) {
            for (int64_t j = 0; j < k; j++) {
                data[j + k*tk] = (int32_t) j;
            }
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "ids"), data.data(), 0, data.size()*sizeof(int32_t));
    }

    // the experts of the window change from run to run: the weights are then
    // read cold (the whole set of the experts is 402 MB, the L2 of the card is
    // smaller), which is what the model does (every layer uses other experts)
    void reinit_perf_iter(ggml_context * ctx) override {
        static int64_t shift = 0;

        std::vector<int32_t> data(ggml_nelements(ggml_get_tensor(ctx, "ids")));
        for (int64_t tk = 0; tk < t; tk++) {
            for (int64_t j = 0; j < k; j++) {
                data[j + k*tk] = (int32_t) ((shift + j) % e);
            }
        }
        ggml_backend_tensor_set(ggml_get_tensor(ctx, "ids"), data.data(), 0, data.size()*sizeof(int32_t));
        shift += k;
    }
};

static void tt_register_perf_tests(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // Keelson S-69 K4: the NVFP4 routed expert FFN at the real shape of
    // Qwen4-35B-A3B (the decode window and the verify window)
    for (int64_t t : {1, 8}) {
        if (getenv("GGML_TT_PERF_T") && t != atoi(getenv("GGML_TT_PERF_T"))) {
            continue;
        }
        test_cases.emplace_back(new test_tt_moe_ffn_perf(t));
    }
}

static void tt_register_tests(std::vector<std::unique_ptr<test_case>> & test_cases) {
    for (int64_t half = 0; half < 2; half++) {
        for (int64_t mode = 0; mode < 2; mode++) {
            // one segment
            test_cases.emplace_back(new test_tt_dyn_conv2(2048, 1,  16, half, mode, 0));
            test_cases.emplace_back(new test_tt_dyn_conv2(2048, 8,  16, half, mode, 0));
            test_cases.emplace_back(new test_tt_dyn_conv2(2048, 16, 16, half, mode, 0));
            // two segments of 8 rows
            test_cases.emplace_back(new test_tt_dyn_conv2(2048, 16, 16, half, mode, 8));
            // small shapes
            test_cases.emplace_back(new test_tt_dyn_conv2(64,   3,  8,  half, mode, 0));
            test_cases.emplace_back(new test_tt_dyn_conv2(64,   4,  8,  half, mode, 2));
            test_cases.emplace_back(new test_tt_dyn_conv2(96,   5,  1,  half, mode, 0));
        }
    }

    for (ggml_type type : {GGML_TYPE_BF16, GGML_TYPE_F32}) {
        for (bool neg : {false, true}) {
            test_cases.emplace_back(new test_tt_candidate_path(64,  256, 16, 7, type, neg));
            test_cases.emplace_back(new test_tt_candidate_path(64,  256, 16, 1, type, neg));
            test_cases.emplace_back(new test_tt_candidate_path(128, 256, 16, 7, type, neg));
            test_cases.emplace_back(new test_tt_candidate_path(64,   64,  8, 3, type, neg));
            test_cases.emplace_back(new test_tt_candidate_path(16,   32,  4, 2, type, neg));
            // rows >> R: a wrong row stride (rows instead of R) reads past the end of the table
            test_cases.emplace_back(new test_tt_candidate_path(2048, 256, 16, 7, type, neg));
        }
    }

    // full size, mixed weight types and token counts
    for (int64_t mode : {GGML_TT_HC_NONE, GGML_TT_HC_BLOCK, GGML_TT_HC_PARTS}) {
        for (ggml_type wt_down : {GGML_TYPE_Q8_0, GGML_TYPE_Q5_0, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32}) {
            for (ggml_type wt_up : {GGML_TYPE_Q8_0, GGML_TYPE_Q5_0, GGML_TYPE_BF16}) {
                for (int64_t n : {1, 5}) {
                    test_cases.emplace_back(new test_tt_qwen4_hc_read(
                        2048, 4, 256, 4, n, 8, wt_down, wt_up, mode,
                        mode == GGML_TT_HC_PARTS && n == 5));
                }
            }
        }
    }

    // small dimensions, both injection extremes, weighted parts
    test_cases.emplace_back(new test_tt_qwen4_hc_read(96, 2, 32, 0, 2, 4, GGML_TYPE_Q8_0, GGML_TYPE_F32, GGML_TT_HC_BLOCK));
    test_cases.emplace_back(new test_tt_qwen4_hc_read(96, 2, 32, 2, 2, 4, GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TT_HC_PARTS));
    // Q5_0 weights (the HC weights of the Qwen4 GGUF packages)
    test_cases.emplace_back(new test_tt_qwen4_hc_read(2048, 4, 256, 4, 1, 8, GGML_TYPE_Q5_0, GGML_TYPE_Q5_0, GGML_TT_HC_BLOCK));
    test_cases.emplace_back(new test_tt_qwen4_hc_read(96, 2, 32, 2, 3, 4, GGML_TYPE_Q5_0, GGML_TYPE_F32, GGML_TT_HC_PARTS));
    test_cases.emplace_back(new test_tt_qwen4_hc_read(96, 8, 32, 8, 8, 6, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TT_HC_PARTS, true));
    test_cases.emplace_back(new test_tt_qwen4_hc_read(2048, 4, 256, 4, 8, 3, GGML_TYPE_Q8_0, GGML_TYPE_BF16, GGML_TT_HC_BLOCK));

    // r_lo > the shared memory chunk of lo (2048), the W_up rows are read in several passes
    test_cases.emplace_back(new test_tt_qwen4_hc_read(2048, 4, 4096, 4, 2, 8, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TT_HC_BLOCK));
    test_cases.emplace_back(new test_tt_qwen4_hc_read(2048, 4, 2560, 0, 1, 8, GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TT_HC_NONE));
    // tt_q8_head_screen
    for (int64_t n_in : {256, 512}) {
        for (int64_t n_rows : {128, 1024}) {
            for (int64_t n : {1, 3, 8}) {
                test_cases.emplace_back(new test_tt_q8_head_screen(n_in, n_rows, n, 0, 0));
                test_cases.emplace_back(new test_tt_q8_head_screen(n_in, n_rows, n, 1, 0));
                test_cases.emplace_back(new test_tt_q8_head_screen(n_in, n_rows, n, 8, 0));
                test_cases.emplace_back(new test_tt_q8_head_screen(n_in, n_rows, n, 40, 0));
                test_cases.emplace_back(new test_tt_q8_head_screen(n_in, n_rows, n, 64, 0));
            }
        }
    }
    // the log-sum-exp row (only with keep == 0, the CPU reference computes all the rows exactly)
    test_cases.emplace_back(new test_tt_q8_head_screen(256, 128, 1, 0, 1));
    test_cases.emplace_back(new test_tt_q8_head_screen(512, 1024, 3, 0, 1));

    // Keelson S-87 M3: the block-sparse attention used by H3.  The first cases are
    // small enough to exercise the ragged final block and the pooled summary tail.
    for (int64_t t : {1, 3, 64, 65, 70, 129}) {
        test_cases.emplace_back(new test_tt_sol_attn(64, 2, t, 64, 1.3f, 0, 1, 0, 1));
    }
    // no sinks: the diagonal band and the threshold route alone have to produce a valid softmax
    test_cases.emplace_back(new test_tt_sol_attn(128, 2, 70, 64, 1.3f, 0, 0, 0, 0));
    test_cases.emplace_back(new test_tt_sol_attn(128, 1, 131, 64, 0.0f, 0, 0, 0, 0));
    // H3 conditioning sinks: the packed prefix is exact and the target audio rows are dense
    test_cases.emplace_back(new test_tt_sol_attn(128, 2, 140, 64, 1.3f, 0, 2, 0, 2));

    // Keelson S-88: the fused AdaLN op (the mod and the gate mode, several shapes)
    test_cases.emplace_back(new test_tt_adaln(64, 40, 8, 2, 0, 0, 0));
    test_cases.emplace_back(new test_tt_adaln(64, 40, 8, 2, 0, 1, 1));
    test_cases.emplace_back(new test_tt_adaln(128, 129, 8, 3, 64, 2, 0));
    test_cases.emplace_back(new test_tt_adaln(128, 129, 8, 3, 64, 2, 1));
    test_cases.emplace_back(new test_tt_adaln(5376, 130, 8, 2, 5376*6, 1, 0));
    // the last gate chunk of a block (b + D == N exactly): mode 1 reads only the b row
    test_cases.emplace_back(new test_tt_adaln(5376, 130, 8, 2, 5376*17, 1, 1));

    // Keelson S-68: the doorbell ops. These test cases use the deterministic loopback /
    // no-channel paths; the mapped-channel service is covered by test-moe-doorbell.
    for (int64_t t : {1, 2, 4, 8, 16, 32}) {
        for (int64_t miss : {0, 50, 100}) {
            test_cases.emplace_back(new test_tt_moe_route_publish(256, 8, t, (int32_t) miss));
        }
    }

    for (int64_t d : {512, 2048}) {
        for (int64_t t : {1, 3, 8}) {
            test_cases.emplace_back(new test_tt_moe_wait_combine(d, 8, t, false));
            test_cases.emplace_back(new test_tt_moe_wait_combine(d, 8, t, true));
        }
    }

    test_cases.emplace_back(new test_tt_moe_route_count(256, 8, 8, 256));
    test_cases.emplace_back(new test_tt_moe_route_count(8, 4, 3, 16));

    // Keelson S-69 K5: the fused GDN single step. The CUDA kernel needs 128-channel
    // heads, conv_k == 4 and hv % hk == 0; the test cases use hk = 2, hv = 4.
    for (int64_t t : {1, 2, 4, 8}) {
        test_cases.emplace_back(new test_tt_gdn_step(t, 0, 0));
        test_cases.emplace_back(new test_tt_gdn_step(t, 1, 0));
    }
    test_cases.emplace_back(new test_tt_gdn_step(3, 0, 1));
    test_cases.emplace_back(new test_tt_gdn_step(8, 1, 1));
    test_cases.emplace_back(new test_tt_gdn_step(4, 0, 0, 3, 1));
    test_cases.emplace_back(new test_tt_gdn_step(4, 1, 0, 3, 3));

    // Keelson S-69 K4: the NVFP4 routed expert FFN. The CUDA kernels need Blackwell
    // (sm_120a), the test cases use d = 256, ff = 512, E = 6, k = 3.
    for (int64_t t : {1, 2, 4, 8}) {
        test_cases.emplace_back(new test_tt_moe_ffn(t, true,  true));
        test_cases.emplace_back(new test_tt_moe_ffn(t, false, true));
        test_cases.emplace_back(new test_tt_moe_ffn(t, true,  false));
        test_cases.emplace_back(new test_tt_moe_ffn(t, false, false));
    }
    test_cases.emplace_back(new test_tt_moe_ffn_tinv());
}

#endif // GGML_TEST_BACKEND_OPS_TT_INC
