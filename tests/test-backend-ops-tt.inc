// Test cases for this fork's private ops (internal ops, see designs/private-ops.md).
//
// The CPU backend implements all of them and defines the semantics, the CUDA backend
// implements the ones it supports. Both are compared here.

#ifndef GGML_TEST_BACKEND_OPS_TT_INC
#define GGML_TEST_BACKEND_OPS_TT_INC

#include "ggml-tt.h"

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
            cand_data[i] = (int32_t) (i % rows);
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
        }
    }
}

#endif // GGML_TEST_BACKEND_OPS_TT_INC
