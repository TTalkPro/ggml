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
}

#endif // GGML_TEST_BACKEND_OPS_TT_INC
