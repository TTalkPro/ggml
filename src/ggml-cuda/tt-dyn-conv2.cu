#include "tt-ops.cuh"

#include "ggml-tt.h"
#include "common-context.cuh"
#include "quantize.cuh"

#include <cstdint>

#define CUDA_TT_DYN_CONV2_BLOCK_SIZE 256

// tt_dyn_conv2: the two tap dynamic convolution of DFlash 2
//
//   out[t, c] = (base[c, 2h]   + dyn[2h*G + c/group, t]) * x[c, t]
//             + (t is not the first row of its segment
//                ? (base[c, 2h+1] + dyn[2h*G + G + c/group, t]) * x[c, t-1]
//                : 0)
//   (+ acc[t, c] if mode == add)
//
// with H = x->ne[0], B = x->ne[1], G = H/group.
static __global__ void __launch_bounds__(CUDA_TT_DYN_CONV2_BLOCK_SIZE) tt_dyn_conv2_f32(
        const float * GGML_CUDA_RESTRICT x,
        const float * GGML_CUDA_RESTRICT dyn,
        const float * GGML_CUDA_RESTRICT base,
        const float * GGML_CUDA_RESTRICT acc,
        float       * GGML_CUDA_RESTRICT dst,
        const int64_t H,
        const int64_t B,
        const int64_t G,
        const int     group,
        const int     half,
        const int     mode,
        const int     seg_len) {

    const int64_t n = H*B;

    ggml_cuda_pdl_sync();

    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < n; i += (int64_t) blockDim.x*gridDim.x) {
        const int64_t c = i % H;    // channel
        const int64_t t = i / H;    // row of the block

        const int64_t g = c / group;

        const float w0 = base[c + (2*half + 0)*H];
        const float w1 = base[c + (2*half + 1)*H];

        const float d0 = dyn[2*half*G     + g + t*4*G];
        const float d1 = dyn[2*half*G + G + g + t*4*G];

        float v = (w0 + d0)*x[i];

        const bool seg_start = seg_len > 0 ? (t % seg_len == 0) : (t == 0);
        if (!seg_start) {
            v += (w1 + d1)*x[i - H];
        }

        if (mode == 1) {
            v += acc[i];
        }

        dst[i] = v;
    }
}

bool ggml_cuda_tt_dyn_conv2_supported(const ggml_tensor * op) {
    if (ggml_cuda_tt_op_disabled(GGML_TT_OP_DYN_CONV2)) {
        return false;
    }

    const ggml_tensor * x    = op->src[0];
    const ggml_tensor * dyn  = op->src[1];
    const ggml_tensor * base = op->src[2];
    const ggml_tensor * acc  = op->src[3]; // optional

    if (op->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || dyn->type != GGML_TYPE_F32 || base->type != GGML_TYPE_F32) {
        return false;
    }
    if (acc != NULL && acc->type != GGML_TYPE_F32) {
        return false;
    }

    if (x->ne[2] != 1 || x->ne[3] != 1 || dyn->ne[2] != 1 || dyn->ne[3] != 1 || base->ne[2] != 1 || base->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(dyn) || !ggml_is_contiguous(base) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (acc != NULL && !ggml_is_contiguous(acc)) {
        return false;
    }

    const int32_t group   = ggml_tt_get_param_i32(op, GGML_TT_PARAM_GROUP);
    const int32_t half    = ggml_tt_get_param_i32(op, GGML_TT_PARAM_HALF);
    const int32_t mode    = ggml_tt_get_param_i32(op, GGML_TT_PARAM_MODE);
    const int32_t seg_len = ggml_tt_get_param_i32(op, GGML_TT_PARAM_SEG_LEN);

    if (group <= 0 || x->ne[0] % group != 0) {
        return false;
    }
    if (half != 0 && half != 1) {
        return false;
    }
    if (mode != 0 && mode != 1) {
        return false;
    }
    if ((mode == 1) != (acc != NULL)) {
        return false;
    }
    if (seg_len < 0) {
        return false;
    }

    const int64_t G = x->ne[0]/group;

    if (dyn->ne[0] != 4*G || dyn->ne[1] != x->ne[1]) {
        return false;
    }
    if (base->ne[0] != x->ne[0] || base->ne[1] != 4) {
        return false;
    }
    if (op->ne[0] != x->ne[0] || op->ne[1] != x->ne[1]) {
        return false;
    }

    return true;
}

void ggml_cuda_tt_dyn_conv2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x    = dst->src[0];
    const ggml_tensor * dyn  = dst->src[1];
    const ggml_tensor * base = dst->src[2];
    const ggml_tensor * acc  = dst->src[3]; // optional

    const int32_t group   = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_GROUP);
    const int32_t half    = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_HALF);
    const int32_t mode    = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MODE);
    const int32_t seg_len = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_SEG_LEN);

    const int64_t H = x->ne[0];
    const int64_t B = x->ne[1];
    const int64_t G = H/group;

    const int64_t n = H*B;

    const int64_t num_blocks = (n + CUDA_TT_DYN_CONV2_BLOCK_SIZE - 1) / CUDA_TT_DYN_CONV2_BLOCK_SIZE;

    ggml_cuda_kernel_launch(
        tt_dyn_conv2_f32,
        ggml_cuda_kernel_launch_params(num_blocks, CUDA_TT_DYN_CONV2_BLOCK_SIZE, 0, ctx.stream()),
        (const float *) x->data,
        (const float *) dyn->data,
        (const float *) base->data,
        acc ? (const float *) acc->data : nullptr,
        (float *) dst->data,
        H, B, G, group, half, mode, seg_len);

    // [TAG_CONVERT_SCRATCH] also quantize the rows for the MMQ few-row consumers linked by graph_optimize.
    ggml_tensor * scratch = ggml_cuda_convert_scratch(dst);
    if (scratch != nullptr && ctx.curr_stream_no == 0 && quantize_mmq_few_scratch_cuda(dst, scratch, ctx.stream())) {
        ctx.convert_scratch_set(scratch, ggml_nrows(dst), GGML_TYPE_I8);
    }
}
