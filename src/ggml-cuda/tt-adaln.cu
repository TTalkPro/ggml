#include "tt-ops.cuh"

#include "ggml-tt.h"

#include <cstdint>

// tt_adaln: the fused AdaLN modulation of the H3 video DiT (S-88 P1)
//
// The CPU reference (src/ggml-cpu/tt-ops.cpp) defines the semantics; see
// include/ggml-tt.h for the description.
//
// The ggml layout of the [D, T] tensors: the channels are the rows, so the element
// (c, t) is at c*T + t.  A CTA owns a chunk of CH channels and a chunk of TB tokens:
//
//   phase 1  the CH channels get their modulation coefficients.  They come from the
//            thin projection w[K, N] x t[K, 1] (K = time_dim = 8, N = 18*D): every
//            coefficient is a sum of K products, so the whole table costs D*K FMAs.
//            Done with plain ggml ops this projection is a cuBLAS SGEMM that costs
//            2.4 s per step for the H3 video DiT.
//
//   phase 2  the modulation itself: out = x*(1+scale) + shift (or x + other*gate).
//            The coefficients live in shared memory, the activation is read once and
//            the result is written once (the ggml elementwise path needs two passes
//            over the [D, T] activation per modulation).
//
// The threads of a CTA own one token each, so the activation reads and writes are
// coalesced along the token axis.

namespace {

constexpr int CUDA_TT_ADALN_CH = 128;  // the channels per CTA
constexpr int CUDA_TT_ADALN_TB = 128;  // the tokens per CTA
constexpr int CUDA_TT_ADALN_NT = 128;  // the threads per CTA

// one CTA: the channels [c0, c0+CH) and the tokens [t0, t0+TB)
static __global__ void tt_adaln_kernel(
        const float * __restrict__ x,
        const half  * __restrict__ w,
        const float * __restrict__ t,
        const half  * __restrict__ bias,
        const float * __restrict__ other,
        float * __restrict__ out,
        const int D, const int T, const int K, const int N,
        const int b, const int j, const int mode) {

    __shared__ float sh_shift[CUDA_TT_ADALN_CH];
    __shared__ float sh_scale[CUDA_TT_ADALN_CH];

    const int c0 = blockIdx.x*CUDA_TT_ADALN_CH;
    const int t0 = blockIdx.y*CUDA_TT_ADALN_TB;

    const int tid = threadIdx.x;
    const int tok = t0 + tid;          // one token per thread

    // phase 1: the coefficients of the channels of this CTA
    for (int c = tid; c < CUDA_TT_ADALN_CH; c += CUDA_TT_ADALN_NT) {
        const int ch = c0 + c;
        float shift = 0.0f;
        float scale = 0.0f;
        if (ch < D) {
            const half * wb = bias + (b + ch);
            shift = __half2float(wb[0]);
            if (mode == 0) {
                scale = __half2float(wb[D]);
            }
            const half * wk = w + (size_t)(b + ch)*K;
            const float * tj = t + (size_t)j*K;
            for (int k = 0; k < K; k++) {
                const float tv = tj[k];
                shift += __half2float(wk[k])*tv;
                if (mode == 0) {
                    scale += __half2float(wk[D*K + k])*tv;
                }
            }
        }
        sh_shift[c] = shift;
        sh_scale[c] = scale;
    }

    __syncthreads();

    if (tok >= T) {
        return;
    }

    // phase 2: the modulation
    for (int c = 0; c < CUDA_TT_ADALN_CH; c++) {
        const int ch = c0 + c;
        if (ch >= D) {
            break;
        }
        const float xv = x[(size_t)ch*T + tok];
        float ov;
        if (mode == 0) {
            // the same order as the ggml elementwise path: mul, then add (no FMA)
            ov = __fmul_rn(xv, __fadd_rn(1.0f, sh_scale[c]));
            ov = __fadd_rn(ov, sh_shift[c]);
        } else {
            ov = __fadd_rn(xv, __fmul_rn(other[(size_t)ch*T + tok], sh_shift[c]));
        }
        out[(size_t)ch*T + tok] = ov;
    }
}

} // namespace

bool ggml_cuda_tt_adaln_supported(const ggml_tensor * op) {
    if (ggml_cuda_tt_op_disabled(GGML_TT_OP_ADALN)) {
        return false;
    }

    if (op->type != GGML_TYPE_F32) {
        return false;
    }

    const ggml_tensor * x     = op->src[0];
    const ggml_tensor * w     = op->src[1];
    const ggml_tensor * t     = op->src[2];
    const ggml_tensor * bias  = op->src[3];
    const ggml_tensor * other = op->src[4];

    if (x == NULL || w == NULL || t == NULL || bias == NULL) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F16 ||
        t->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F16) {
        return false;
    }
    if (other != NULL && other->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(t) ||
        !ggml_is_contiguous(bias) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (other != NULL && !ggml_is_contiguous(other)) {
        return false;
    }
    if (x->ne[2] != 1 || x->ne[3] != 1 || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    if (bias->ne[0] != w->ne[1] || bias->ne[1] != 1) {
        return false;
    }

    const int mode = ggml_tt_get_param_i32(op, GGML_TT_PARAM_ADALN_MODE);
    if (mode != 0 && mode != 1) {
        return false;
    }
    if ((mode == 1) != (other != NULL)) {
        return false;
    }
    if (x->ne[0] != ggml_tt_get_param_i32(op, GGML_TT_PARAM_ADALN_D)) {
        return false;
    }
    if (w->ne[1] != ggml_tt_get_param_i32(op, GGML_TT_PARAM_ADALN_N)) {
        return false;
    }
    if (w->ne[0] != ggml_tt_get_param_i32(op, GGML_TT_PARAM_ADALN_K)) {
        return false;
    }

    const int b = ggml_tt_get_param_i32(op, GGML_TT_PARAM_ADALN_B);
    const int j = ggml_tt_get_param_i32(op, GGML_TT_PARAM_ADALN_J);
    // mode 0 reads the shift row b and the scale row b + D; mode 1 reads only b.
    const int need = (mode == 0 ? 2 : 1) * (int) x->ne[0];
    if (b < 0 || b + need > w->ne[1]) {
        return false;
    }
    if (j < 0 || j >= t->ne[1]) {
        return false;
    }

    return true;
}

void ggml_cuda_tt_adaln(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x     = dst->src[0];
    const ggml_tensor * w     = dst->src[1];
    const ggml_tensor * t     = dst->src[2];
    const ggml_tensor * bias  = dst->src[3];
    const ggml_tensor * other = dst->src[4];

    const int D    = (int) x->ne[0];
    const int T    = (int) x->ne[1];
    const int K    = (int) w->ne[0];
    const int N    = (int) w->ne[1];
    const int b    = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_ADALN_B);
    const int j    = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_ADALN_J);
    const int mode = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_ADALN_MODE);

    const dim3 blocks((D + CUDA_TT_ADALN_CH - 1)/CUDA_TT_ADALN_CH,
                      (T + CUDA_TT_ADALN_TB - 1)/CUDA_TT_ADALN_TB,
                      1);
    const dim3 threads(CUDA_TT_ADALN_NT, 1, 1);

    ggml_cuda_kernel_launch(
        tt_adaln_kernel,
        ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream()),
        (const float *) x->data,
        (const half *) w->data,
        (const float *) t->data,
        (const half *) bias->data,
        other != NULL ? (const float *) other->data : nullptr,
        (float *) dst->data,
        D, T, K, N, b, j, mode);
}
