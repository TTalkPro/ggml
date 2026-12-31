#include "tt-ops.cuh"

#include "ggml-tt.h"

#include <cstdint>

// tt_adaln: the fused AdaLN modulation of the H3 video DiT (S-88 P1)
//
// The CPU reference (src/ggml-cpu/tt-ops.cpp) defines the semantics; see
// include/ggml-tt.h for the description.
//
// The ggml layout of the [D, T] tensors: ne0 = D is the fastest axis, so the element
// (c, t) is at c + t*D.  A CTA owns a chunk of CH channels and a chunk of TB tokens:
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
// The threads of a CTA own one channel each and walk the token tile, so the activation
// reads and writes are coalesced along the channel axis (the fastest one).

namespace {

constexpr int CUDA_TT_ADALN_CH = 128;  // the channels per CTA
constexpr int CUDA_TT_ADALN_TB = 128;  // the tokens per CTA
constexpr int CUDA_TT_ADALN_NT = 128;  // the threads per CTA

// the activation type: float, or a 16-bit type with a device-side conversion (nv_bfloat16)
template <typename T> static __device__ __forceinline__ float tt_adaln_to_float(T v) { return (float) v; }
template <typename T> static __device__ __forceinline__ T tt_adaln_from_float(float v) { return (T) v; }

// one CTA: the channels [c0, c0+CH) and the tokens [t0, t0+TB)
// X = the activation / output type (float or nv_bfloat16); the coefficients and the
// arithmetic stay in F32, a 16-bit X is rounded once on the write.
template <typename X>
static __global__ void tt_adaln_kernel(
        const X * __restrict__ x,
        const half  * __restrict__ w,
        const float * __restrict__ t,
        const half  * __restrict__ bias,
        const X * __restrict__ other,
        X * __restrict__ out,
        const int D, const int T, const int K, const int N,
        const int b, const int j, const int mode) {

    const int c0 = blockIdx.x*CUDA_TT_ADALN_CH;
    const int t0 = blockIdx.y*CUDA_TT_ADALN_TB;

    const int tid = threadIdx.x;
    const int ch = c0 + tid;           // one channel per thread

    if (ch >= D) {
        return;
    }

    // phase 1: the coefficients of the channel of this thread
    float shift = 0.0f;
    float scale = 0.0f;
    {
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

    // phase 2: the modulation over the token tile of this CTA
    const int t1 = min(t0 + CUDA_TT_ADALN_TB, T);
    for (int tt = t0; tt < t1; ++tt) {
        const size_t idx = (size_t)ch + (size_t)tt*D;
        const float xv = tt_adaln_to_float(x[idx]);
        float ov;
        if (mode == 0) {
            // the same order as the ggml elementwise path: mul, then add (no FMA)
            ov = __fmul_rn(xv, __fadd_rn(1.0f, scale));
            ov = __fadd_rn(ov, shift);
        } else {
            ov = __fadd_rn(xv, __fmul_rn(tt_adaln_to_float(other[idx]), shift));
        }
        out[idx] = tt_adaln_from_float<X>(ov);
    }
}

} // namespace

bool ggml_cuda_tt_adaln_supported(const ggml_tensor * op) {
    if (ggml_cuda_tt_op_disabled(GGML_TT_OP_ADALN)) {
        return false;
    }

    // F32 or BF16 activations, the output has the type of x
    if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_BF16) {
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
    if ((x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_BF16) || x->type != op->type ||
        w->type != GGML_TYPE_F16 || t->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F16) {
        return false;
    }
    if (other != NULL && other->type != x->type) {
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

    const auto lp = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
    if (x->type == GGML_TYPE_BF16) {
        ggml_cuda_kernel_launch(
            tt_adaln_kernel<nv_bfloat16>, lp,
            (const nv_bfloat16 *) x->data,
            (const half *) w->data,
            (const float *) t->data,
            (const half *) bias->data,
            other != NULL ? (const nv_bfloat16 *) other->data : nullptr,
            (nv_bfloat16 *) dst->data,
            D, T, K, N, b, j, mode);
    } else {
        ggml_cuda_kernel_launch(
            tt_adaln_kernel<float>, lp,
            (const float *) x->data,
            (const half *) w->data,
            (const float *) t->data,
            (const half *) bias->data,
            other != NULL ? (const float *) other->data : nullptr,
            (float *) dst->data,
            D, T, K, N, b, j, mode);
    }
}
