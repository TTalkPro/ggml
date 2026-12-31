#include "tt-ops.cuh"

#include "ggml-tt.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

// tt_h3v_qkv_prep: rms-norm + half-plane RoPE + flash layout for the H3 video DiT.
// The CPU reference defines the semantics (src/ggml-cpu/tt-ops.cpp).  One warp owns one
// (token, head) row: the RMS reduction is a warp reduction and the row's HD output values
// are written contiguously.

namespace {

constexpr int CUDA_TT_QKV_WARPS_PER_CTA = 4;

template <typename T> __device__ __forceinline__ float tt_qkv_to_float(T v) { return (float) v; }
template <> __device__ __forceinline__ float tt_qkv_to_float<nv_bfloat16>(nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <typename T> __device__ __forceinline__ float tt_qkv_cos(T v, bool rope_part) {
    const float f = tt_qkv_to_float(v);
    if (!rope_part) return f;
    // Comfy casts the table to the activation dtype before RoPE.
    return __bfloat162float(__float2bfloat16_rn(f));
}

template <> __device__ __forceinline__ float tt_qkv_cos<nv_bfloat16>(nv_bfloat16 v, bool) {
    return __bfloat162float(v);
}

template <typename Q, typename N, typename C, typename O>
static __global__ void tt_h3v_qkv_prep_kernel(
        const Q * __restrict__ qkv,
        const N * __restrict__ norm,
        const C * __restrict__ cos,
        const C * __restrict__ sin,
        O * __restrict__ out,
        const int inner, const int hd, const int L, const int H,
        const int part, const int p, const float eps) {

    const int64_t row = (int64_t) blockIdx.x*CUDA_TT_QKV_WARPS_PER_CTA + threadIdx.x/32;
    if (row >= (int64_t) L*H) {
        return;
    }

    const int lane = threadIdx.x & 31;
    const int t = (int) (row % L);
    const int h = (int) (row / L);
    const size_t in0 = (size_t)(part*inner + h*hd) + (size_t)t*(3*inner);
    const size_t out0 = (size_t)t*hd + (size_t)h*L*hd;

    float ss = 0.0f;
    if (part != 2) {
        for (int d = lane; d < hd; d += 32) {
            const float x = tt_qkv_to_float(qkv[in0 + d]);
            ss += x*x;
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            ss += __shfl_xor_sync(0xffffffff, ss, mask);
        }
    }
    const float rms_scale = part == 2 ? 0.0f : rsqrtf(ss/(float)hd + eps);

    for (int d = lane; d < hd; d += 32) {
        float value;
        if (part == 2) {
            value = tt_qkv_to_float(qkv[in0 + d]);
        } else {
            const float nx = tt_qkv_to_float(qkv[in0 + d])*rms_scale*
                             tt_qkv_to_float(norm[d]);
            if (p == 0) {
                value = nx;
            } else if (d < p) {
                const float xb = tt_qkv_to_float(qkv[in0 + d + p])*rms_scale*
                                 tt_qkv_to_float(norm[d + p]);
                const float c = tt_qkv_cos(cos[(size_t)t*p + d], true);
                const float s = tt_qkv_cos(sin[(size_t)t*p + d], true);
                value = nx*c - xb*s;
            } else if (d < 2*p) {
                const int j = d - p;
                const float xa = tt_qkv_to_float(qkv[in0 + j])*rms_scale*
                                 tt_qkv_to_float(norm[j]);
                const float xb = tt_qkv_to_float(qkv[in0 + j + p])*rms_scale*
                                 tt_qkv_to_float(norm[j + p]);
                const float c = tt_qkv_cos(cos[(size_t)t*p + j], true);
                const float s = tt_qkv_cos(sin[(size_t)t*p + j], true);
                value = xa*s + xb*c;
            } else {
                value = nx;
            }
        }

        if (part == 0) {
            out[out0 + d] = (O) value;
        } else {
            out[out0 + d] = __float2half_rn(value);
        }
    }
}

} // namespace

bool ggml_cuda_tt_h3v_qkv_prep_supported(const ggml_tensor * op) {
    if (ggml_cuda_tt_op_disabled(GGML_TT_OP_H3V_QKV_PREP)) {
        return false;
    }

    const ggml_tensor * qkv  = op->src[0];
    const ggml_tensor * norm = op->src[1];
    const ggml_tensor * cos  = op->src[2];
    const ggml_tensor * sin  = op->src[3];
    const int part = ggml_tt_get_param_i32(op, GGML_TT_PARAM_QKV_PART);
    const int hd   = ggml_tt_get_param_i32(op, GGML_TT_PARAM_QKV_HD);
    const int H    = ggml_tt_get_param_i32(op, GGML_TT_PARAM_QKV_H);
    const int rot  = ggml_tt_get_param_i32(op, GGML_TT_PARAM_QKV_ROT);

    if (qkv == NULL || (norm == NULL && part != 2) ||
        ((cos == NULL) != (sin == NULL)) || (rot != 0 && cos == NULL)) {
        return false;
    }
    if ((qkv->type != GGML_TYPE_F32 && qkv->type != GGML_TYPE_BF16) ||
        (norm != NULL && norm->type != GGML_TYPE_F32 && norm->type != GGML_TYPE_BF16) ||
        (cos != NULL && (cos->type != sin->type ||
                         (cos->type != GGML_TYPE_F32 && cos->type != GGML_TYPE_BF16)))) {
        return false;
    }
    if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16) {
        return false;
    }
    if (!ggml_is_contiguous(qkv) || (norm != NULL && !ggml_is_contiguous(norm)) ||
        (cos != NULL && (!ggml_is_contiguous(cos) || !ggml_is_contiguous(sin))) ||
        !ggml_is_contiguous(op)) {
        return false;
    }
    if (qkv->ne[2] != 1 || qkv->ne[3] != 1 || op->ne[3] != 1) {
        return false;
    }

    if (part < 0 || part > 2 || hd <= 0 || H <= 0 || rot < 0 || rot > hd || rot % 2 != 0) {
        return false;
    }
    if (qkv->ne[0] != 3*H*(int64_t)hd || qkv->ne[1] != op->ne[1] ||
        op->ne[0] != hd || op->ne[2] != H) {
        return false;
    }
    if (norm != NULL && (norm->ne[0] != hd || norm->ne[1] != 1)) {
        return false;
    }
    if (cos != NULL && part != 2) {
        if (cos->ne[0] != rot/2 || cos->ne[1] != qkv->ne[1] ||
            sin->ne[0] != rot/2 || sin->ne[1] != qkv->ne[1]) {
            return false;
        }
    }
    if ((part == 0) != (op->type == GGML_TYPE_F32)) {
        return false;
    }
    return true;
}

void ggml_cuda_tt_h3v_qkv_prep(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * qkv  = dst->src[0];
    const ggml_tensor * norm = dst->src[1];
    const ggml_tensor * cos  = dst->src[2];
    const ggml_tensor * sin  = dst->src[3];

    const int part = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_QKV_PART);
    const int hd   = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_QKV_HD);
    const int H    = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_QKV_H);
    const int rot  = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_QKV_ROT);
    const float eps = ggml_tt_get_param_f32(dst, GGML_TT_PARAM_QKV_EPS);
    const int inner = H*hd;
    const int L = (int) qkv->ne[1];
    const int p = rot/2;
    const void * cos_ptr = cos != NULL ? cos->data : nullptr;
    const void * sin_ptr = sin != NULL ? sin->data : nullptr;

    const int64_t rows = L*H;
    const dim3 blocks((rows + CUDA_TT_QKV_WARPS_PER_CTA - 1)/CUDA_TT_QKV_WARPS_PER_CTA, 1, 1);
    const dim3 threads(32*CUDA_TT_QKV_WARPS_PER_CTA, 1, 1);
    const auto lp = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());

    // The token refiner runs without RoPE (cos/sin == NULL, rot == 0) and part 2 (v) never
    // touches norm/cos/sin, so every template selector below must be null-safe.
    const bool norm_bf16 = norm != NULL && norm->type == GGML_TYPE_BF16;
    const bool cos_bf16  = cos  != NULL && cos->type  == GGML_TYPE_BF16;
    const void * norm_ptr = norm != NULL ? norm->data : nullptr;

    if (part == 0) {
        if (qkv->type == GGML_TYPE_BF16) {
            if (norm_bf16) {
                if (cos_bf16) {
                    ggml_cuda_kernel_launch(tt_h3v_qkv_prep_kernel<nv_bfloat16, nv_bfloat16, nv_bfloat16, float>, lp,
                        (const nv_bfloat16 *) qkv->data, (const nv_bfloat16 *) norm_ptr,
                        (const nv_bfloat16 *) cos_ptr, (const nv_bfloat16 *) sin_ptr,
                        (float *) dst->data, inner, hd, L, H, part, p, eps);
                } else {
                    ggml_cuda_kernel_launch(tt_h3v_qkv_prep_kernel<nv_bfloat16, nv_bfloat16, float, float>, lp,
                        (const nv_bfloat16 *) qkv->data, (const nv_bfloat16 *) norm_ptr,
                        (const float *) cos_ptr, (const float *) sin_ptr,
                        (float *) dst->data, inner, hd, L, H, part, p, eps);
                }
            } else {
                if (cos_bf16) {
                    ggml_cuda_kernel_launch(tt_h3v_qkv_prep_kernel<nv_bfloat16, float, nv_bfloat16, float>, lp,
                        (const nv_bfloat16 *) qkv->data, (const float *) norm_ptr,
                        (const nv_bfloat16 *) cos_ptr, (const nv_bfloat16 *) sin_ptr,
                        (float *) dst->data, inner, hd, L, H, part, p, eps);
                } else {
                    ggml_cuda_kernel_launch(tt_h3v_qkv_prep_kernel<nv_bfloat16, float, float, float>, lp,
                        (const nv_bfloat16 *) qkv->data, (const float *) norm_ptr,
                        (const float *) cos_ptr, (const float *) sin_ptr,
                        (float *) dst->data, inner, hd, L, H, part, p, eps);
                }
            }
        } else {
            // The F32 qkv input remains available for CPU/backend comparisons and the
            // f32 activation A/B.
            ggml_cuda_kernel_launch(tt_h3v_qkv_prep_kernel<float, float, float, float>, lp,
                (const float *) qkv->data, (const float *) norm_ptr,
                (const float *) cos_ptr, (const float *) sin_ptr,
                (float *) dst->data, inner, hd, L, H, part, p, eps);
        }
    } else {
        if (qkv->type == GGML_TYPE_BF16) {
            if (norm_bf16) {
                if (cos_bf16) {
                    ggml_cuda_kernel_launch(tt_h3v_qkv_prep_kernel<nv_bfloat16, nv_bfloat16, nv_bfloat16, half>, lp,
                        (const nv_bfloat16 *) qkv->data, (const nv_bfloat16 *) norm_ptr,
                        (const nv_bfloat16 *) cos_ptr, (const nv_bfloat16 *) sin_ptr,
                        (half *) dst->data, inner, hd, L, H, part, p, eps);
                } else {
                    ggml_cuda_kernel_launch(tt_h3v_qkv_prep_kernel<nv_bfloat16, nv_bfloat16, float, half>, lp,
                        (const nv_bfloat16 *) qkv->data, (const nv_bfloat16 *) norm_ptr,
                        (const float *) cos_ptr, (const float *) sin_ptr,
                        (half *) dst->data, inner, hd, L, H, part, p, eps);
                }
            } else {
                if (cos_bf16) {
                    ggml_cuda_kernel_launch(tt_h3v_qkv_prep_kernel<nv_bfloat16, float, nv_bfloat16, half>, lp,
                        (const nv_bfloat16 *) qkv->data, (const float *) norm_ptr,
                        (const nv_bfloat16 *) cos_ptr, (const nv_bfloat16 *) sin_ptr,
                        (half *) dst->data, inner, hd, L, H, part, p, eps);
                } else {
                    ggml_cuda_kernel_launch(tt_h3v_qkv_prep_kernel<nv_bfloat16, float, float, half>, lp,
                        (const nv_bfloat16 *) qkv->data, (const float *) norm_ptr,
                        (const float *) cos_ptr, (const float *) sin_ptr,
                        (half *) dst->data, inner, hd, L, H, part, p, eps);
                }
            }
        } else {
            ggml_cuda_kernel_launch(tt_h3v_qkv_prep_kernel<float, float, float, half>, lp,
                (const float *) qkv->data, (const float *) norm_ptr,
                (const float *) cos_ptr, (const float *) sin_ptr,
                (half *) dst->data, inner, hd, L, H, part, p, eps);
        }
    }
}
